"""Advanced model compression, structured pruning, SVD, and INT8 quantization."""

from __future__ import annotations

from dataclasses import dataclass
import time
import tracemalloc
from typing import Any

import numpy as np


EPS = 1e-8
FP16_SAFE_LIMIT = 65000.0


@dataclass(frozen=True)
class LayerTensorBundle:
    """Serialized representation of a dense, SVD-factored, or quantized layer."""

    kind: str  # "dense" | "svd"
    precision: str  # "fp32" | "fp16" | "int8"
    quant_granularity: str  # "none" | "per_tensor" | "per_channel"
    weights: dict[str, np.ndarray]
    scales: dict[str, np.ndarray]
    bias: np.ndarray
    saturation_pct: float


def compute_error_metrics(ref: np.ndarray, approx: np.ndarray) -> dict[str, float]:
    """Compute MAE, max absolute error, and cosine similarity against FP32 reference."""
    ref_f = ref.astype(np.float32).ravel()
    app_f = approx.astype(np.float32).ravel()
    diff = np.abs(ref_f - app_f)
    mae = float(np.mean(diff))
    max_abs = float(np.max(diff))
    denom = float(np.linalg.norm(ref_f) * np.linalg.norm(app_f))
    cos = float(np.dot(ref_f, app_f) / denom) if denom > EPS else 1.0
    return {
        "mae_vs_fp32": round(mae, 6),
        "max_abs_err": round(max_abs, 6),
        "cosine_sim_vs_fp32": round(cos, 6),
    }


def quantize_symmetric_int8(
    tensor: np.ndarray, granularity: str = "per_tensor"
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantize a 2D weight matrix to signed INT8 [-127, 127] with FP32 scale(s).

    Returns (q_int8, scale_fp32, saturation_pct).
    """
    arr = tensor.astype(np.float32, copy=False)
    if granularity == "per_tensor":
        max_abs = float(np.max(np.abs(arr)))
        scale = np.array([max(max_abs / 127.0, EPS)], dtype=np.float32)
        scaled = np.rint(arr / scale[0])
    elif granularity == "per_channel":
        if arr.ndim != 2:
            raise ValueError("per_channel quantization requires a 2D weight matrix")
        col_max = np.max(np.abs(arr), axis=0)
        scale = np.maximum(col_max / 127.0, EPS).astype(np.float32)
        scaled = np.rint(arr / scale[None, :])
    else:
        raise ValueError(f"Unsupported quant_granularity={granularity!r}")

    clipped = np.clip(scaled, -127, 127)
    q = clipped.astype(np.int8)
    sat_pct = float(np.mean(np.abs(q) == 127) * 100.0)
    return q, scale, round(sat_pct, 4)


def quantize_activation_int8(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Dynamic per-tensor symmetric INT8 activation quantization."""
    arr = x.astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(arr)))
    scale = np.float32(max(max_abs / 127.0, EPS))
    q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def int8_linear_forward(
    x: np.ndarray,
    w_q: np.ndarray,
    w_scale: np.ndarray,
    bias_fp32: np.ndarray,
    compute_mode: str = "int32_accum",
) -> np.ndarray:
    """INT8 linear pass supporting two honest, explicitly labeled compute paths.

    - compute_mode="int32_accum": Quantize activations -> INT32 accumulate -> Dequantize.
      Avoids silent NumPy int8 @ int8 modulo-256 overflow. Slower in pure NumPy because
      NumPy lacks AVX2/VNNI IGEMM kernels.
    - compute_mode="w8a32_blas": Weight-compressed INT8 storage (0.25x RAM) promoted
      to OpenBLAS FP32 SGEMM for fast CPU execution while preserving quantized weights.
    """
    if compute_mode == "w8a32_blas":
        # Fast BLAS matmul using INT8 weights stored in RAM; apply output scale after GEMM
        out = x.astype(np.float32, copy=False) @ w_q.astype(np.float32)
        if w_scale.size == 1:
            out *= w_scale[0]
        else:
            out *= w_scale[None, :]
        return out + bias_fp32.astype(np.float32, copy=False)

    a_q, a_scale = quantize_activation_int8(x)
    acc_int32 = a_q.astype(np.int32) @ w_q.astype(np.int32)
    if w_scale.size == 1:
        dequant = acc_int32.astype(np.float32) * (a_scale * w_scale[0])
    else:
        dequant = acc_int32.astype(np.float32) * (a_scale * w_scale[None, :])
    return dequant + bias_fp32.astype(np.float32, copy=False)


def fp16_cast_safe(tensor: np.ndarray) -> np.ndarray:
    """Cast tensor to IEEE-754 float16 with overflow clamping."""
    clamped = np.clip(tensor.astype(np.float32, copy=False), -FP16_SAFE_LIMIT, FP16_SAFE_LIMIT)
    return clamped.astype(np.float16)


def structured_l1_prune_mlp(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    prune_ratio: float,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Physically remove lowest-L1-norm hidden neurons from an MLP.

    Unlike zero-masking, this slices rows/columns and biases so tensor RAM,
    MACs, and runtime latency genuinely drop.
    """
    if not 0.0 <= prune_ratio < 0.9:
        raise ValueError("prune_ratio must be in [0.0, 0.9)")
    if prune_ratio == 0.0 or len(weights) < 2:
        return [w.copy() for w in weights], [b.copy() for b in biases]

    new_w = [w.copy() for w in weights]
    new_b = [b.copy() for b in biases]

    for layer_idx in range(len(new_w) - 1):
        w_curr = new_w[layer_idx]
        w_next = new_w[layer_idx + 1]
        b_curr = new_b[layer_idx]
        n_hidden = w_curr.shape[1]
        n_keep = max(4, int(round(n_hidden * (1.0 - prune_ratio))))
        if n_keep >= n_hidden:
            continue

        # Importance = L1 norm of incoming weights + outgoing weights per neuron
        in_l1 = np.sum(np.abs(w_curr), axis=0)
        out_l1 = np.sum(np.abs(w_next), axis=1)
        scores = in_l1 + out_l1
        keep_idx = np.sort(np.argsort(scores)[-n_keep:])

        new_w[layer_idx] = w_curr[:, keep_idx].copy()
        new_b[layer_idx] = b_curr[keep_idx].copy()
        new_w[layer_idx + 1] = w_next[keep_idx, :].copy()

    return new_w, new_b


def svd_factorize_matrix(
    w: np.ndarray, rank: int | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Factorize W (m x n) into U_k * S_k (m x k) and V_k^T (k x n)."""
    m, n = w.shape
    max_r = min(m, n)
    if rank is None:
        # Pick largest rank that still saves parameters: k*(m+n) < 0.65*m*n
        rank = max(4, int((0.55 * m * n) / (m + n)))
    k = max(1, min(int(rank), max_r))
    u, s, vt = np.linalg.svd(w.astype(np.float32), full_matrices=False)
    u_s = (u[:, :k] * s[:k][None, :]).astype(np.float32)
    v_t = vt[:k, :].astype(np.float32)
    return u_s, v_t, k


def convert_mlp_to_precision(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    precision: str,
    quant_granularity: str = "none",
    svd_layers: dict[int, int] | None = None,
    layer_precisions: dict[int, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Convert dense FP32 MLP weights into FP32, FP16, INT8, per-layer mixed, or SVD form."""
    if precision not in {"fp32", "fp16", "int8", "mixed"}:
        raise ValueError(f"Unsupported precision={precision!r}")
    if precision == "int8" and quant_granularity not in {"per_tensor", "per_channel"}:
        raise ValueError("INT8 requires quant_granularity='per_tensor' or 'per_channel'")
    if precision == "mixed" and not layer_precisions:
        raise ValueError("precision='mixed' requires layer_precisions dict per layer index")
    if precision not in {"int8", "mixed"}:
        quant_granularity = "none"

    svd_layers = svd_layers or {}
    layers_meta: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    sat_values: list[float] = []
    scale_summaries: list[float] = []

    for idx, (w, b) in enumerate(zip(weights, biases)):
        if layer_precisions and idx in layer_precisions:
            eff_prec, eff_gran = layer_precisions[idx]
        else:
            eff_prec = "fp32" if precision == "mixed" else precision
            eff_gran = quant_granularity if eff_prec == "int8" else "none"

        w_f32 = w.astype(np.float32, copy=False)
        b_f32 = b.astype(np.float32, copy=False)
        arrays[f"b_{idx}"] = b_f32

        if idx in svd_layers:
            u_s, v_t, rank = svd_factorize_matrix(w_f32, svd_layers[idx])
            if eff_prec == "fp16":
                arrays[f"u_{idx}"] = fp16_cast_safe(u_s)
                arrays[f"vt_{idx}"] = fp16_cast_safe(v_t)
                layers_meta.append(
                    {"idx": idx, "kind": "svd", "rank": rank, "precision": "fp16", "granularity": "none"}
                )
            elif eff_prec == "int8":
                uq, us, usat = quantize_symmetric_int8(u_s, eff_gran)
                vq, vs, vsat = quantize_symmetric_int8(v_t, eff_gran)
                arrays[f"u_{idx}"] = uq
                arrays[f"u_scale_{idx}"] = us
                arrays[f"vt_{idx}"] = vq
                arrays[f"vt_scale_{idx}"] = vs
                sat_values.extend([usat, vsat])
                scale_summaries.extend([float(np.mean(us)), float(np.mean(vs))])
                layers_meta.append(
                    {
                        "idx": idx,
                        "kind": "svd",
                        "rank": rank,
                        "precision": "int8",
                        "granularity": eff_gran,
                    }
                )
            else:
                arrays[f"u_{idx}"] = u_s
                arrays[f"vt_{idx}"] = v_t
                layers_meta.append(
                    {"idx": idx, "kind": "svd", "rank": rank, "precision": "fp32", "granularity": "none"}
                )
        else:
            if eff_prec == "fp32":
                arrays[f"w_{idx}"] = w_f32
                layers_meta.append({"idx": idx, "kind": "dense", "precision": "fp32", "granularity": "none"})
            elif eff_prec == "fp16":
                arrays[f"w_{idx}"] = fp16_cast_safe(w_f32)
                arrays[f"b_{idx}"] = fp16_cast_safe(b_f32)
                layers_meta.append({"idx": idx, "kind": "dense", "precision": "fp16", "granularity": "none"})
            else:
                wq, ws, wsat = quantize_symmetric_int8(w_f32, eff_gran)
                arrays[f"w_{idx}"] = wq
                arrays[f"w_scale_{idx}"] = ws
                sat_values.append(wsat)
                scale_summaries.append(float(np.mean(ws)))
                layers_meta.append(
                    {
                        "idx": idx,
                        "kind": "dense",
                        "precision": "int8",
                        "granularity": eff_gran,
                    }
                )

    tensor_bytes = sum(arr.nbytes for arr in arrays.values())
    return {
        "layers_meta": layers_meta,
        "arrays": arrays,
        "tensor_memory_kb": round(tensor_bytes / 1024.0, 3),
        "saturation_pct": round(float(np.mean(sat_values)) if sat_values else 0.0, 4),
        "scale_mean": round(float(np.mean(scale_summaries)) if scale_summaries else 0.0, 6),
        "zero_point": 0,
    }


def run_precision_matrix_lab(size: int = 256, repeats: int = 20) -> dict[str, Any]:
    """Execute live matrix ops on this host comparing FP32, FP16, INT8, and SVD."""
    size = max(32, min(1024, int(size)))
    repeats = max(5, min(100, int(repeats)))

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(32, size)).astype(np.float32)
    w = rng.normal(0.0, 0.5, size=(size, size)).astype(np.float32)
    # Inject a few outlier channels to highlight per-tensor vs per-channel INT8 difference.
    w[:, 0] *= 6.0
    w[:, -1] *= 4.0
    b = rng.normal(0.0, 0.05, size=(size,)).astype(np.float32)

    ref_out = x @ w + b
    results: list[dict[str, Any]] = []

    def _bench(fn) -> tuple[float, float, float]:
        # Warmup
        _ = fn()
        times_ms: list[float] = []
        tracemalloc.start()
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        arr = np.array(times_ms, dtype=np.float64)
        return (
            round(float(np.median(arr)), 4),
            round(float(np.percentile(arr, 95)), 4),
            round(peak_bytes / 1024.0, 2),
        )

    # 1. FP32
    med, p95, peak_kb = _bench(lambda: x @ w + b)
    results.append(
        {
            "mode": "fp32",
            "label": "FP32 (Float Baseline)",
            "precision": "fp32",
            "granularity": "none",
            "weight_ram_kb": round(w.nbytes / 1024.0, 2),
            "ratio_vs_fp32": 1.0,
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            "mae_vs_fp32": 0.0,
            "max_abs_err": 0.0,
            "cosine_sim_vs_fp32": 1.0,
            "saturation_pct": 0.0,
            "provenance": "measured",
        }
    )

    # 2. FP16 (native scalar loop in NumPy — slow on CPUs without FP16 ALU)
    x16 = fp16_cast_safe(x)
    w16 = fp16_cast_safe(w)
    b16 = fp16_cast_safe(b)
    out16 = x16 @ w16 + b16
    err16 = compute_error_metrics(ref_out, out16)
    med, p95, peak_kb = _bench(lambda: x16 @ w16 + b16)
    results.append(
        {
            "mode": "fp16_native",
            "label": "FP16 (Native Loop — No ALU)",
            "precision": "fp16",
            "granularity": "none",
            "weight_ram_kb": round(w16.nbytes / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / w16.nbytes, 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err16,
            "saturation_pct": 0.0,
            "provenance": "measured",
        }
    )

    # 3. FP16 Compressed-Weight + BLAS FP32 compute (W16A32)
    out16b = x @ w16.astype(np.float32) + b
    err16b = compute_error_metrics(ref_out, out16b)
    med, p95, peak_kb = _bench(lambda: x @ w16.astype(np.float32) + b)
    results.append(
        {
            "mode": "fp16_w16a32_blas",
            "label": "FP16 (W16A32 BLAS Fast)",
            "precision": "fp16",
            "granularity": "none",
            "weight_ram_kb": round(w16.nbytes / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / w16.nbytes, 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err16b,
            "saturation_pct": 0.0,
            "provenance": "measured",
        }
    )

    # 4. INT8 Per-Tensor (INT32 accumulate — safe discrete integer math)
    wt_q, wt_s, wt_sat = quantize_symmetric_int8(w, "per_tensor")
    out_t = int8_linear_forward(x, wt_q, wt_s, b, compute_mode="int32_accum")
    err_t = compute_error_metrics(ref_out, out_t)
    med, p95, peak_kb = _bench(lambda: int8_linear_forward(x, wt_q, wt_s, b, compute_mode="int32_accum"))
    results.append(
        {
            "mode": "int8_per_tensor_int32",
            "label": "INT8 Per-Tensor (INT32 Accum)",
            "precision": "int8",
            "granularity": "per_tensor",
            "weight_ram_kb": round((wt_q.nbytes + wt_s.nbytes) / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / (wt_q.nbytes + wt_s.nbytes), 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err_t,
            "saturation_pct": wt_sat,
            "provenance": "measured",
        }
    )

    # 5. INT8 Per-Tensor (W8A32 BLAS fast path)
    out_tb = int8_linear_forward(x, wt_q, wt_s, b, compute_mode="w8a32_blas")
    err_tb = compute_error_metrics(ref_out, out_tb)
    med, p95, peak_kb = _bench(lambda: int8_linear_forward(x, wt_q, wt_s, b, compute_mode="w8a32_blas"))
    results.append(
        {
            "mode": "int8_per_tensor_w8a32",
            "label": "INT8 Per-Tensor (W8A32 BLAS)",
            "precision": "int8",
            "granularity": "per_tensor",
            "weight_ram_kb": round((wt_q.nbytes + wt_s.nbytes) / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / (wt_q.nbytes + wt_s.nbytes), 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err_tb,
            "saturation_pct": wt_sat,
            "provenance": "measured",
        }
    )

    # 6. INT8 Per-Channel (W8A32 BLAS fast path)
    wc_q, wc_s, wc_sat = quantize_symmetric_int8(w, "per_channel")
    out_cb = int8_linear_forward(x, wc_q, wc_s, b, compute_mode="w8a32_blas")
    err_cb = compute_error_metrics(ref_out, out_cb)
    med, p95, peak_kb = _bench(lambda: int8_linear_forward(x, wc_q, wc_s, b, compute_mode="w8a32_blas"))
    results.append(
        {
            "mode": "int8_per_channel_w8a32",
            "label": "INT8 Per-Channel (W8A32 BLAS)",
            "precision": "int8",
            "granularity": "per_channel",
            "weight_ram_kb": round((wc_q.nbytes + wc_s.nbytes) / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / (wc_q.nbytes + wc_s.nbytes), 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err_cb,
            "saturation_pct": wc_sat,
            "provenance": "measured",
        }
    )

    # 7. Low-Rank SVD (k = size // 4)
    u_s, v_t, k = svd_factorize_matrix(w, rank=max(8, size // 4))
    out_svd = (x @ u_s) @ v_t + b
    err_svd = compute_error_metrics(ref_out, out_svd)
    med, p95, peak_kb = _bench(lambda: (x @ u_s) @ v_t + b)
    svd_bytes = u_s.nbytes + v_t.nbytes
    results.append(
        {
            "mode": "svd_low_rank",
            "label": f"Low-Rank SVD (k={k})",
            "precision": "fp32",
            "granularity": "none",
            "weight_ram_kb": round(svd_bytes / 1024.0, 2),
            "ratio_vs_fp32": round(w.nbytes / svd_bytes, 2),
            "median_ms": med,
            "p95_ms": p95,
            "peak_alloc_kb": peak_kb,
            **err_svd,
            "saturation_pct": 0.0,
            "provenance": "measured",
        }
    )

    return {
        "matrix_shape": [size, size],
        "batch_size": 32,
        "repeats": repeats,
        "results": results,
    }
