"""Dataset loader, MLP trainer, artifact serialization, SHA-256, and forward pass."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from core.compression import (
    convert_mlp_to_precision,
    int8_linear_forward,
    structured_l1_prune_mlp,
)


ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "mlp_full": (128, 64),
    "mlp_compact": (32,),
}


def prepare_frozen_digits_split(
    split_path: Path, seed: int = 42
) -> dict[str, np.ndarray]:
    """Load sklearn digits dataset and persist a frozen train/val/test split."""
    if split_path.exists():
        data = np.load(split_path)
        return {k: data[k] for k in data.files}

    digits = load_digits()
    x_all = digits.data.astype(np.float32)
    y_all = digits.target.astype(np.int64)

    x_train, x_temp, y_train, y_temp = train_test_split(
        x_all, y_all, test_size=0.35, random_state=seed, stratify=y_all
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train).astype(np.float32)
    x_val_s = scaler.transform(x_val).astype(np.float32)
    x_test_s = scaler.transform(x_test).astype(np.float32)

    split_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        split_path,
        x_train=x_train_s,
        y_train=y_train,
        x_val=x_val_s,
        y_val=y_val,
        x_test=x_test_s,
        y_test=y_test,
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
    )
    return {
        "x_train": x_train_s,
        "y_train": y_train,
        "x_val": x_val_s,
        "y_val": y_val,
        "x_test": x_test_s,
        "y_test": y_test,
    }


def train_mlp_fp32(
    x_train: np.ndarray,
    y_train: np.ndarray,
    hidden_layers: tuple[int, ...] = (128, 64),
    max_iter: int = 250,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Train a ReLU MLP classifier with scikit-learn and extract FP32 weights."""
    clf = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=max_iter,
        random_state=seed,
        early_stopping=False,
    )
    clf.fit(x_train, y_train)
    weights = [w.astype(np.float32) for w in clf.coefs_]
    biases = [b.astype(np.float32) for b in clf.intercepts_]
    return weights, biases


def fine_tune_mlp_fp32(
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 12,
    lr: float = 0.01,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Lightweight pure-NumPy SGD fine-tuning recovery after structured pruning."""
    if epochs <= 0:
        return [w.copy() for w in weights], [b.copy() for b in biases]

    rng = np.random.default_rng(seed)
    ws = [w.astype(np.float32).copy() for w in weights]
    bs = [b.astype(np.float32).copy() for b in biases]
    n_samples = x_train.shape[0]
    n_layers = len(ws)

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx]
            yb = y_train[idx]

            # Forward pass caching activations
            acts = [xb]
            pre_acts: list[np.ndarray] = []
            h = xb
            for l in range(n_layers - 1):
                z = h @ ws[l] + bs[l]
                pre_acts.append(z)
                h = np.maximum(0.0, z)
                acts.append(h)
            logits = h @ ws[-1] + bs[-1]
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

            # Cross-entropy gradient
            grad = probs
            grad[np.arange(len(yb)), yb] -= 1.0
            grad /= float(len(yb))

            for l in range(n_layers - 1, -1, -1):
                gw = acts[l].T @ grad + 1e-4 * ws[l]
                gb = np.sum(grad, axis=0)
                if l > 0:
                    grad_prev = grad @ ws[l].T
                    grad = grad_prev * (pre_acts[l - 1] > 0.0)
                ws[l] -= lr * gw.astype(np.float32)
                bs[l] -= lr * gb.astype(np.float32)

    return ws, bs


def compute_mac_count(layers_meta: list[dict[str, Any]], arrays: dict[str, np.ndarray]) -> int:
    """Compute exact multiply-accumulate operations per sample."""
    total_macs = 0
    for meta in layers_meta:
        idx = meta["idx"]
        if meta["kind"] == "svd":
            u = arrays[f"u_{idx}"]
            vt = arrays[f"vt_{idx}"]
            total_macs += int(u.shape[0] * u.shape[1] + vt.shape[0] * vt.shape[1])
        else:
            w = arrays[f"w_{idx}"]
            total_macs += int(w.shape[0] * w.shape[1])
    return total_macs


def save_compressed_artifact(
    artifact_path: Path,
    architecture_id: str,
    compression_method: str,
    precision: str,
    quant_granularity: str,
    fine_tuned: bool,
    bundle: dict[str, Any],
) -> tuple[str, float]:
    """Save compressed model artifact as deflate-compressed .npz and return (sha256_short, size_kb)."""
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "architecture_id": architecture_id,
        "compression_method": compression_method,
        "precision": precision,
        "quant_granularity": quant_granularity,
        "fine_tuned": fine_tuned,
        "layers_meta": bundle["layers_meta"],
        "saturation_pct": bundle["saturation_pct"],
        "scale_mean": bundle["scale_mean"],
        "zero_point": bundle["zero_point"],
    }
    payload = dict(bundle["arrays"])
    payload["_metadata_json"] = np.array(json.dumps(metadata), dtype=np.str_)
    np.savez_compressed(artifact_path, **payload)

    raw_bytes = artifact_path.read_bytes()
    sha_short = hashlib.sha256(raw_bytes).hexdigest()[:12]
    size_kb = round(len(raw_bytes) / 1024.0, 3)
    return sha_short, size_kb


def load_artifact(artifact_path: Path) -> dict[str, Any]:
    """Load a serialized .npz model artifact from disk."""
    with np.load(artifact_path, allow_pickle=False) as data:
        metadata = json.loads(str(data["_metadata_json"].item()))
        arrays = {k: data[k] for k in data.files if k != "_metadata_json"}
    return {"metadata": metadata, "arrays": arrays}


def forward_artifact(
    artifact: dict[str, Any],
    x: np.ndarray,
    compute_mode: str = "blas_fast",
) -> np.ndarray:
    """Execute forward pass on a loaded .npz artifact (FP32, FP16, INT8, or SVD).

    - compute_mode="blas_fast" (default): Keeps weights compressed in RAM (INT8 0.25x,
      FP16 0.50x) and executes matmul on OpenBLAS FP32 SIMD for genuine CPU speedup.
    - compute_mode="strict_low_prec": Executes native float16@float16 and int32@int32
      accumulation (no silent int8 overflow, but hits slow NumPy scalar loops on x86_64).
    """
    meta_list = artifact["metadata"]["layers_meta"]
    arrays = artifact["arrays"]
    h = x.astype(np.float32, copy=False)
    n_layers = len(meta_list)
    int8_mode = "w8a32_blas" if compute_mode == "blas_fast" else "int32_accum"

    for pos, meta in enumerate(meta_list):
        idx = meta["idx"]
        prec = meta["precision"]
        kind = meta["kind"]
        b = arrays[f"b_{idx}"]

        if kind == "svd":
            if prec == "fp16":
                if compute_mode == "blas_fast":
                    z = (h @ arrays[f"u_{idx}"].astype(np.float32)) @ arrays[f"vt_{idx}"].astype(np.float32) + b.astype(np.float32)
                else:
                    h16 = h.astype(np.float16)
                    z = ((h16 @ arrays[f"u_{idx}"]) @ arrays[f"vt_{idx}"]).astype(np.float32) + b.astype(np.float32)
            elif prec == "int8":
                mid = int8_linear_forward(
                    h,
                    arrays[f"u_{idx}"],
                    arrays[f"u_scale_{idx}"],
                    np.zeros(arrays[f"u_{idx}"].shape[1], dtype=np.float32),
                    compute_mode=int8_mode,
                )
                z = int8_linear_forward(
                    mid,
                    arrays[f"vt_{idx}"],
                    arrays[f"vt_scale_{idx}"],
                    b,
                    compute_mode=int8_mode,
                )
            else:
                z = (h @ arrays[f"u_{idx}"]) @ arrays[f"vt_{idx}"] + b
        else:
            if prec == "fp16":
                if compute_mode == "blas_fast":
                    z = h @ arrays[f"w_{idx}"].astype(np.float32) + b.astype(np.float32)
                else:
                    h16 = h.astype(np.float16)
                    z = (h16 @ arrays[f"w_{idx}"] + b).astype(np.float32)
            elif prec == "int8":
                z = int8_linear_forward(
                    h,
                    arrays[f"w_{idx}"],
                    arrays[f"w_scale_{idx}"],
                    b,
                    compute_mode=int8_mode,
                )
            else:
                z = h @ arrays[f"w_{idx}"] + b

        if pos < n_layers - 1:
            h = np.maximum(0.0, z)
        else:
            h = z

    return h


def build_candidate_artifact(
    base_weights: list[np.ndarray],
    base_biases: list[np.ndarray],
    architecture_id: str,
    prune_ratio: float,
    precision: str,
    quant_granularity: str,
    svd_rank: int | None,
    fine_tune_epochs: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    artifact_path: Path,
    compression_method: str,
    layer_precisions: dict[int, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Apply pruning, optional fine-tuning, SVD, and precision conversion, then save .npz."""
    ws, bs = structured_l1_prune_mlp(base_weights, base_biases, prune_ratio)
    fine_tuned = False
    if prune_ratio > 0.0 and fine_tune_epochs > 0:
        ws, bs = fine_tune_mlp_fp32(ws, bs, x_train, y_train, epochs=fine_tune_epochs)
        fine_tuned = True

    svd_layers: dict[int, int] = {}
    if svd_rank is not None and svd_rank > 0:
        # Factorize largest hidden-to-hidden or input-to-hidden layer (idx 0 or 1)
        target_idx = 1 if len(ws) >= 3 else 0
        svd_layers[target_idx] = svd_rank

    bundle = convert_mlp_to_precision(
        ws,
        bs,
        precision=precision,
        quant_granularity=quant_granularity,
        svd_layers=svd_layers,
        layer_precisions=layer_precisions,
    )
    sha_short, size_kb = save_compressed_artifact(
        artifact_path=artifact_path,
        architecture_id=architecture_id,
        compression_method=compression_method,
        precision=precision,
        quant_granularity=quant_granularity,
        fine_tuned=fine_tuned,
        bundle=bundle,
    )
    mac_count = compute_mac_count(bundle["layers_meta"], bundle["arrays"])
    return {
        "sha256_short": sha_short,
        "artifact_size_kb": size_kb,
        "tensor_memory_kb": bundle["tensor_memory_kb"],
        "mac_count": mac_count,
        "saturation_pct": bundle["saturation_pct"],
        "fine_tuned": fine_tuned,
        "layers_meta": bundle["layers_meta"],
    }
