# Untitled prompt

---

## You

[Attachment: SAGE-Edge_Team_Role_Prompts_and_Execution_Handbook.pdf]

I want a Python model that can compress data processing using int8 and fp 32 models, so generate where I should be able to use them in a Raspberry Pi desktop so I can use them as an dashboard with cpu run time, operations that we can show change memory and ram usage with pyrthon files just mention the operations with different charecterstics that can help in int8 and fp32 and fp16 band etcYou can demonstrate how precision formats (FP32, FP16, INT8) change memory and RAM usage in Python using array allocation, type casting, and matrix multiplication. and etc. Self-adaptive, energy-aware Edge AI runtime · editable technical overview in Raspberry Pi desktop to execute i want an working model

---

## AI Studio

Below is a complete, runnable **SAGE-EDGE** Python prototype designed specifically for **Raspberry Pi 4 (4 GB RAM, Raspberry Pi OS Desktop)**. It follows your handbook’s technical requirements and data contract:

* **Real neural model & compression variants:** Trains two real neural MLPs (`full` and width-compressed `compact`) on the built-in `load_digits` dataset and exports genuine **FP32**, **FP16**, and **INT8** NumPy artifacts (`6` candidates total).
* **Standalone FP32 / FP16 / INT8 Operations Lab:** Demonstrates **array allocation**, **type casting**, **matrix multiplication**, **compression ratios**, **quantization error**, **CPU runtime**, and **peak memory usage** directly on your Pi.
* **Self-adaptive runtime controller:** Monitors real Pi CPU/RAM (`psutil`), enforces latency/memory/energy constraints with cooldown/hysteresis, runs unattended scripted profile switches, detects infeasible profiles honestly, and logs events using your handbook’s exact JSON contract.
* **Live Streamlit dashboard:** Displays real metrics, explicit provenance badges (`measured` / `estimated` / `simulated` / `unavailable`), baseline comparisons, and an interactive precision lab.

> **Compliance note (from Handbook p. 4):** AICUXORA requires solution code to be authored during the active sprint window and recommends confirming AI-generated implementation code rules with organizers before submission. Treat this code as a reference/learning blueprint and verify organizer rules, attribution, and commit provenance before submitting.

---

## 1. Precision Format & Operation Characteristics (Raspberry Pi 4)

| Format | Bits / Bytes per Value | Memory vs FP32 | Typical Operation & Math | Pi 4 (ARM Cortex-A72) Runtime Note |
| :--- | :--- | :--- | :--- | :--- |
| **FP32** (`np.float32`) | 32-bit / **4 bytes** | 1.0× (baseline) | Direct array allocation & NEON SIMD matrix multiplication (`a @ b`) | Native hardware SIMD support; best numerical accuracy and fastest floating-point compute on Pi 4. |
| **FP16** (`np.float16`) | 16-bit / **2 bytes** | **0.5× (50% saved)** | Type casting (`.astype(np.float16)`), compact weight storage, half-precision matmul | Halves RAM and tensor size. **Important hardware nuance:** Cortex-A72 lacks native FP16 arithmetic acceleration, so `float16` matmul can be *slower* than FP32 on Pi 4 despite saving RAM. |
| **INT8** (`np.int8`) | 8-bit / **1 byte** | **0.25× (75% saved)** | Symmetric quantization (`clip(round(x/scale), -127, 127)`), **`int32` accumulator** matmul (`a_q.astype(int32) @ b_q.astype(int32)`), dequantization | Smallest weight storage and disk footprint. Small accuracy drop (quantization noise). Direct `int8 @ int8` would overflow in NumPy, so `int32` accumulation is required for correct results. |
| **Structural Compression** | Fewer weights | Up to **~7× smaller** vs full | Width reduction (`64→128→64→10` vs `64→32→10`) + `.npz` deflate storage | Reduces both RAM and total multiply-accumulate operations (FLOPs/MACs), lowering latency and estimated energy. |

*Energy provenance note:* Without an external power meter (e.g., INA219 I²C sensor or USB meter), Raspberry Pi 4 cannot natively report per-inference energy in Python. Therefore, all energy figures in this code are explicitly labeled `"energy_source": "estimated"` using a documented incremental compute-power model (`2.5 W × latency_s`), never falsely claimed as `"measured"`.

---

## 2. Project Folder Structure

Create a directory `~/sage-edge-demo/` with these 5 files:

```text
sage-edge-demo/
├── requirements.txt
├── precision_ops_lab.py      # Standalone FP32/FP16/INT8 allocation, casting, matmul & RAM demo
├── train_and_quantize.py   # Trains full & compact MLPs, exports FP32/FP16/INT8, benchmarks & saves manifest
├── runtime_controller.py   # Self-adaptive controller, cooldown/hysteresis, scripted test & baseline comparison
└── dashboard_app.py        # Streamlit live dashboard for Raspberry Pi Desktop
```

---

## 3. Code Files

### `requirements.txt`
```text
numpy>=1.24
pandas>=2.0
psutil>=5.9
scikit-learn>=1.3
streamlit>=1.32
```

### `precision_ops_lab.py`
Measures real **array allocation**, **type casting**, **matrix multiplication**, **compression ratio**, **peak Python/NumPy memory (`tracemalloc`)**, **process RSS**, and **numerical error vs FP32**.

```python
"""
precision_ops_lab.py
Demonstrates how FP32, FP16, and INT8 affect memory, RAM allocation,
CPU runtime, compression ratio, and numerical accuracy on Raspberry Pi 4.
"""

import time
import tracemalloc
import numpy as np
import pandas as pd
import psutil


def symmetric_quantize_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor quantization from float to signed INT8 [-127, 127]."""
    max_abs = float(np.max(np.abs(x)))
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def _measure_op(fn, repeats: int = 5):
    """Runs warmup + timed repeats, tracking median CPU time and peak allocation."""
    # Warmup
    _ = fn()

    times_ms = []
    peak_kb = 0.0
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 ** 2)

    tracemalloc.start()
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_after_mb = proc.memory_info().rss / (1024 ** 2)
    peak_kb = peak_bytes / 1024.0
    return result, float(np.median(times_ms)), float(np.percentile(times_ms, 95)), peak_kb, rss_after_mb - rss_before_mb


def run_precision_lab(matrix_size: int = 256, repeats: int = 5, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """
    Executes array allocation, type casting, and matrix multiplication
    across FP32, FP16, and INT8 (with honest INT32 accumulation + dequantization).
    """
    rng = np.random.default_rng(seed)
    base_a = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
    base_b = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)

    # Reference FP32 matmul result for error calculations
    ref_c = base_a @ base_b
    ref_bytes = base_a.nbytes + base_b.nbytes

    rows = []

    def add_row(op_name: str, precision: str, stored_bytes: int, med_ms: float, p95_ms: float,
                peak_kb: float, rss_delta_mb: float, mae: float | None, max_err: float | None, note: str):
        rows.append({
            "operation": op_name,
            "precision": precision,
            "tensor_bytes_kb": round(stored_bytes / 1024.0, 2),
            "compression_vs_fp32": round(ref_bytes / max(stored_bytes, 1), 2),
            "median_ms": round(med_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "peak_alloc_kb": round(peak_kb, 2),
            "rss_delta_mb": round(rss_delta_mb, 3),
            "mae_vs_fp32": None if mae is None else round(mae, 5),
            "max_err_vs_fp32": None if max_err is None else round(max_err, 5),
            "notes": note,
        })

    # 1) Array Allocation
    for label, dtype in [("FP32", np.float32), ("FP16", np.float16), ("INT8", np.int8)]:
        (a_buf, b_buf), med, p95, pkb, rss_d = _measure_op(
            lambda d=dtype: (
                np.ones((matrix_size, matrix_size), dtype=d),
                np.ones((matrix_size, matrix_size), dtype=d),
            ),
            repeats=repeats,
        )
        add_row(
            "Array Allocation", label, a_buf.nbytes + b_buf.nbytes, med, p95, pkb, rss_d,
            None, None, f"2x ({matrix_size}x{matrix_size}) contiguous arrays"
        )

    # 2) Type Casting / Quantization
    _, med, p95, pkb, rss_d = _measure_op(lambda: (base_a.copy(), base_b.copy()), repeats=repeats)
    add_row("Type Casting", "FP32", base_a.nbytes + base_b.nbytes, med, p95, pkb, rss_d, 0.0, 0.0, "Identity copy baseline")

    (a16, b16), med, p95, pkb, rss_d = _measure_op(
        lambda: (base_a.astype(np.float16), base_b.astype(np.float16)), repeats=repeats
    )
    err16 = np.abs(a16.astype(np.float32) - base_a)
    add_row(
        "Type Casting", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, rss_d,
        float(np.mean(err16)), float(np.max(err16)), "Direct float32 -> float16 cast"
    )

    ((a8, sa), (b8, sb)), med, p95, pkb, rss_d = _measure_op(
        lambda: (symmetric_quantize_int8(base_a), symmetric_quantize_int8(base_b)), repeats=repeats
    )
    err8 = np.abs(a8.astype(np.float32) * sa - base_a)
    add_row(
        "Type Casting", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, rss_d,
        float(np.mean(err8)), float(np.max(err8)), "Symmetric quantize ([-127, 127] + scale)"
    )

    # 3) Matrix Multiplication (GEMM)
    c32, med, p95, pkb, rss_d = _measure_op(lambda: base_a @ base_b, repeats=repeats)
    add_row(
        "Matrix Multiply", "FP32", base_a.nbytes + base_b.nbytes, med, p95, pkb, rss_d,
        0.0, 0.0, "Native NEON SIMD FP32 GEMM"
    )

    c16, med, p95, pkb, rss_d = _measure_op(lambda: a16 @ b16, repeats=repeats)
    mm_err16 = np.abs(c16.astype(np.float32) - ref_c)
    add_row(
        "Matrix Multiply", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, rss_d,
        float(np.mean(mm_err16)), float(np.max(mm_err16)),
        "May be slower on Pi 4 (no native FP16 ALU)"
    )

    def int8_gemm():
        acc = a8.astype(np.int32) @ b8.astype(np.int32)
        return acc.astype(np.float32) * (sa * sb)

    c8, med, p95, pkb, rss_d = _measure_op(int8_gemm, repeats=repeats)
    mm_err8 = np.abs(c8 - ref_c)
    add_row(
        "Matrix Multiply", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, rss_d,
        float(np.mean(mm_err8)), float(np.max(mm_err8)),
        "INT8 storage + INT32 accumulation + dequantize"
    )

    meta = {
        "matrix_size": matrix_size,
        "repeats": repeats,
        "cpu_percent_after": psutil.cpu_percent(interval=0.1),
        "ram_used_mb": round(psutil.virtual_memory().used / (1024 ** 2), 1),
        "ram_total_mb": round(psutil.virtual_memory().total / (1024 ** 2), 1),
        "energy_source": "unavailable",
    }
    return pd.DataFrame(rows), meta


if __name__ == "__main__":
    df, meta = run_precision_lab(matrix_size=256, repeats=5)
    print(f"\n=== SAGE-EDGE Precision Ops Lab (matrix={meta['matrix_size']}x{meta['matrix_size']}) ===")
    print(df.to_string(index=False))
    print(f"\nSystem RAM: {meta['ram_used_mb']} / {meta['ram_total_mb']} MB | CPU: {meta['cpu_percent_after']}%")
```

---

### `train_and_quantize.py`
Trains **two genuine neural MLP architectures** (`mlp_full`: `64→128→64→10`, `mlp_compact`: `64→32→10`), exports **6 real artifacts** (`FP32`, `FP16`, `INT8` for each), benchmarks every candidate reloaded from disk, and writes `artifacts/candidate_manifest.json` + raw CSV logs matching your handbook’s contract.

```python
"""
train_and_quantize.py
Trains compact & full neural MLP classifiers on sklearn's public digits dataset,
exports real FP32 / FP16 / INT8 NumPy artifacts, benchmarks each reloaded from disk,
and writes artifacts/candidate_manifest.json + raw CSV logs.
"""

import hashlib
import json
import os
import platform
import time
import tracemalloc
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

ARTIFACTS_DIR = "artifacts"
RESULTS_DIR = "results"
BATCH_SIZE = 32
TIMED_RUNS = 40
WARMUP_RUNS = 5
# Assumed incremental active CPU power on Raspberry Pi 4 (Watts) for TRANSPARENT ESTIMATES only.
ESTIMATED_ACTIVE_CPU_WATTS = 2.5


def quantize_int8(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def save_variant_artifact(clf: MLPClassifier, precision: str, path: str) -> dict:
    """Exports trained MLP weights into FP32, FP16, or INT8 compressed .npz artifact."""
    payload = {"num_layers": np.array([len(clf.coefs_)], dtype=np.int32), "precision": np.array([precision])}
    total_tensor_bytes = 0

    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        w32 = w.astype(np.float32)
        b32 = b.astype(np.float32)
        if precision == "fp32":
            payload[f"W{i}"] = w32
            payload[f"b{i}"] = b32
            total_tensor_bytes += w32.nbytes + b32.nbytes
        elif precision == "fp16":
            w16 = w32.astype(np.float16)
            b16 = b32.astype(np.float16)
            payload[f"W{i}"] = w16
            payload[f"b{i}"] = b16
            total_tensor_bytes += w16.nbytes + b16.nbytes
        elif precision == "int8":
            wq, sw = quantize_int8(w32)
            payload[f"W{i}"] = wq
            payload[f"sw{i}"] = np.array([sw], dtype=np.float32)
            payload[f"b{i}"] = b32  # Keep biases in FP32 for numerical stability
            total_tensor_bytes += wq.nbytes + b32.nbytes + 4
        else:
            raise ValueError(f"Unsupported precision: {precision}")

    np.savez_compressed(path, **payload)
    return {
        "tensor_bytes": total_tensor_bytes,
        "artifact_size_kb": round(os.path.getsize(path) / 1024.0, 2),
        "sha256_short": sha256_file(path),
    }


def load_artifact(path: str) -> dict:
    data = np.load(path, allow_pickle=False)
    num_layers = int(data["num_layers"][0])
    precision = str(data["precision"][0])
    layers = []
    for i in range(num_layers):
        layer = {"W": data[f"W{i}"], "b": data[f"b{i}"]}
        if precision == "int8":
            layer["sw"] = float(data[f"sw{i}"][0])
        layers.append(layer)
    return {"precision": precision, "layers": layers}


def predict_proba_like(model: dict, x: np.ndarray) -> np.ndarray:
    """Runs genuine forward-pass neural inference in FP32, FP16, or INT8."""
    precision = model["precision"]
    layers = model["layers"]
    n_layers = len(layers)

    if precision == "fp32":
        a = x.astype(np.float32, copy=False)
        for i, layer in enumerate(layers):
            z = a @ layer["W"] + layer["b"]
            a = np.maximum(0.0, z) if i < n_layers - 1 else z
        return a

    if precision == "fp16":
        a = x.astype(np.float16)
        for i, layer in enumerate(layers):
            z = a @ layer["W"] + layer["b"]
            z = np.clip(z, -65000.0, 65000.0)
            a = np.maximum(np.float16(0.0), z) if i < n_layers - 1 else z
        return a.astype(np.float32)

    if precision == "int8":
        a = x.astype(np.float32, copy=False)
        for i, layer in enumerate(layers):
            aq, sa = quantize_int8(a)
            # Honest INT8 matmul using INT32 accumulation + dequantization
            acc = aq.astype(np.int32) @ layer["W"].astype(np.int32)
            z = acc.astype(np.float32) * (sa * layer["sw"]) + layer["b"]
            a = np.maximum(0.0, z) if i < n_layers - 1 else z
        return a

    raise ValueError(f"Unsupported precision: {precision}")


def predict_classes(model: dict, x: np.ndarray) -> np.ndarray:
    return np.argmax(predict_proba_like(model, x), axis=1)


def prepare_dataset(seed: int = 42):
    digits = load_digits()
    X = (digits.data / 16.0).astype(np.float32)
    y = digits.target.astype(np.int32)
    # Fixed split: 60% train, 20% val (selection), 20% held-out test (reporting only)
    X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.25, random_state=seed, stratify=y_rem)
    return X_train, X_val, X_test, y_train, y_val, y_test


def benchmark_candidate(model: dict, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    val_acc = float(np.mean(predict_classes(model, X_val) == y_val) * 100.0)
    test_acc = float(np.mean(predict_classes(model, X_test) == y_test) * 100.0)

    batch = X_val[:BATCH_SIZE]
    for _ in range(WARMUP_RUNS):
        _ = predict_classes(model, batch)

    tracemalloc.start()
    latencies_ms = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        _ = predict_classes(model, batch)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    med_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    # Transparent model estimate: Power(W) * latency(s) * 1000 = mJ per batch inference
    est_energy_mj = ESTIMATED_ACTIVE_CPU_WATTS * med_ms

    return {
        "validation_accuracy_pct": round(val_acc, 2),
        "test_accuracy_pct": round(test_acc, 2),
        "median_latency_ms": round(med_ms, 4),
        "p95_latency_ms": round(p95_ms, 4),
        "peak_memory_mb": round(peak_bytes / (1024 ** 2), 4),
        "energy_per_inference_mj": round(est_energy_mj, 4),
        "energy_source": "estimated",
        "raw_latencies_ms": [round(v, 4) for v in latencies_ms],
    }


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_dataset(seed=42)
    np.savez_compressed(
        os.path.join(ARTIFACTS_DIR, "digits_eval_split.npz"),
        X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test
    )

    arch_specs = [
        ("mlp_full_128_64", "none", (128, 64)),
        ("mlp_compact_32", "width_pruned_compact", (32,)),
    ]

    manifest_candidates = []
    raw_rows = []

    print(f"=== SAGE-EDGE Training & Quantization ({run_id}) ===")
    print(f"Hardware: {platform.machine()} | OS: {platform.system()} {platform.release()} | "
          f"RAM: {round(psutil.virtual_memory().total / (1024**3), 2)} GB | CPUs: {psutil.cpu_count()}")
    print(f"Dataset: sklearn load_digits | Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    for arch_id, comp_level, hidden in arch_specs:
        print(f"\nTraining {arch_id} hidden={hidden} ...")
        clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", max_iter=350, random_state=42)
        clf.fit(X_train, y_train)
        param_count = sum(w.size + b.size for w, b in zip(clf.coefs_, clf.intercepts_))

        for precision in ["fp32", "fp16", "int8"]:
            cand_id = f"{arch_id}_{precision}"
            art_path = os.path.join(ARTIFACTS_DIR, f"{cand_id}.npz")
            art_meta = save_variant_artifact(clf, precision, art_path)

            # Always reload from disk so benchmarks reflect real deployable artifact
            loaded = load_artifact(art_path)
            bench = benchmark_candidate(loaded, X_val, y_val, X_test, y_test)

            record = {
                "candidate_id": cand_id,
                "architecture_id": arch_id,
                "compression_level": comp_level,
                "precision": precision,
                "param_count": int(param_count),
                "artifact_path": art_path,
                "artifact_size_kb": art_meta["artifact_size_kb"],
                "tensor_memory_kb": round(art_meta["tensor_bytes"] / 1024.0, 2),
                "sha256_short": art_meta["sha256_short"],
                "validation_accuracy_pct": bench["validation_accuracy_pct"],
                "test_accuracy_pct": bench["test_accuracy_pct"],
                "median_latency_ms": bench["median_latency_ms"],
                "p95_latency_ms": bench["p95_latency_ms"],
                "peak_memory_mb": bench["peak_memory_mb"],
                "energy_per_inference_mj": bench["energy_per_inference_mj"],
                "energy_source": bench["energy_source"],
                "benchmark_run_id": run_id,
                "batch_size": BATCH_SIZE,
            }
            manifest_candidates.append(record)
            print(
                f"  -> {cand_id:22s} | val={record['validation_accuracy_pct']:5.2f}% | "
                f"med={record['median_latency_ms']:.3f}ms | p95={record['p95_latency_ms']:.3f}ms | "
                f"tensor={record['tensor_memory_kb']:5.1f}KB | disk={record['artifact_size_kb']:5.1f}KB | "
                f"estE={record['energy_per_inference_mj']:.3f}mJ"
            )

            for idx, lat in enumerate(bench["raw_latencies_ms"]):
                raw_rows.append({
                    "benchmark_run_id": run_id,
                    "candidate_id": cand_id,
                    "architecture_id": arch_id,
                    "precision": precision,
                    "trial": idx + 1,
                    "batch_size": BATCH_SIZE,
                    "latency_ms": lat,
                    "energy_source": bench["energy_source"],
                })

    manifest = {
        "benchmark_run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "sklearn.datasets.load_digits (public, BSD-3-Clause)",
        "split_seed": 42,
        "batch_size": BATCH_SIZE,
        "timed_runs": TIMED_RUNS,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "ram_total_mb": round(psutil.virtual_memory().total / (1024 ** 2), 1),
            "cpu_count": psutil.cpu_count(),
        },
        "energy_model_note": (
            f"Estimated as {ESTIMATED_ACTIVE_CPU_WATTS} W incremental Pi 4 CPU power * latency(s). "
            "NOT metered hardware energy."
        ),
        "candidates": manifest_candidates,
    }

    manifest_path = os.path.join(ARTIFACTS_DIR, "candidate_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    raw_csv_path = os.path.join(RESULTS_DIR, f"raw_benchmark_{run_id}.csv")
    pd.DataFrame(raw_rows).to_csv(raw_csv_path, index=False)

    summary_csv_path = os.path.join(RESULTS_DIR, "summary.csv")
    pd.DataFrame(manifest_candidates).to_csv(summary_csv_path, index=False)

    print(f"\nSaved manifest: {manifest_path}")
    print(f"Saved raw trials: {raw_csv_path}")
    print(f"Saved summary: {summary_csv_path}")


if __name__ == "__main__":
    main()
```

---

### `runtime_controller.py`
Implements the handbook’s **minimum controller behavior** (hard constraint filtering, documented ranking objective, infeasible fallback, cooldown/hysteresis, exact JSONL runtime event fields, unattended scripted profile-change test, and baseline comparisons).

```python
"""
runtime_controller.py
Self-adaptive Edge AI controller that selects among measured model candidates
based on changing latency, memory, and energy budgets (no manual model picking).
Logs exact SAGE-EDGE runtime event fields to results/runtime_events.jsonl.
"""

import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil

from train_and_quantize import load_artifact, predict_classes

MANIFEST_PATH = os.path.join("artifacts", "candidate_manifest.json")
SPLIT_PATH = os.path.join("artifacts", "digits_eval_split.npz")
EVENTS_LOG_PATH = os.path.join("results", "runtime_events.jsonl")


class AdaptiveRuntimeController:
    def __init__(self, manifest_path: str = MANIFEST_PATH, cooldown_s: float = 2.0):
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(
                f"Manifest not found at {manifest_path}. Run `python train_and_quantize.py` first."
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.candidates = self.manifest["candidates"]
        self.models = {c["candidate_id"]: load_artifact(c["artifact_path"]) for c in self.candidates}
        self.cooldown_s = cooldown_s
        self.active_candidate_id: str | None = None
        self.last_switch_ts: float = 0.0

        split = np.load(SPLIT_PATH)
        self.X_test = split["X_test"]
        self.y_test = split["y_test"]

        os.makedirs("results", exist_ok=True)
        self.profiles = self._derive_profiles()

    def _derive_profiles(self) -> dict[str, dict]:
        """
        Derives profile thresholds dynamically from actual measured candidate costs
        so the adaptation test triggers real switches on both Pi 4 and dev laptops.
        """
        p95s = sorted(c["p95_latency_ms"] for c in self.candidates)
        mems = sorted(c["tensor_memory_kb"] for c in self.candidates)
        energies = sorted(c["energy_per_inference_mj"] for c in self.candidates)

        return {
            "normal": {
                "description": "Plenty of headroom; maximize validation accuracy.",
                "deadline_ms": round(max(p95s) * 2.0, 4),
                "memory_budget_kb": round(max(mems) * 2.0, 2),
                "energy_budget_mj": round(max(energies) * 2.0, 4),
                "request_queue_length": 1,
            },
            "memory_constrained": {
                "description": "Tight model-tensor RAM cap; forces quantization/compression.",
                "deadline_ms": round(max(p95s) * 2.0, 4),
                "memory_budget_kb": round(mems[2], 2),  # Allows only smaller half of candidates
                "energy_budget_mj": round(max(energies) * 2.0, 4),
                "request_queue_length": 4,
            },
            "strict_deadline": {
                "description": "Strict real-time latency budget under burst queue.",
                "deadline_ms": round(p95s[1], 4),  # Allows only the 2 fastest candidates
                "memory_budget_kb": round(max(mems) * 2.0, 2),
                "energy_budget_mj": round(max(energies) * 2.0, 4),
                "request_queue_length": 12,
            },
            "low_energy": {
                "description": "Low estimated energy budget per batch inference.",
                "deadline_ms": round(max(p95s) * 2.0, 4),
                "memory_budget_kb": round(max(mems) * 2.0, 2),
                "energy_budget_mj": round(energies[1], 4),
                "request_queue_length": 3,
            },
            "extreme_infeasible": {
                "description": "Impossible budget to verify honest infeasible reporting + fallback.",
                "deadline_ms": 0.001,
                "memory_budget_kb": 0.5,
                "energy_budget_mj": 0.001,
                "request_queue_length": 25,
            },
            "recovery_normal": {
                "description": "Constraints relaxed; controller recovers to best-accuracy model.",
                "deadline_ms": round(max(p95s) * 2.0, 4),
                "memory_budget_kb": round(max(mems) * 2.0, 2),
                "energy_budget_mj": round(max(energies) * 2.0, 4),
                "request_queue_length": 1,
            },
        }

    def _is_feasible(self, c: dict, profile: dict) -> bool:
        if c["p95_latency_ms"] > profile["deadline_ms"]:
            return False
        if c["tensor_memory_kb"] > profile["memory_budget_kb"]:
            return False
        if c.get("energy_source") != "unavailable" and profile.get("energy_budget_mj") is not None:
            if c["energy_per_inference_mj"] > profile["energy_budget_mj"]:
                return False
        return True

    def _get_candidate(self, cand_id: str) -> dict:
        return next(c for c in self.candidates if c["candidate_id"] == cand_id)

    def apply_profile(self, profile_id: str, ignore_cooldown: bool = False) -> dict:
        """Selects best feasible candidate automatically, executes real inference, and logs event."""
        profile = self.profiles[profile_id]
        now_ts = time.time()
        cpu_pct = psutil.cpu_percent(interval=0.05)
        mem_used_mb = round(psutil.virtual_memory().used / (1024 ** 2), 1)

        feasible = [c for c in self.candidates if self._is_feasible(c, profile)]
        # Documented objective: maximize validation accuracy, then minimize latency, then minimize energy
        feasible.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"], c["energy_per_inference_mj"]))

        prev_id = self.active_candidate_id
        error_msg = ""
        switch_success = True

        if not feasible:
            fallback = min(self.candidates, key=lambda c: (c["p95_latency_ms"], c["tensor_memory_kb"]))
            selected = fallback
            switch_success = False
            error_msg = "No candidate satisfies all hard constraints."
            reason = (
                f"INFEASIBLE profile '{profile_id}' (deadline={profile['deadline_ms']}ms, "
                f"mem={profile['memory_budget_kb']}KB, energy={profile['energy_budget_mj']}mJ); "
                f"fallback to lowest-cost '{selected['candidate_id']}'"
            )
            self.active_candidate_id = selected["candidate_id"]
            self.last_switch_ts = now_ts
        else:
            best = feasible[0]
            current = self._get_candidate(prev_id) if prev_id else None
            current_still_feasible = current is not None and self._is_feasible(current, profile)
            in_cooldown = (now_ts - self.last_switch_ts) < self.cooldown_s

            if current is not None and current_still_feasible and in_cooldown and not ignore_cooldown and best["candidate_id"] != prev_id:
                selected = current
                reason = f"COOLDOWN_HOLD '{selected['candidate_id']}' (still feasible; cooldown {self.cooldown_s}s)"
            else:
                selected = best
                if prev_id != selected["candidate_id"]:
                    self.active_candidate_id = selected["candidate_id"]
                    self.last_switch_ts = now_ts
                    reason = (
                        f"AUTO_SWITCH {prev_id or 'INIT'} -> {selected['candidate_id']} | "
                        f"{len(feasible)}/{len(self.candidates)} feasible | "
                        f"best acc={selected['validation_accuracy_pct']}%, p95={selected['p95_latency_ms']}ms, "
                        f"mem={selected['tensor_memory_kb']}KB"
                    )
                else:
                    reason = f"STAY '{selected['candidate_id']}' (already optimal feasible candidate)"

        # Run real live inference on a fixed 32-sample held-out batch
        batch_x = self.X_test[: self.manifest["batch_size"]]
        batch_y = self.y_test[: self.manifest["batch_size"]]
        t0 = time.perf_counter()
        preds = predict_classes(self.models[selected["candidate_id"]], batch_x)
        live_latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        sample_batch_acc = round(float(np.mean(preds == batch_y) * 100.0), 2)

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "profile_id": profile_id,
            "cpu_percent": cpu_pct,
            "memory_used_mb": mem_used_mb,
            "request_queue_length": profile["request_queue_length"],
            "deadline_ms": profile["deadline_ms"],
            "memory_budget_kb": profile["memory_budget_kb"],
            "energy_budget_mj": profile["energy_budget_mj"],
            "selected_candidate_id": selected["candidate_id"],
            "architecture_id": selected["architecture_id"],
            "precision": selected["precision"],
            "compression_level": selected["compression_level"],
            "switch_reason": reason,
            "switch_success": switch_success,
            "error_message": error_msg,
            "live_inference_ms": live_latency_ms,
            "live_sample_batch_acc_pct": sample_batch_acc,
            "energy_source": selected["energy_source"],
            "estimated_energy_mj": selected["energy_per_inference_mj"],
        }

        with open(EVENTS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

        return event

    def run_scripted_adaptation_test(self) -> list[dict]:
        """Unattended sequence proving automatic switching & recovery."""
        sequence = ["normal", "memory_constrained", "strict_deadline", "low_energy", "extreme_infeasible", "recovery_normal"]
        events = []
        for pid in sequence:
            events.append(self.apply_profile(pid, ignore_cooldown=True))
        return events

    def compare_baselines(self) -> pd.DataFrame:
        """
        Evaluates static FP32, fixed compression, fixed INT8, and SAGE-EDGE Adaptive
        under the exact same profile sequence.
        """
        sequence = ["normal", "memory_constrained", "strict_deadline", "low_energy", "recovery_normal"]
        strategies = {
            "Static (full FP32)": "mlp_full_128_64_fp32",
            "Fixed Compression (compact FP32)": "mlp_compact_32_fp32",
            "Fixed Precision (full INT8)": "mlp_full_128_64_int8",
            "SAGE-EDGE Adaptive": "ADAPTIVE",
        }

        summary_rows = []
        for name, target in strategies.items():
            deadline_misses = 0
            mem_violations = 0
            total_lat = 0.0
            total_energy = 0.0
            accs = []
            switches = 0
            last_id = None

            for pid in sequence:
                profile = self.profiles[pid]
                if target == "ADAPTIVE":
                    feasible = [c for c in self.candidates if self._is_feasible(c, profile)]
                    feasible.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"]))
                    c = feasible[0] if feasible else min(self.candidates, key=lambda x: x["p95_latency_ms"])
                else:
                    c = self._get_candidate(target)

                if c["p95_latency_ms"] > profile["deadline_ms"]:
                    deadline_misses += 1
                if c["tensor_memory_kb"] > profile["memory_budget_kb"]:
                    mem_violations += 1
                total_lat += c["median_latency_ms"]
                total_energy += c["energy_per_inference_mj"]
                accs.append(c["test_accuracy_pct"])
                if last_id is not None and c["candidate_id"] != last_id:
                    switches += 1
                last_id = c["candidate_id"]

            summary_rows.append({
                "strategy": name,
                "avg_test_acc_pct": round(float(np.mean(accs)), 2),
                "total_median_latency_ms": round(total_lat, 4),
                "total_est_energy_mj": round(total_energy, 4),
                "deadline_misses": deadline_misses,
                "memory_violations": mem_violations,
                "auto_switches": switches,
                "energy_source": "estimated",
            })

        return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    ctrl = AdaptiveRuntimeController()
    print("=== Running Unattended Scripted Profile Test ===")
    for ev in ctrl.run_scripted_adaptation_test():
        print(f"[{ev['profile_id']:18s}] -> {ev['selected_candidate_id']:22s} | "
              f"ok={str(ev['switch_success']):5s} | live={ev['live_inference_ms']:.3f}ms | {ev['switch_reason']}")
    print("\n=== Baseline vs Adaptive Comparison ===")
    print(ctrl.compare_baselines().to_string(index=False))
```

---

### `dashboard_app.py`
A clean, judge-ready **Streamlit** dashboard for **Raspberry Pi OS Desktop**. It never fabricates placeholder numbers when logs are missing, displays explicit provenance badges, lets you run both the **Self-Adaptive Runtime** and the **FP32/FP16/INT8 Precision Operations Lab**, and tracks real CPU/RAM live.

```python
"""
dashboard_app.py
Streamlit live dashboard for SAGE-EDGE on Raspberry Pi 4 OS Desktop.
Run: streamlit run dashboard_app.py
"""

import json
import os
import platform

import pandas as pd
import psutil
import streamlit as st

from precision_ops_lab import run_precision_lab
from runtime_controller import EVENTS_LOG_PATH, MANIFEST_PATH, AdaptiveRuntimeController

st.set_page_config(page_title="SAGE-EDGE | Adaptive Edge AI Runtime", layout="wide")


def load_events(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main():
    st.title("SAGE-EDGE — Self-Adaptive, Energy-Aware Edge AI Runtime")
    st.caption(
        f"Host: `{platform.system()} {platform.release()}` ({platform.machine()}) · "
        f"Python `{platform.python_version()}` · "
        f"CPU: **{psutil.cpu_percent(interval=0.05):.1f}%** (measured) · "
        f"RAM: **{psutil.virtual_memory().used / (1024**2):.0f} / "
        f"{psutil.virtual_memory().total / (1024**2):.0f} MB** (measured)"
    )

    if not os.path.exists(MANIFEST_PATH):
        st.error(
            "Model artifacts unavailable (`artifacts/candidate_manifest.json` not found). "
            "Run `python train_and_quantize.py` in your terminal first."
        )
        st.stop()

    if "controller" not in st.session_state:
        st.session_state["controller"] = AdaptiveRuntimeController()
    ctrl: AdaptiveRuntimeController = st.session_state["controller"]

    tab_live, tab_compare, tab_ops, tab_manifest = st.tabs([
        "1. Live Adaptive Runtime",
        "2. Baseline Comparisons & Logs",
        "3. FP32 / FP16 / INT8 Ops Lab",
        "4. Model Manifest & Provenance",
    ])

    # ---- TAB 1: LIVE ADAPTIVE RUNTIME ----
    with tab_live:
        st.subheader("Trigger Resource / Workload Profile (No manual model selection)")
        col_btn1, col_btn2 = st.columns([3, 1])
        with col_btn1:
            selected_profile = st.selectbox(
                "Choose a resource profile to send to the controller:",
                options=list(ctrl.profiles.keys()),
                format_func=lambda k: f"{k} — {ctrl.profiles[k]['description']}",
            )
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Apply Profile (controller decides model)", type="primary"):
                    ev = ctrl.apply_profile(selected_profile)
                    st.session_state["last_event"] = ev
            with c2:
                if st.button("Run Unattended Scripted Adaptation Test"):
                    evs = ctrl.run_scripted_adaptation_test()
                    st.session_state["last_event"] = evs[-1]
                    st.success(f"Executed {len(evs)} unattended profile transitions.")
        with col_btn2:
            prof = ctrl.profiles[selected_profile]
            st.markdown("**Active Profile Budgets** (`simulated`)")
            st.write(f"- Deadline: `{prof['deadline_ms']} ms`")
            st.write(f"- Tensor RAM: `{prof['memory_budget_kb']} KB`")
            st.write(f"- Est. Energy: `{prof['energy_budget_mj']} mJ`")
            st.write(f"- Queue Length: `{prof['request_queue_length']}`")

        st.divider()
        events_df = load_events(EVENTS_LOG_PATH)
        last_ev = st.session_state.get("last_event")
        if last_ev is None and not events_df.empty:
            last_ev = events_df.iloc[-1].to_dict()

        if last_ev is None:
            st.info("No runtime events yet. Click **Apply Profile** or **Run Unattended Scripted Adaptation Test**.")
        else:
            st.subheader("Active Runtime Decision")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Active Candidate", last_ev["selected_candidate_id"])
            m2.metric("Precision", last_ev["precision"].upper())
            m3.metric("Live Inference (batch=32)", f"{last_ev['live_inference_ms']} ms")
            m4.metric("Est. Energy", f"{last_ev['estimated_energy_mj']} mJ", help="energy_source: estimated")
            m5.metric("Switch Status", "OK" if last_ev["switch_success"] else "INFEASIBLE")

            st.markdown(
                f"**Last Switch Reason:** `{last_ev['switch_reason']}`  \n"
                f"**Provenance:** CPU/RAM/Latency = `measured` · Energy = `{last_ev['energy_source']}` · "
                f"Profile Limits = `simulated`"
            )
            if last_ev.get("error_message"):
                st.warning(last_ev["error_message"])

            if not events_df.empty:
                st.subheader("Recent Runtime Event Log")
                cols = [
                    "timestamp", "profile_id", "selected_candidate_id", "precision",
                    "cpu_percent", "memory_used_mb", "live_inference_ms", "switch_success", "switch_reason"
                ]
                st.dataframe(events_df.tail(15)[cols], use_container_width=True)

    # ---- TAB 2: BASELINE COMPARISONS & LOGS ----
    with tab_compare:
        st.subheader("Static vs Fixed-Compression vs Fixed-Precision vs Adaptive")
        st.caption("Evaluated under the identical 5-step profile sequence. Energy source: `estimated`.")
        comp_df = ctrl.compare_baselines()
        st.dataframe(comp_df, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Total Median Latency (ms) — lower is better**")
            st.bar_chart(comp_df.set_index("strategy")["total_median_latency_ms"])
        with c2:
            st.markdown("**Constraint Violations (Deadline + Memory) — lower is better**")
            viol_df = comp_df.set_index("strategy")[["deadline_misses", "memory_violations"]]
            st.bar_chart(viol_df)

        st.markdown("**Download Raw Runtime Logs**")
        if os.path.exists(EVENTS_LOG_PATH):
            with open(EVENTS_LOG_PATH, "r", encoding="utf-8") as f:
                st.download_button("Download runtime_events.jsonl", f.read(), file_name="runtime_events.jsonl")

    # ---- TAB 3: PRECISION OPERATIONS LAB ----
    with tab_ops:
        st.subheader("Interactive FP32 / FP16 / INT8 Operations Lab")
        st.caption(
            "Runs real **array allocation**, **type casting/quantization**, and **matrix multiplication** "
            "live on this CPU, tracking measured latency (`time.perf_counter`), peak allocation (`tracemalloc`), "
            "compression ratio, and numerical error vs FP32."
        )
        o1, o2, o3 = st.columns([1, 1, 2])
        with o1:
            mat_size = st.selectbox("Matrix Size (N × N)", [128, 256, 384, 512], index=1)
        with o2:
            reps = st.slider("Timed Repeats", min_value=3, max_value=15, value=5)
        with o3:
            st.write("")
            run_lab = st.button("Run Live Precision Benchmark", type="primary")

        if run_lab or "ops_df" not in st.session_state:
            with st.spinner(f"Measuring FP32 / FP16 / INT8 on {mat_size}x{mat_size} matrices..."):
                ops_df, ops_meta = run_precision_lab(matrix_size=mat_size, repeats=reps)
                st.session_state["ops_df"] = ops_df
                st.session_state["ops_meta"] = ops_meta

        ops_df = st.session_state["ops_df"]
        st.dataframe(ops_df, use_container_width=True)

        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Tensor Memory (KB) by Operation & Precision**")
            mem_pivot = ops_df.pivot(index="operation", columns="precision", values="tensor_bytes_kb")
            st.bar_chart(mem_pivot)
        with p2:
            st.markdown("**Median Latency (ms) by Operation & Precision**")
            lat_pivot = ops_df.pivot(index="operation", columns="precision", values="median_ms")
            st.bar_chart(lat_pivot)

        st.info(
            "**Pi 4 Observation:** Notice how **FP16** cuts tensor RAM in half and **INT8** cuts it to 1/4, "
            "while **FP16 matrix multiplication** may run *slower* than FP32 on Raspberry Pi 4 (Cortex-A72) "
            "because Pi 4 has native NEON SIMD for FP32 but no dedicated FP16 arithmetic unit."
        )

    # ---- TAB 4: MODEL MANIFEST & PROVENANCE ----
    with tab_manifest:
        st.subheader("Measured Candidate Manifest (`artifacts/candidate_manifest.json`)")
        cand_df = pd.DataFrame(ctrl.manifest["candidates"])
        st.dataframe(cand_df, use_container_width=True)

        m1, m2 = st.columns(2)
        with m1:
            st.markdown("**Disk Artifact Size (KB) & Tensor Memory (KB)**")
            st.bar_chart(cand_df.set_index("candidate_id")[["tensor_memory_kb", "artifact_size_kb"]])
        with m2:
            st.markdown("**Validation vs Held-Out Test Accuracy (%)**")
            st.bar_chart(cand_df.set_index("candidate_id")[["validation_accuracy_pct", "test_accuracy_pct"]])

        st.json({
            "dataset": ctrl.manifest["dataset"],
            "benchmark_run_id": ctrl.manifest["benchmark_run_id"],
            "batch_size": ctrl.manifest["batch_size"],
            "platform": ctrl.manifest["platform"],
            "energy_model_note": ctrl.manifest["energy_model_note"],
        })


if __name__ == "__main__":
    main()
```

---

## 4. Step-by-Step Setup & Execution on Raspberry Pi 4 Desktop

Open **Terminal** on Raspberry Pi OS Desktop (or over SSH):

```bash
# 1. Install system scientific packages via apt (avoids slow ARM builds, per Handbook p. 13)
sudo apt update
sudo apt install -y python3-venv python3-pip python3-numpy python3-sklearn

# 2. Create project folder and virtual environment with access to system packages
mkdir -p ~/sage-edge-demo
cd ~/sage-edge-demo
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

# 3. Install remaining lightweight packages
pip install pandas psutil streamlit
```

Save the 5 files above into `~/sage-edge-demo/`, then run in order:

```bash
# Step A: Run standalone FP32 / FP16 / INT8 precision operations lab (terminal output)
python precision_ops_lab.py

# Step B: Train compact & full MLPs, export FP32/FP16/INT8 artifacts, benchmark & create manifest
python train_and_quantize.py

# Step C: Verify unattended automatic controller switching & baseline comparisons
python runtime_controller.py

# Step D: Launch the live dashboard on Raspberry Pi Desktop
streamlit run dashboard_app.py
```

If accessing the dashboard from your Windows laptop over the same Wi-Fi/Ethernet instead of the Pi monitor, run:
```bash
streamlit run dashboard_app.py --server.address 0.0.0.0 --server.port 8501
```
and open `http://<PI_IP_ADDRESS>:8501` in your browser.

---

## You

just give me an pytjhon file to run 
with dahboard

---

## AI Studio

Save this as **`sage_edge_single.py`** and run it on your Raspberry Pi Desktop with:

```bash
python3 sage_edge_single.py
```

*(It opens a live desktop dashboard window automatically using built-in Tkinter — no Streamlit needed. For terminal-only output over SSH, run `python3 sage_edge_single.py --cli`. It uses `sklearn`'s real digits dataset if installed, or clearly labels a pure-NumPy fallback if not.)*

```python
#!/usr/bin/env python3
"""
sage_edge_single.py
Single-file Self-Adaptive, Energy-Aware Edge AI Runtime & Precision Lab (FP32 / FP16 / INT8)
for Raspberry Pi 4 OS Desktop.

Usage:
    python3 sage_edge_single.py        # Opens live Tkinter desktop dashboard (or CLI if no display)
    python3 sage_edge_single.py --cli  # Runs full benchmark + adaptive test in terminal
"""

import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone

import numpy as np

# Optional dependencies with safe fallbacks
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

EVENTS_LOG = "sage_edge_events.jsonl"
BATCH_SIZE = 32
ESTIMATED_ACTIVE_CPU_WATTS = 2.5  # Transparent Pi 4 active CPU increment estimate (NOT metered)


# ---------------------------------------------------------------------------
# System Monitoring (measured via psutil or Linux /proc fallback)
# ---------------------------------------------------------------------------
_prev_cpu_sample = None


def get_system_stats() -> dict:
    """Returns measured CPU%, used RAM MB, and total RAM MB."""
    if HAS_PSUTIL:
        vm = psutil.virtual_memory()
        return {
            "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
            "ram_used_mb": round(vm.used / (1024 ** 2), 1),
            "ram_total_mb": round(vm.total / (1024 ** 2), 1),
            "ram_pct": round(vm.percent, 1),
            "source": "measured (psutil)",
        }

    # Linux /proc fallback
    ram_total_mb, ram_used_mb, ram_pct = 0.0, 0.0, 0.0
    if os.path.exists("/proc/meminfo"):
        mem = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = float(parts[1])  # kB
        total_kb = mem.get("MemTotal", 1.0)
        avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0.0))
        used_kb = max(0.0, total_kb - avail_kb)
        ram_total_mb = round(total_kb / 1024.0, 1)
        ram_used_mb = round(used_kb / 1024.0, 1)
        ram_pct = round((used_kb / total_kb) * 100.0, 1)

    global _prev_cpu_sample
    cpu_pct = 0.0
    if os.path.exists("/proc/stat"):
        with open("/proc/stat", "r", encoding="utf-8") as f:
            vals = [float(x) for x in f.readline().split()[1:8]]
        idle = vals[3] + vals[4]
        total = sum(vals)
        if _prev_cpu_sample is not None:
            d_total = max(1.0, total - _prev_cpu_sample[0])
            d_idle = idle - _prev_cpu_sample[1]
            cpu_pct = round(100.0 * (1.0 - d_idle / d_total), 1)
        _prev_cpu_sample = (total, idle)

    return {
        "cpu_pct": cpu_pct,
        "ram_used_mb": ram_used_mb,
        "ram_total_mb": ram_total_mb,
        "ram_pct": ram_pct,
        "source": "measured (/proc)" if os.path.exists("/proc/meminfo") else "unavailable",
    }


# ---------------------------------------------------------------------------
# Quantization & Precision Ops Lab (FP32 / FP16 / INT8)
# ---------------------------------------------------------------------------
def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor quantization into signed INT8 [-127, 127]."""
    max_abs = float(np.max(np.abs(x)))
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def _measure_op(fn, repeats: int = 5):
    _ = fn()  # Warmup
    times = []
    tracemalloc.start()
    try:
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, float(np.median(times)), float(np.percentile(times, 95)), peak_bytes / 1024.0


def run_precision_ops_lab(matrix_size: int = 256, repeats: int = 5) -> list[dict]:
    """Benchmarks array allocation, type casting, and matrix multiplication."""
    rng = np.random.default_rng(42)
    a32 = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
    b32 = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
    ref_c = a32 @ b32
    ref_bytes = a32.nbytes + b32.nbytes

    rows = []

    def add(op, prec, nbytes, med, p95, pkb, mae, max_err, note):
        rows.append({
            "operation": op,
            "precision": prec,
            "mem_kb": round(nbytes / 1024.0, 2),
            "ratio_vs_fp32": round(ref_bytes / max(nbytes, 1), 2),
            "median_ms": round(med, 3),
            "p95_ms": round(p95, 3),
            "peak_alloc_kb": round(pkb, 1),
            "mae": None if mae is None else round(mae, 5),
            "max_err": None if max_err is None else round(max_err, 5),
            "note": note,
        })

    # 1) Array Allocation
    for label, dt in [("FP32", np.float32), ("FP16", np.float16), ("INT8", np.int8)]:
        (x1, x2), med, p95, pkb = _measure_op(
            lambda d=dt: (np.ones((matrix_size, matrix_size), dtype=d), np.ones((matrix_size, matrix_size), dtype=d)),
            repeats,
        )
        add("Array Allocation", label, x1.nbytes + x2.nbytes, med, p95, pkb, None, None, f"2x {matrix_size}x{matrix_size}")

    # 2) Type Casting / Quantization
    _, med, p95, pkb = _measure_op(lambda: (a32.copy(), b32.copy()), repeats)
    add("Type Casting", "FP32", a32.nbytes + b32.nbytes, med, p95, pkb, 0.0, 0.0, "Identity copy")

    (a16, b16), med, p95, pkb = _measure_op(lambda: (a32.astype(np.float16), b32.astype(np.float16)), repeats)
    e16 = np.abs(a16.astype(np.float32) - a32)
    add("Type Casting", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, float(e16.mean()), float(e16.max()), "50% smaller tensor")

    ((a8, sa), (b8, sb)), med, p95, pkb = _measure_op(lambda: (quantize_int8(a32), quantize_int8(b32)), repeats)
    e8 = np.abs(a8.astype(np.float32) * sa - a32)
    add("Type Casting", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, float(e8.mean()), float(e8.max()), "75% smaller tensor")

    # 3) Matrix Multiplication
    _, med, p95, pkb = _measure_op(lambda: a32 @ b32, repeats)
    add("Matrix Multiply", "FP32", a32.nbytes + b32.nbytes, med, p95, pkb, 0.0, 0.0, "Native NEON SIMD")

    c16, med, p95, pkb = _measure_op(lambda: a16 @ b16, repeats)
    me16 = np.abs(c16.astype(np.float32) - ref_c)
    add("Matrix Multiply", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, float(me16.mean()), float(me16.max()), "Pi 4 lacks FP16 ALU")

    def int8_gemm():
        return (a8.astype(np.int32) @ b8.astype(np.int32)).astype(np.float32) * (sa * sb)

    c8, med, p95, pkb = _measure_op(int8_gemm, repeats)
    me8 = np.abs(c8 - ref_c)
    add("Matrix Multiply", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, float(me8.mean()), float(me8.max()), "INT32 accumulator")

    return rows


# ---------------------------------------------------------------------------
# Compact Neural Network (Pure NumPy MLP + FP32/FP16/INT8 Variants)
# ---------------------------------------------------------------------------
def load_dataset(seed: int = 42):
    if HAS_SKLEARN:
        digits = load_digits()
        X = (digits.data / 16.0).astype(np.float32)
        y = digits.target.astype(np.int32)
        X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.25, random_state=seed, stratify=y_rem)
        return X_train, X_val, X_test, y_train, y_val, y_test, "sklearn load_digits (real public dataset)"

    # Explicit synthetic fallback when sklearn is not installed
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((10, 64)).astype(np.float32) * 1.4
    n_per_class = 60
    Xs, ys = [], []
    for cls in range(10):
        Xs.append(centers[cls] + rng.standard_normal((n_per_class, 64)).astype(np.float32) * 0.7)
        ys.append(np.full(n_per_class, cls, dtype=np.int32))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    n1, n2 = int(0.6 * len(y)), int(0.8 * len(y))
    return X[:n1], X[n1:n2], X[n2:], y[:n1], y[n1:n2], y[n2:], "synthetic_fallback (install python3-sklearn for digits)"


def train_numpy_mlp(X: np.ndarray, y: np.ndarray, hidden_sizes: tuple[int, ...], epochs: int = 120, lr: float = 0.25):
    rng = np.random.default_rng(42)
    dims = [X.shape[1], *hidden_sizes, 10]
    W = [rng.standard_normal((dims[i], dims[i + 1])).astype(np.float32) * np.sqrt(2.0 / dims[i]) for i in range(len(dims) - 1)]
    b = [np.zeros(dims[i + 1], dtype=np.float32) for i in range(len(dims) - 1)]

    n = len(y)
    y_oh = np.zeros((n, 10), dtype=np.float32)
    y_oh[np.arange(n), y] = 1.0

    for _ in range(epochs):
        acts = [X]
        zs = []
        a = X
        for i in range(len(W)):
            z = a @ W[i] + b[i]
            zs.append(z)
            a = np.maximum(0.0, z) if i < len(W) - 1 else z
            acts.append(a)

        logits = zs[-1] - np.max(zs[-1], axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        dz = (probs - y_oh) / n

        for i in reversed(range(len(W))):
            dw = acts[i].T @ dz
            db = np.sum(dz, axis=0)
            if i > 0:
                dz = (dz @ W[i].T) * (zs[i - 1] > 0.0)
            W[i] -= lr * dw
            b[i] -= lr * db

    return W, b


def build_variant(weights: list[np.ndarray], biases: list[np.ndarray], precision: str) -> dict:
    layers = []
    tensor_bytes = 0
    for w, b in zip(weights, biases):
        if precision == "fp32":
            w32, b32 = w.astype(np.float32), b.astype(np.float32)
            layers.append({"W": w32, "b": b32})
            tensor_bytes += w32.nbytes + b32.nbytes
        elif precision == "fp16":
            w16, b16 = w.astype(np.float16), b.astype(np.float16)
            layers.append({"W": w16, "b": b16})
            tensor_bytes += w16.nbytes + b16.nbytes
        elif precision == "int8":
            wq, sw = quantize_int8(w)
            b32 = b.astype(np.float32)
            layers.append({"W": wq, "sw": sw, "b": b32})
            tensor_bytes += wq.nbytes + b32.nbytes + 4
        else:
            raise ValueError(precision)
    return {"precision": precision, "layers": layers, "tensor_bytes": tensor_bytes}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    prec = model["precision"]
    layers = model["layers"]
    last = len(layers) - 1

    if prec == "fp32":
        a = x.astype(np.float32, copy=False)
        for i, lyr in enumerate(layers):
            z = a @ lyr["W"] + lyr["b"]
            a = np.maximum(0.0, z) if i < last else z
        return np.argmax(a, axis=1)

    if prec == "fp16":
        a = x.astype(np.float16)
        for i, lyr in enumerate(layers):
            z = np.clip(a @ lyr["W"] + lyr["b"], -65000.0, 65000.0)
            a = np.maximum(np.float16(0.0), z) if i < last else z
        return np.argmax(a, axis=1)

    a = x.astype(np.float32, copy=False)
    for i, lyr in enumerate(layers):
        aq, sa = quantize_int8(a)
        acc = aq.astype(np.int32) @ lyr["W"].astype(np.int32)
        z = acc.astype(np.float32) * (sa * lyr["sw"]) + lyr["b"]
        a = np.maximum(0.0, z) if i < last else z
    return np.argmax(a, axis=1)


# ---------------------------------------------------------------------------
# Self-Adaptive Edge AI Runtime Controller
# ---------------------------------------------------------------------------
class SageEdgeRuntime:
    def __init__(self, cooldown_s: float = 2.0):
        self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test, self.dataset_name = load_dataset()
        self.cooldown_s = cooldown_s
        self.active_id: str | None = None
        self.last_switch_ts = 0.0
        self.events: list[dict] = []
        self.models: dict[str, dict] = {}
        self.candidates: list[dict] = []
        self._build_and_benchmark()
        self.profiles = self._derive_profiles()

    def _build_and_benchmark(self):
        arch_specs = [
            ("mlp_full_128_64", "none", (128, 64)),
            ("mlp_compact_32", "width_pruned", (32,)),
        ]
        batch = self.X_val[:BATCH_SIZE]

        for arch_id, comp, hidden in arch_specs:
            W, b = train_numpy_mlp(self.X_train, self.y_train, hidden)
            for prec in ("fp32", "fp16", "int8"):
                cid = f"{arch_id}_{prec}"
                model = build_variant(W, b, prec)
                self.models[cid] = model

                val_acc = float(np.mean(predict(model, self.X_val) == self.y_val) * 100.0)
                test_acc = float(np.mean(predict(model, self.X_test) == self.y_test) * 100.0)

                _, med_ms, p95_ms, peak_kb = _measure_op(lambda m=model: predict(m, batch), repeats=30)
                est_energy_mj = ESTIMATED_ACTIVE_CPU_WATTS * med_ms

                self.candidates.append({
                    "candidate_id": cid,
                    "architecture_id": arch_id,
                    "compression_level": comp,
                    "precision": prec,
                    "tensor_memory_kb": round(model["tensor_bytes"] / 1024.0, 2),
                    "validation_accuracy_pct": round(val_acc, 2),
                    "test_accuracy_pct": round(test_acc, 2),
                    "median_latency_ms": round(med_ms, 4),
                    "p95_latency_ms": round(p95_ms, 4),
                    "peak_memory_kb": round(peak_kb, 2),
                    "energy_per_inference_mj": round(est_energy_mj, 4),
                    "energy_source": "estimated",
                })

    def _derive_profiles(self) -> dict[str, dict]:
        p95s = sorted(c["p95_latency_ms"] for c in self.candidates)
        mems = sorted(c["tensor_memory_kb"] for c in self.candidates)
        ens = sorted(c["energy_per_inference_mj"] for c in self.candidates)
        return {
            "normal": {"desc": "High headroom; maximize accuracy", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "memory_constrained": {"desc": "Tight RAM cap; forces quantization/compression", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(mems[2], 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "strict_deadline": {"desc": "Strict real-time latency budget", "deadline_ms": round(p95s[1], 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "low_energy": {"desc": "Low estimated energy cap", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(ens[1], 4)},
            "extreme_infeasible": {"desc": "Impossible budget -> fallback + error", "deadline_ms": 0.001, "mem_kb": 0.5, "energy_mj": 0.001},
            "recovery_normal": {"desc": "Headroom restored; recover accuracy", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
        }

    def _feasible(self, c: dict, p: dict) -> bool:
        return c["p95_latency_ms"] <= p["deadline_ms"] and c["tensor_memory_kb"] <= p["mem_kb"] and c["energy_per_inference_mj"] <= p["energy_mj"]

    def apply_profile(self, profile_id: str, ignore_cooldown: bool = False) -> dict:
        p = self.profiles[profile_id]
        stats = get_system_stats()
        now = time.time()

        feasible = [c for c in self.candidates if self._feasible(c, p)]
        feasible.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"], c["energy_per_inference_mj"]))

        prev = self.active_id
        ok = True
        err = ""

        if not feasible:
            sel = min(self.candidates, key=lambda c: (c["p95_latency_ms"], c["tensor_memory_kb"]))
            ok = False
            err = "No candidate satisfies all constraints."
            reason = f"INFEASIBLE '{profile_id}' -> fallback '{sel['candidate_id']}'"
            self.active_id = sel["candidate_id"]
            self.last_switch_ts = now
        else:
            best = feasible[0]
            curr = next((c for c in self.candidates if c["candidate_id"] == prev), None)
            if curr and self._feasible(curr, p) and (now - self.last_switch_ts) < self.cooldown_s and not ignore_cooldown and best["candidate_id"] != prev:
                sel = curr
                reason = f"COOLDOWN_HOLD '{sel['candidate_id']}' ({self.cooldown_s}s)"
            else:
                sel = best
                if prev != sel["candidate_id"]:
                    self.active_id = sel["candidate_id"]
                    self.last_switch_ts = now
                    reason = f"AUTO_SWITCH {prev or 'INIT'} -> {sel['candidate_id']} ({len(feasible)}/{len(self.candidates)} feasible)"
                else:
                    reason = f"STAY '{sel['candidate_id']}' (optimal feasible)"

        # Live inference using selected candidate
        bx, by = self.X_test[:BATCH_SIZE], self.y_test[:BATCH_SIZE]
        t0 = time.perf_counter()
        preds = predict(self.models[sel["candidate_id"]], bx)
        live_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        live_acc = round(float(np.mean(preds == by) * 100.0), 2)

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "profile_id": profile_id,
            "cpu_percent": stats["cpu_pct"],
            "memory_used_mb": stats["ram_used_mb"],
            "deadline_ms": p["deadline_ms"],
            "energy_budget_mj": p["energy_mj"],
            "selected_candidate_id": sel["candidate_id"],
            "precision": sel["precision"].upper(),
            "switch_reason": reason,
            "switch_success": ok,
            "error_message": err,
            "live_ms": live_ms,
            "live_batch_acc": live_acc,
            "est_energy_mj": sel["energy_per_inference_mj"],
            "energy_source": "estimated",
        }
        self.events.append(event)
        with open(EVENTS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event

    def run_scripted_test(self) -> list[dict]:
        seq = ["normal", "memory_constrained", "strict_deadline", "low_energy", "extreme_infeasible", "recovery_normal"]
        return [self.apply_profile(pid, ignore_cooldown=True) for pid in seq]

    def compare_baselines(self) -> list[dict]:
        seq = ["normal", "memory_constrained", "strict_deadline", "low_energy", "recovery_normal"]
        strats = {
            "Static (full FP32)": "mlp_full_128_64_fp32",
            "Fixed Comp (compact FP32)": "mlp_compact_32_fp32",
            "Fixed Prec (full INT8)": "mlp_full_128_64_int8",
            "SAGE-EDGE Adaptive": "ADAPTIVE",
        }
        out = []
        for name, target in strats.items():
            misses, tot_lat, tot_e, accs = 0, 0.0, 0.0, []
            for pid in seq:
                p = self.profiles[pid]
                if target == "ADAPTIVE":
                    feas = [c for c in self.candidates if self._feasible(c, p)]
                    feas.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"]))
                    c = feas[0] if feas else min(self.candidates, key=lambda x: x["p95_latency_ms"])
                else:
                    c = next(x for x in self.candidates if x["candidate_id"] == target)
                if not self._feasible(c, p):
                    misses += 1
                tot_lat += c["median_latency_ms"]
                tot_e += c["energy_per_inference_mj"]
                accs.append(c["test_accuracy_pct"])
            out.append({
                "strategy": name,
                "avg_acc_pct": round(float(np.mean(accs)), 2),
                "total_lat_ms": round(tot_lat, 3),
                "total_est_mj": round(tot_e, 3),
                "violations": misses,
            })
        return out


# ---------------------------------------------------------------------------
# Terminal Mode (--cli or headless SSH)
# ---------------------------------------------------------------------------
def run_cli():
    print(f"=== SAGE-EDGE Single-File Runtime ({platform.system()} {platform.machine()}) ===")
    st = get_system_stats()
    print(f"RAM: {st['ram_used_mb']} / {st['ram_total_mb']} MB ({st['ram_pct']}%) | CPU: {st['cpu_pct']}% [{st['source']}]")

    print("\n--- 1. FP32 / FP16 / INT8 Precision Operations Lab (256x256) ---")
    for r in run_precision_ops_lab(256, 5):
        print(
            f"{r['operation']:16s} | {r['precision']:4s} | mem={r['mem_kb']:6.1f}KB ({r['ratio_vs_fp32']:.1f}x) | "
            f"med={r['median_ms']:7.3f}ms | peak={r['peak_alloc_kb']:7.1f}KB | mae={r['mae']} | {r['note']}"
        )

    print("\n--- 2. Neural Model Candidates (Energy source: ESTIMATED) ---")
    rt = SageEdgeRuntime()
    print(f"Dataset: {rt.dataset_name}")
    for c in rt.candidates:
        print(
            f"{c['candidate_id']:22s} | val={c['validation_accuracy_pct']:5.2f}% | test={c['test_accuracy_pct']:5.2f}% | "
            f"med={c['median_latency_ms']:.3f}ms | p95={c['p95_latency_ms']:.3f}ms | mem={c['tensor_memory_kb']:5.1f}KB | "
            f"estE={c['energy_per_inference_mj']:.3f}mJ"
        )

    print("\n--- 3. Unattended Automatic Adaptation Test ---")
    for ev in rt.run_scripted_test():
        print(f"[{ev['profile_id']:18s}] -> {ev['selected_candidate_id']:22s} | ok={str(ev['switch_success']):5s} | {ev['switch_reason']}")

    print("\n--- 4. Baseline vs Adaptive Comparison ---")
    for b in rt.compare_baselines():
        print(f"{b['strategy']:26s} | acc={b['avg_acc_pct']:5.2f}% | lat={b['total_lat_ms']:6.3f}ms | estE={b['total_est_mj']:6.3f}mJ | violations={b['violations']}")
    print(f"\nEvents saved to: {EVENTS_LOG}")


# ---------------------------------------------------------------------------
# Desktop Dashboard GUI (Built-in Tkinter — works natively on Pi Desktop!)
# ---------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import ttk

    rt = SageEdgeRuntime()
    root = tk.Tk()
    root.title("SAGE-EDGE — Self-Adaptive Edge AI Runtime (Raspberry Pi Desktop)")
    root.geometry("1120x690")

    # Top Header + Live CPU/RAM monitor
    hdr = ttk.Frame(root, padding=8)
    hdr.pack(fill="x")
    ttk.Label(hdr, text="SAGE-EDGE Live Edge AI Dashboard", font=("Helvetica", 15, "bold")).pack(side="left")
    sys_lbl = ttk.Label(hdr, text="", font=("Helvetica", 10))
    sys_lbl.pack(side="right")

    bar_frame = ttk.Frame(root, padding=(8, 0, 8, 6))
    bar_frame.pack(fill="x")
    ttk.Label(bar_frame, text="CPU %:").pack(side="left")
    cpu_bar = ttk.Progressbar(bar_frame, length=180, maximum=100)
    cpu_bar.pack(side="left", padx=(4, 16))
    ttk.Label(bar_frame, text="RAM %:").pack(side="left")
    ram_bar = ttk.Progressbar(bar_frame, length=180, maximum=100)
    ram_bar.pack(side="left", padx=(4, 16))
    ttk.Label(bar_frame, text=f"Dataset: {rt.dataset_name} | Energy: estimated (2.5W * latency)", foreground="#555").pack(side="left")

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=6)

    # TAB 1: Live Runtime & Adaptation
    tab1 = ttk.Frame(nb, padding=8)
    nb.add(tab1, text="1. Live Adaptive Runtime")

    ctrl_f = ttk.LabelFrame(tab1, text="Trigger Resource Profile (controller chooses model automatically)", padding=8)
    ctrl_f.pack(fill="x")
    prof_var = tk.StringVar(value="normal")
    prof_cb = ttk.Combobox(ctrl_f, textvariable=prof_var, values=list(rt.profiles.keys()), state="readonly", width=24)
    prof_cb.pack(side="left", padx=4)

    status_var = tk.StringVar(value="Ready — click a button to run automatic adaptation.")
    ttk.Label(tab1, textvariable=status_var, font=("Helvetica", 10, "bold"), padding=(0, 8)).pack(anchor="w")

    ev_cols = ("time", "profile", "selected", "prec", "live_ms", "est_mj", "ok", "reason")
    ev_tree = ttk.Treeview(tab1, columns=ev_cols, show="headings", height=11)
    for col, w in zip(ev_cols, (130, 130, 165, 55, 70, 70, 50, 390)):
        ev_tree.heading(col, text=col.upper())
        ev_tree.column(col, width=w, anchor="w")
    ev_tree.pack(fill="both", expand=True, pady=4)

    def push_event(ev: dict):
        status_var.set(
            f"Active: {ev['selected_candidate_id']} ({ev['precision']}) | Live: {ev['live_ms']} ms | "
            f"Est. Energy: {ev['est_energy_mj']} mJ [estimated] | {ev['switch_reason']}"
        )
        ev_tree.insert("", 0, values=(
            ev["timestamp"][11:19], ev["profile_id"], ev["selected_candidate_id"], ev["precision"],
            ev["live_ms"], ev["est_energy_mj"], "OK" if ev["switch_success"] else "FALLBACK", ev["switch_reason"],
        ))

    ttk.Button(ctrl_f, text="Apply Profile", command=lambda: push_event(rt.apply_profile(prof_var.get()))).pack(side="left", padx=6)

    def run_all_profiles():
        for ev in rt.run_scripted_test():
            push_event(ev)

    ttk.Button(ctrl_f, text="Run Unattended 6-Step Test", command=run_all_profiles).pack(side="left", padx=6)

    # TAB 2: Precision Operations Lab
    tab2 = ttk.Frame(nb, padding=8)
    nb.add(tab2, text="2. FP32 / FP16 / INT8 Ops Lab")

    ops_top = ttk.Frame(tab2)
    ops_top.pack(fill="x", pady=(0, 6))
    ttk.Label(ops_top, text="Matrix Size:").pack(side="left")
    size_var = tk.IntVar(value=256)
    ttk.Combobox(ops_top, textvariable=size_var, values=[128, 256, 384, 512], state="readonly", width=8).pack(side="left", padx=6)

    op_cols = ("operation", "precision", "mem_kb", "ratio", "med_ms", "peak_kb", "mae", "note")
    op_tree = ttk.Treeview(tab2, columns=op_cols, show="headings", height=10)
    for col, w in zip(op_cols, (130, 75, 85, 70, 85, 85, 85, 290)):
        op_tree.heading(col, text=col.upper())
        op_tree.column(col, width=w, anchor="w")
    op_tree.pack(fill="x")

    chart_cv = tk.Canvas(tab2, height=190, bg="white", highlightthickness=1, highlightbackground="#ccc")
    chart_cv.pack(fill="both", expand=True, pady=(8, 0))

    def draw_bars(canvas, items, title, unit):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 800)
        canvas.create_text(14, 16, anchor="w", text=title, font=("Helvetica", 10, "bold"), fill="#222")
        max_v = max((v for _, v, _ in items), default=1.0) or 1.0
        y = 36
        bar_h = 20
        for lbl, val, color in items:
            canvas.create_text(14, y + bar_h // 2, anchor="w", text=lbl, font=("Helvetica", 9), fill="#333")
            bw = int((val / max_v) * (w - 300))
            canvas.create_rectangle(210, y, 210 + max(bw, 2), y + bar_h - 3, fill=color, outline="")
            canvas.create_text(218 + max(bw, 2), y + bar_h // 2, anchor="w", text=f"{val:.2f} {unit}", font=("Helvetica", 9), fill="#111")
            y += bar_h + 4

    def refresh_ops():
        for i in op_tree.get_children():
            op_tree.delete(i)
        rows = run_precision_ops_lab(int(size_var.get()), repeats=5)
        for r in rows:
            op_tree.insert("", "end", values=(
                r["operation"], r["precision"], r["mem_kb"], f"{r['ratio_vs_fp32']}x",
                r["median_ms"], r["peak_alloc_kb"], "-" if r["mae"] is None else r["mae"], r["note"],
            ))
        mm_rows = [r for r in rows if r["operation"] == "Matrix Multiply"]
        colors = {"FP32": "#1d6fa5", "FP16": "#e07a5f", "INT8": "#2a9d8f"}
        items = []
        for r in mm_rows:
            items.append((f"GEMM {r['precision']} (RAM)", r["mem_kb"], colors[r["precision"]]))
            items.append((f"GEMM {r['precision']} (ms)", r["median_ms"], colors[r["precision"]]))
        root.after(50, lambda: draw_bars(chart_cv, items, f"Matrix Multiply ({size_var.get()}x{size_var.get()}) — Memory (KB) & Latency (ms)", ""))

    ttk.Button(ops_top, text="Run Precision Benchmark", command=refresh_ops).pack(side="left", padx=8)

    # TAB 3: Model Manifest & Baseline Comparison
    tab3 = ttk.Frame(nb, padding=8)
    nb.add(tab3, text="3. Candidates & Baselines")

    ttk.Label(tab3, text="Measured Neural Model Candidates (FP32 / FP16 / INT8 x Full / Compact)", font=("Helvetica", 10, "bold")).pack(anchor="w")
    c_cols = ("id", "comp", "prec", "val_acc", "test_acc", "med_ms", "p95_ms", "mem_kb", "est_mj")
    c_tree = ttk.Treeview(tab3, columns=c_cols, show="headings", height=7)
    for col, w in zip(c_cols, (180, 105, 55, 75, 75, 80, 80, 85, 80)):
        c_tree.heading(col, text=col.upper())
        c_tree.column(col, width=w, anchor="w")
    c_tree.pack(fill="x", pady=(4, 12))
    for c in rt.candidates:
        c_tree.insert("", "end", values=(
            c["candidate_id"], c["compression_level"], c["precision"].upper(),
            f"{c['validation_accuracy_pct']}%", f"{c['test_accuracy_pct']}%",
            c["median_latency_ms"], c["p95_latency_ms"], c["tensor_memory_kb"], c["energy_per_inference_mj"],
        ))

    ttk.Label(tab3, text="Strategy Comparison (Identical 5-Step Profile Sequence | Energy: estimated)", font=("Helvetica", 10, "bold")).pack(anchor="w")
    b_cols = ("strategy", "avg_acc", "tot_lat_ms", "tot_est_mj", "violations")
    b_tree = ttk.Treeview(tab3, columns=b_cols, show="headings", height=5)
    for col, w in zip(b_cols, (250, 110, 130, 130, 110)):
        b_tree.heading(col, text=col.upper())
        b_tree.column(col, width=w, anchor="w")
    b_tree.pack(fill="x", pady=4)
    for b in rt.compare_baselines():
        b_tree.insert("", "end", values=(b["strategy"], f"{b['avg_acc_pct']}%", b["total_lat_ms"], b["total_est_mj"], b["violations"]))

    # Live background CPU/RAM update every 1 second
    def tick():
        st = get_system_stats()
        cpu_bar["value"] = st["cpu_pct"]
        ram_bar["value"] = st["ram_pct"]
        sys_lbl.config(text=f"CPU: {st['cpu_pct']:4.1f}% | RAM: {st['ram_used_mb']:.0f}/{st['ram_total_mb']:.0f} MB [{st['source']}]")
        root.after(1000, tick)

    # Auto-populate initial views
    run_all_profiles()
    refresh_ops()
    tick()
    root.mainloop()


if __name__ == "__main__":
    force_cli = "--cli" in sys.argv
    has_display = bool(os.environ.get("DISPLAY")) or platform.system() in ("Windows", "Darwin")
    if force_cli or not has_display:
        run_cli()
    else:
        try:
            run_gui()
        except Exception as exc:
            print(f"[GUI unavailable: {exc}] Falling back to CLI mode...\n")
            run_cli()
```
