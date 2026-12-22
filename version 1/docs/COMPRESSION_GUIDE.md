# SAGE-EDGE Compression Management & Continuation Guide

This guide explains how to manage, audit, extend, and debug compression experiments in SAGE-EDGE after the initial build.

---

## 1. Format & Compression Decision Matrix

SAGE-EDGE separates model optimization into three orthogonal axes:
1. **Structural Compression (`compression_method`)** — reduces parameter count and MACs.
2. **Numerical Precision (`precision` + `quant_granularity`)** — reduces bytes per parameter and arithmetic width.
3. **Storage Serialization (`artifact_size_kb` vs `tensor_memory_kb`)** — deflate-compressed `.npz` on disk vs uncompressed in-memory tensor footprint.

| Option | Precision / Method | Tensor RAM vs FP32 | Disk Size | Speed Behavior on PC (x86_64) | Speed & Hardware Caveat on Raspberry Pi 4 (ARM64 Cortex-A72) | Best Use Case |
|---|---|---|---|---|---|---|
| **FP32 Baseline** | `fp32` / `none` | `1.00x` | Largest | Fast native AVX2/FMA | Fast native NEON SIMD | Numerical ground truth & unconstrained accuracy |
| **FP16 Half-Float** | `fp16` / `none` | `0.50x` (2.0x smaller) | ~2x smaller | Similar or slightly slower if emulated | **NO native FP16 ALU on Cortex-A72**: saves 50% RAM, but compute can be slower than FP32 | Memory-constrained targets where FP32-like dynamic range is needed |
| **INT8 Per-Tensor** | `int8` / `per_tensor` | `0.25x` (4.0x smaller) | ~4x smaller | Fast `int32` matmul + minimal scale overhead | Smallest RAM & cache footprint; 1 scalar scale per matrix | Ultra-lean edge tiers, tight memory/energy budgets |
| **INT8 Per-Channel** | `int8` / `per_channel` | `0.25x` (+ tiny scale vector) | ~4x smaller | Near-FP32 accuracy even with outlier weights | Best accuracy-per-byte trade-off for quantized weights | Default quantized deployment tier |
| **Structured L1 Pruning** | `structured_l1_prune_XX` | Shrinks proportionally | Shrinks proportionally | **Genuine speedup** (physically slices neurons/rows) | **Genuine speedup** + fewer MACs; pair with fine-tuning | Reducing MACs & latency without quantization error |
| **Low-Rank SVD** | `low_rank_svd_kXX` | Shrinks when `k*(m+n) < m*n` | Shrinks | Fewer MACs for wide hidden layers | Fewer MACs when `k` is small (`k <= 0.35 * min(m,n)`) | Compressing large dense bottleneck layers |

---

## 2. Step-by-Step Recipe: Adding & Tracking a New Candidate

Use `scripts/register_experiment.py` (or the **Interactive Candidate Builder** in Mission Control Tab 3) to build, benchmark, and register a new candidate without touching `mlp_full_fp32`:

```powershell
# Example: 45% structured L1 pruning + 15 fine-tune epochs + per-channel INT8
.\.venv\Scripts\python.exe scripts/register_experiment.py `
  --candidate-id mlp_prune45_int8_ch `
  --arch mlp_full `
  --prune-ratio 0.45 `
  --fine-tune-epochs 15 `
  --precision int8 `
  --granularity per_channel `
  --notes "Testing 45% prune + fine-tune + INT8 per-channel"
```

What this automatically does:
1. Loads the frozen split `artifacts/digits_eval_split.npz` (identical train/val/test samples).
2. Applies physical neuron slicing (`structured_l1_prune_mlp`) and optional SGD recovery (`fine_tune_mlp_fp32`).
3. Quantizes/casts tensors (`convert_mlp_to_precision`) and saves `artifacts/models/<candidate_id>.npz` with SHA-256.
4. Reloads the `.npz` from disk, runs 5 warmup + 40 timed trials, computes `validation_accuracy_pct` and `test_accuracy_pct`, and logs raw trials to `results/raw/`.
5. Updates `artifacts/candidate_manifest.json`, `results/summary.csv`, and appends a delta row to `results/experiment_ledger.csv`.

---

## 3. Reading the Pareto Frontier

In **Tab 3 (Compression & INT8 Studio)**:
- **Top-left is optimal** (highest `validation_accuracy_pct`, lowest latency / tensor RAM / energy).
- Markers are color- and shape-coded:
  - **Blue Circle**: `FP32`
  - **Amber Triangle**: `FP16`
  - **Teal Diamond**: `INT8` (discrete integer quantized)
- Any candidate that is **dominated** (both lower accuracy AND higher cost than another candidate) will never be picked by the adaptive controller unless constraint boundaries force a tie-break.

---

## 4. Common Compression Traps & Debugging

1. **Silent `int8 @ int8` Overflow in NumPy:**
   - *Trap:* `a_int8 @ w_int8` accumulates into `int8` (`[-128, 127]`), silently wrapping modulo 256!
   - *SAGE-EDGE Fix:* `core/compression.py::int8_linear_forward` explicitly casts `a_q.astype(np.int32) @ w_q.astype(np.int32)` before dequantizing.
2. **Unstructured Zero-Masking Illusion:**
   - *Trap:* Setting weights to `0.0` in a dense matrix does NOT shrink `nbytes` or speed up dense BLAS matmul.
   - *SAGE-EDGE Fix:* `structured_l1_prune_mlp` physically slices `W_in[:, keep]`, `b_in[keep]`, and `W_out[keep, :]`.
3. **Pruning Collapse Without Fine-Tuning:**
   - *Trap:* Pruning >30% of neurons without recovery drops accuracy sharply.
   - *Fix:* Keep `--fine-tune-epochs 10` to `20` when `--prune-ratio >= 0.25`.
4. **FP16 Overflow & Raspberry Pi 4 Slowdown:**
   - *Trap:* Values outside `[-65504, 65504]` become `inf` in `float16`. On Raspberry Pi 4 (Cortex-A72), `float16` lacks native ALU support.
   - *Fix:* `fp16_cast_safe` clamps to `[-65000, 65000]`, and the UI surfaces the Pi 4 hardware caveat honestly.

---

## 5. Upgrading Beyond NumPy MLPs (ONNX / TFLite) & Real Energy Meters

- **Model Backend Upgrade:** Keep `artifacts/candidate_manifest.json` and `core/data_contract.py` unchanged. Add an `onnx` or `tflite` loader branch inside `core/models.py::load_artifact` and `forward_artifact`.
- **Real Power Measurement (`energy_source: "measured"`):**
  - Connect an INA219 I2C power sensor (on Raspberry Pi 4) or USB-C PD power meter.
  - Replace `estimate_active_power_watts()` in `core/benchmarks.py` with a live sensor read during the timed trial window and set `energy_source = "measured"` instead of `"estimated"`.

---

## 6. Pre-Demo Checklist

1. Run `.\.venv\Scripts\python.exe -m pytest tests/test_contract.py -v` (all tests green).
2. Verify `artifacts/candidate_manifest.json` has >= 8 candidates and `mlp_full_fp32` is intact.
3. Launch Mission Control: `.\.venv\Scripts\python.exe dashboard/server.py --host 0.0.0.0 --port 8080`.
4. Confirm `LIVE` green heartbeat dot in top strip and run **6-Step Adaptation Test** once before judges arrive.
