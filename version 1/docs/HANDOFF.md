# SAGE-EDGE — AICUXORA 2027 Defense PS-01 Verified Handoff

**Problem Statement:** PS-01 — Self-Adaptive, Energy-Aware Edge AI Framework  
**Category:** Defense (Resource-Constrained Sensing & Monitoring Nodes)  
**Target Hardware:** Dual-Target PC Runtime + Raspberry Pi 4 Model B (4 GB ARM64)

## 1. Verified Host Environment
- **Target Host:** Windows 11 (AMD64), 16 logical / 12 physical cores (`Intel64 Family 6 Model 154 Stepping 3`)
- **Total RAM:** 16,074.85 MB | **Python:** 3.12.10 (`.venv`)

## 2. Verified 10-Candidate Matrix (`run_id=20261222T022439Z`)

| Candidate ID | Method | Format (`quant_granularity`) | Val Acc | Test Acc | Median (ms) | Tensor KB | `energy_source` |
|---|---|---|---|---|---|---|---|
| `mlp_full_fp32` | `none` | `fp32` (`none`) | 96.82% | 98.10% | 0.3788 | 67.29 | `estimated` |
| `mlp_full_fp16` | `none` | `fp16` (`none`) | 96.82% | 98.10% | 0.4174 | 33.65 | `estimated` |
| `mlp_full_int8_tensor` | `none` | `int8` (`per_tensor`) | 97.13% | 98.10% | 0.4019 | 17.43 | `estimated` |
| `mlp_full_int8_channel` | `none` | `int8` (`per_channel`) | 96.82% | 98.10% | 0.4749 | 18.20 | `estimated` |
| `mlp_prune35_fp32` | `structured_l1_prune_35` | `fp32` (`none`) | 97.45% | 96.83% | 0.4918 | 36.53 | `estimated` |
| `mlp_prune35_int8_channel` | `structured_l1_prune_35` | `int8` (`per_channel`) | 97.45% | 96.83% | 0.3340 | 10.06 | `estimated` |
| `mlp_svd_fp32` | `low_rank_svd_k24` | `fp32` (`none`) | 96.82% | 98.41% | 0.3471 | 53.29 | `estimated` |
| `mlp_compact_int8_tensor` | `none` | `int8` (`per_tensor`) | 97.13% | 96.19% | 0.1304 | 2.48 | `estimated` |
| `mlp_mixed_l0fp16_l1i8_l2fp32` | `per_layer_adaptive_quant` | `mixed` (`per_layer_mixed`) | 96.82% | 98.10% | 0.4048 | 27.29 | `estimated` |
| `mlp_prune30_mixed_i8_f32` | `structured_l1_prune_30+mixed_quant` | `mixed` (`per_layer_mixed`) | 97.45% | 97.78% | 0.3814 | 12.43 | `estimated` |

## 3. Baseline vs Adaptive Comparison (6-Step Defense Node Sequence)

| Strategy | Avg Test Acc | Total Median Lat | Total Est. Energy | Deadline Misses | Memory Violations | Auto Switches |
|---|---|---|---|---|---|---|
| Static (Full FP32) | 98.10% | 2.2728 ms | 34.092 mJ | 2 | 4 | 0 |
| Fixed Compression (Pruned FP32) | 96.83% | 2.9508 ms | 44.262 mJ | 2 | 2 | 0 |
| Fixed Precision (Full INT8) | 98.10% | 2.8494 ms | 42.741 mJ | 2 | 1 | 0 |
| **SAGE-EDGE Adaptive (`balanced`)** | **96.40%** | **1.1896 ms** | **17.844 mJ** | **1** | **1** | **1** |

*(The single miss/violation in the adaptive row is from `extreme_infeasible`, which intentionally tests honest infeasible detection & safe fallback.)*

## 4. PS-01 Core Technical Challenge Mapping
1. **Dynamic model compression:** Live switching across dense, structured L1 pruned, SVD-factorized, and compact architectures.
2. **Hardware-aware NAS:** `core/arch_search.py` evaluates 6 compact architectures against latency/memory/accuracy constraints.
3. **Adaptive per-layer & per-condition quantization:** Genuine FP32, FP16, INT8 (`per_tensor`/`per_channel`), and `mixed` (`L0:FP16 · L1:INT8 · L2:FP32` and `L0:INT8 · L1:INT8 · L2:FP32`) artifacts.
4. **Real-time inference under varying workloads & deadlines:** `core/scheduler.py` Priority + EDF queue with starvation aging.
5. **Energy-aware computation & dynamic resource allocation:** Hard budget enforcement, normalized objective ranking, cooldown/hysteresis, and live `estimated` energy tracking.
6. **Automatic adaptation without manual retuning:** Verified via `scripts/run_adaptation_test.py` and 13/13 passing `pytest tests/` checks.

## 5. Launch Commands
- **PC (Local):** `.\.venv\Scripts\python.exe dashboard/server.py --host 127.0.0.1 --port 8080`
- **Raspberry Pi 4 / LAN:** `.venv/bin/python dashboard/server.py --host 0.0.0.0 --port 8080`
