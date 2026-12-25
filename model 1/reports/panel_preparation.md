# Model One — Screening Panel Preparation

## 60-Second Introduction
**Model One** (built on SAGE-EDGE for AICUXORA 2027 Defense PS-01) is a self-adaptive, energy-aware Edge AI runtime. Instead of deploying one frozen model, it continuously monitors host resources, evaluates 11 verified compressed/quantized/mixed-precision models against live latency, memory, and energy budgets, and automatically switches configurations with cooldown protection, post-switch verification, and rollback.

## 3-Minute Technical Flow
1. **Mission Control:** Shows the active model, its per-layer precision map (`FP32` / `FP16` / `INT8` / `MIXED`), constraint headroom gauges, and live switch timeline.
2. **Automatic Adaptation:** Trigger `RAM Contention`, `Threat Burst`, or `Battery Reserve` — the controller filters infeasible candidates, ranks the rest, loads and verifies the winning `.npz`, and logs the decision reason.
3. **Interactive Benchmark Terminal:** Execute `status`, `models`, `lab 128`, `smoke`, `adapt`, `nas`, or `pytest` live inside the dashboard.
4. **Baselines & Audit:** Compare Static FP32 vs Fixed Compression vs Fixed Precision vs Adaptive with downloadable CSV/JSON evidence.

## Honest Answers to Likely Panel Questions
- **Is energy physically measured?** Currently `estimated` (`P_active * median_latency_ms`: `15.0 W` PC / `4.5 W` Pi 4). Real INA219/USB power-log ingestion is already implemented in `core/energy_evidence.py` and `scripts/ingest_power_log.py`.
- **Why not PyTorch/ONNX on every call?** NumPy `.npz` artifacts with `W8A32`/`W16A32` BLAS paths keep memory footprint minimal and run fast and offline on a 4 GB Raspberry Pi 4.
- **How do you prevent `int8` overflow?** Our `int8_linear_forward` strictly supports `int32` accumulation before dequantization, tested in `test_int8_int32_accumulation_overflow_safety`.
