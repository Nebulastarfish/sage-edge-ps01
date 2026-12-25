# Model One — Methodology

- **Dataset:** `scikit-learn` `load_digits` (1,797 samples, 64 features, 10 classes) with frozen train/val/test split (`artifacts/digits_eval_split.npz`, seed `42`).
- **Validation vs Test Separation:** Controller ranks candidates strictly on `validation_accuracy_pct`; `test_accuracy_pct` is held out for reporting.
- **Compression Axes:** Structural (`structured_l1_prune`, `low_rank_svd`), Numerical (`fp32`, `fp16`, `int8` per-tensor/per-channel, `mixed` per-layer), and Storage (deflate-compressed `.npz`).
- **Energy Model:** Analytical `energy_per_inference_mj = P_active_watts * median_latency_ms` (`estimated`), with optional physical CSV log ingestion via `scripts/ingest_power_log.py`.
