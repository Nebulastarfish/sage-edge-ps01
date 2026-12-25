# Model One — Testing Report

## Environment
- **OS / Host:** Windows 11 (AMD64), 16 logical / 12 physical cores, 16,074.85 MB RAM
- **Python:** `3.12.10` (`.venv`)
- **Project Folder:** `model_one/`

## Commands Run & Actual Results
1. **Smoke Test**
   - Command: `.\.venv\Scripts\python.exe "model_one/scripts/run_smoke_test.py"`
   - Result: **PASS** (`exit_code=0`)
2. **Full Pytest Suite**
   - Command: `.\.venv\Scripts\python.exe -m pytest "model_one/tests/" -v`
   - Result: **24 passed, 0 failed, 1 warning in 6.27s**
   - Warning: `sklearn` `ConvergenceWarning` at `max_iter=200` inside `test_f_bounded_arch_search_reproducible` (non-blocking).

## Suites Covered
- `tests/test_acceptance.py` — Genuine inference, separate `load_time_ms`, input/artifact validation, rollback on switch failure, bounded NAS, EDF scheduler, API integration.
- `tests/test_contract.py` — INT8 `int32`-accumulation overflow safety, structured L1 pruning shape shrinkage, SVD rank math, manifest/reload contract, `energy_source` enum, cooldown/infeasible fallback, per-layer mixed precision.
- `tests/test_chat_assistant.py` — Local assistant fallback & safety checks.
- `tests/test_energy_evidence.py` — Power-log ingestion & validation (rejects non-monotonic timestamps).
- `tests/test_workloads.py` — UCI HAR subject split, label mapping, invalid input rejection, download failure cleanup.

## Known Limitations
- Energy per inference is `estimated` (`15.0 W` PC / `4.5 W` Pi 4) unless a physical INA219/USB power meter log is ingested.
- Hardware tests were executed on Windows 11 AMD64; Raspberry Pi 4 ARM64 execution must be re-verified on device.
