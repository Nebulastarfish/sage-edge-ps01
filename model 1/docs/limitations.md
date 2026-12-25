# Model One — Known Limitations

1. **Estimated Energy:** Power/energy numbers default to `estimated` unless physical sensor logs (e.g., INA219 / USB power meter) are ingested via `scripts/ingest_power_log.py`.
2. **OS Sensors:** CPU temperature and disabled Windows PDH counters are reported honestly as `unavailable`.
3. **Host Differences:** Benchmark timings in the bundled manifest were captured on Windows 11 AMD64; re-run `scripts/train_and_build.py` on Raspberry Pi 4 ARM64 for device-specific latencies.
4. **Dataset Scope:** Primary runtime demonstration uses `load_digits` (64-feature tabular/8×8 image classification); UCI HAR loader is included for extended workload evaluation.
