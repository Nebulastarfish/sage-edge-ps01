# Raspberry Pi and physical-energy evidence

This guide adds a reproducible measurement path. It is not a claim that the Pi or a power meter has already been tested. Every output records the actual detected host and uses `measured`, `estimated`, `simulated`, or `unavailable` explicitly.

## Raspberry Pi setup and benchmark

On Raspberry Pi OS 64-bit, install Python and the project dependencies as described in the README. Run from the project root:

```bash
python scripts/run_smoke_test.py
python scripts/run_hardware_benchmark.py --candidate-id mlp_full_fp32 --candidate-id mlp_compact_int8_tensor --warmup 20 --runs 1000
python scripts/run_har_workload.py --download --runs 200
python -m pytest tests -q
```

`run_hardware_benchmark.py` runs single-sample inference on the current machine and stores host identity, measured p50/p95 latency trials, CPU/RAM/process RSS, temperature and explicit energy status under `results/device_benchmarks/`. It works on a PC too; compare records only when OS, power mode, workload, batch size, warmup and run count are controlled. Run IDs and raw trial arrays are included in JSON.

The UCI HAR command downloads the public 58 MB archive only when `--download` is requested. Its six-class, 561-feature workload is an inertial-sensor benchmark option. It is more representative of an edge sensor pipeline than digits, but it is not a defense-domain validation set.

## External power meter ingestion

The project does not assume a meter brand, serial protocol, or calibration. Collect a CSV from the meter's supported logger and align its capture window with a single candidate benchmark. Required columns are:

```csv
elapsed_s,voltage_v,current_a,temperature_c
0.0,5.08,0.42,43.1
0.5,5.07,0.48,43.4
1.0,5.08,0.45,43.8
```

`temperature_c` is optional. Time must be increasing; units must be seconds, volts, amps, and Celsius. The `--inferences` value must be the number of completed inferences inside the same captured interval. Preserve the raw CSV and do not count warmups as measured inferences unless they are included in the count and you say so.

Example:

```bash
python scripts/ingest_power_log.py results/physical_energy/raw/pi_run.csv \
  --candidate-id mlp_compact_int8_tensor \
  --run-id pi4_2026-12-25_run01 \
  --meter-name "INA219 + calibrated logger" \
  --inferences 1000
```

Output is written under `results/physical_energy/`. It contains the trapezoidal integral of V×I, gross joules, mean/peak watts, optional peak temperature, and gross mJ per inference. The record is labeled `measured`; idle baseline is **not** subtracted. Meter model, shunt calibration, sampling cadence, setup, and capture alignment must be documented in the run notes. Do not combine this measurement with estimated manifest energy or call the result calibrated without calibration evidence.

## Evidence checklist for a real device run

- Exact Pi model, OS image/kernel, CPU governor, power supply, ambient temperature, Python and dependency versions.
- Candidate/artifact hash, workload source/split, inference batch, warmup, trial count and run ID.
- Raw latency/power/temperature logs; timestamp alignment and meter calibration method.
- At least three repeated runs per candidate, plus idle baseline and a documented decision on whether baseline is subtracted.
- Same workload, profile/SLA and run procedure for fixed and adaptive comparison.
- Label every data field with its source. Missing temperature is `unavailable`, not zero. Scripted profiles remain `simulated`; the live endpoint marks fresh host inference timings `measured` and the user-provided SLA separately.
