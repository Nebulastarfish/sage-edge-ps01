# SAGE-EDGE — 12-Hour Acceptance Matrix (PS-01 Evidence First)

**Active directory:** `version 1/`  
**Branch:** `feat/janith-live-integration` (branched from `main` @ `f894b95`)  
**Host verified:** Windows 11 (AMD64), 12 logical / 6 physical cores, 15,676.86 MB RAM, Python 3.12.10  
**Status vocabulary:** `PASS` · `PARTIAL` · `NOT TESTED` · `SIMULATED` · `ESTIMATED` · `UNAVAILABLE`

---

## A. Final Test Gate (T01–T13)

| Test ID | Action | Status | Evidence / Limitation |
| :--- | :--- | :--- | :--- |
| **T01** | Fresh setup + import | `PASS` | Python 3.12.10, `requirements.txt` packages verified (`numpy`, `scikit-learn`, `psutil`, `fastapi`, `uvicorn`, `pytest`) |
| **T02** | Unit / contract / acceptance tests | `PASS` | `python -m pytest tests/ -v` (exact count recorded in final run summary) |
| **T03** | Smoke / app launch | `PASS` | `scripts/run_smoke_test.py` (`SMOKE TEST PASSED`); `run_sage_edge.py --help` inspected |
| **T04** | Inference baseline | `PASS` | `test_a_genuine_inference_and_separate_load_time` + live `POST /api/infer` |
| **T05** | Live telemetry | `PASS` | `TelemetryCollector.resource_snapshot()` samples `psutil` CPU/RAM/RSS with UTC timestamps; missing sensors return `null` / `unavailable` |
| **T06** | Workload stop (no orphan PID) | `PASS` | `test_workload_stop_terminates_child_process_no_orphan` verifies `psutil.pid_exists(pid) is False` after `stop()` |
| **T07** | Adaptive decision from snapshot | `PASS` | `controller.step_from_live_snapshot()` maps real `ResourceSnapshot` → `live-derived` application budget → existing `AdaptiveController.step()` |
| **T08** | Actual inference after switch | `PASS` | `_apply_and_verify()` loads `.npz`, checks SHA-256, runs 64-sample val inference, logs latency & status |
| **T09** | Infeasible profile | `PASS` | `extreme_infeasible` logs `switch_success=false` + exact violated constraints + fallback candidate |
| **T10** | CSV / JSONL download parity | `PASS` | `/api/download/evidence_csv` and `/api/download/evidence_jsonl` share exact `EVIDENCE_FIELDS` & matching `run_id` |
| **T11** | Fixed vs adaptive comparison | `PASS` | `scripts/run_adaptation_test.py` runs identical 6-step sequence (`Static FP32`, `Fixed Pruned FP32`, `Fixed INT8`, `Adaptive`) |
| **T12** | Real Raspberry Pi 4 validation | `NOT TESTED` | Physical Pi 4 not attached during this sprint; no Pi 4 performance claimed |
| **T13** | Final clean run | `PASS` | Re-run after final code edit; exact output captured in handoff summary |

---

## B. PS-01 Requirement Mapping

| PS-01 Capability | Status | Real Implementation / Honest Limitation |
| :--- | :--- | :--- |
| Live resource monitoring | `PASS` | `core/telemetry.py` (`psutil` 1s loop, `ResourceSnapshot`, optional Pi `vcgencmd get_throttled`) |
| Dynamic model compression | `PARTIAL` | Switches across pre-generated verified `.npz` variants (dense, structured L1 prune, SVD, compact). Knowledge distillation is **not** implemented in active `.npz` pipeline. |
| Hardware-aware architecture search | `PARTIAL` | `core/arch_search.py` evaluates 6 compact MLPs reproducibly (`seed=42`). Search results are not yet auto-promoted into `candidate_manifest.json`. |
| Adaptive quantization | `PASS` | Genuine `fp32`, `fp16`, `int8` (`per_tensor`, `per_channel`, int32 accumulate), and `mixed` (`per_layer_mixed`) artifacts verified on load. Pure-NumPy backend (no SIMD ONNX INT8 speedup yet). |
| Real-time inference & scheduling | `PARTIAL` | `core/scheduler.py` implements Priority + EDF queue with starvation aging; not yet wired to automatically trigger controller switching on burst misses. |
| Energy-aware computation | `ESTIMATED` | Analytical formula `active_power_watts * median_latency_ms` (`15.0 W` PC / `4.5 W` Pi 4). Not physically measured energy. |
| Automatic adaptation without manual retuning | `PASS` | `step_from_live_snapshot()` + `derive_live_profile()` close the loop `Snapshot → Budget → Controller → Load → Inference → Evidence Log`. Scripted `PROFILES` remain clearly labelled `simulated`. |
| Raspberry Pi 4 deployment | `NOT TESTED` | Deployment scripts exist (`setup_pi4.sh`, `start_sage_edge.sh`); hardware measurements pending physical Pi 4 access. |
