# SAGE-EDGE — Self-Adaptive, Energy-Aware Edge AI Framework

**AICUXORA 2027 · Defense · PS-01**

> **Active tested build:** [`version 1/`](version%201/) (FastAPI + offline HTML5 Canvas Mission Control + verified `.npz` adaptive runtime).
> **Pi 4 snapshot (merged via PR #1):** [`rasp ver 1/`](rasp%20ver%201/) — scripts & bundle for Raspberry Pi 4 (4 GB ARM64). **Not yet benchmarked on physical Pi 4 hardware.**

---

## Quick Start (Active Build: `version 1/`)

Python 3.10+ (tested on Python 3.12.10, Windows 11 AMD64).

```powershell
cd "version 1"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Automated contract, acceptance, live-snapshot & bounded-workload tests
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Smoke test & 6-step adaptation baseline comparison
.\.venv\Scripts\python.exe scripts/run_smoke_test.py
.\.venv\Scripts\python.exe scripts/run_adaptation_test.py

# 3. Launch Mission Control Dashboard (http://127.0.0.1:8080)
.\.venv\Scripts\python.exe run_sage_edge.py --no-browser
```

On Raspberry Pi OS 64-bit (**only on actual Pi 4 hardware**):

```bash
cd "version 1"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest tests/ -v
python run_sage_edge.py --lan --no-browser
```

---

## What Is Implemented vs. Limitations (Honest Provenance)

- **LIVE (`measured`):** `psutil` CPU %, per-core CPU, RAM used/available/%, process RSS, optional worker PID RSS, inference latency (`perf_counter`), peak traced allocations (`tracemalloc`).
- **LIVE-DERIVED (`live-derived`):** Application-level resource budget policy in `core/telemetry.py` (`derive_live_profile`) feeds real snapshots into `core/controller.py` (`AdaptiveController`). This does **not** throttle the OS CPU or RAM.
- **SIMULATED (`simulated`):** The 6 scripted defense operating profiles (`PROFILES` in `core/controller.py`) and interactive constraint sliders.
- **ESTIMATED (`estimated`):** Energy per inference uses the analytical model `active_power_watts * median_latency_ms` (`15.0 W` PC / `4.5 W` Pi 4). No physical power meter is attached.
- **UNAVAILABLE (`unavailable` / `null`):** CPU temperature on Windows and Raspberry Pi `vcgencmd get_throttled` on non-Pi hosts. Never faked as `0`.
- **NOT TESTED ON PI:** All current manifest benchmarks were collected on Windows 11 (AMD64).
- **Bounded demo workloads:** `prime`, `pi_approx` (series approximation, not exact digits), `matrix` (deterministic fixed-seed matmul), and `game` (interaction demo only, not a CPU benchmark) execute safely via allow-listed worker logic with real PID termination on Stop.

---

## Documentation & Evidence

- [`version 1/docs/12H_ACCEPTANCE_MATRIX.md`](version%201/docs/12H_ACCEPTANCE_MATRIX.md) — T01–T13 & PS-01 acceptance matrix
- [`version 1/docs/THIRD_PARTY_NOTICES.md`](version%201/docs/THIRD_PARTY_NOTICES.md) — Libraries, dataset, and license attributions
- [`version 1/docs/ARCHITECTURE.md`](version%201/docs/ARCHITECTURE.md) — Architecture & data flow
- [`version 1/docs/HANDOFF.md`](version%201/docs/HANDOFF.md) — Verified 10-candidate benchmark summary
- [`version 1/PI4_README.md`](rasp%20ver%201/PI4_README.md) — Raspberry Pi 4 deployment notes

**Note on legacy files:** `version 1/sage_edge/` contains an earlier ONNX/SQLite experiment tree trained on a different split (`digits_split_seed42.npz`) and is preserved for history only; it is not loaded by the active `.npz` runtime.
