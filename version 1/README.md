# SAGE-EDGE — Self-Adaptive, Energy-Aware Edge AI Framework

**AICUXORA 2027 | Defense | PS-01 | Dual-Target: PC Runtime & Raspberry Pi 4 Model B (4 GB ARM64)**

SAGE-EDGE is an end-to-end, self-adaptive Edge AI inference engine, model compression studio, and live Mission Control dashboard. It connects:

**Input Workload → Inference Engine → Host Resource Telemetry → Candidate Registry → Adaptive Controller → Automatic Verified Switch → Event Logging → Live Dashboard → Benchmark Comparison**

Every metric displayed in logs, APIs, and the UI carries explicit provenance (`measured`, `estimated`, `simulated`, or `unavailable`) with zero fabricated numbers.

---

## Run Standalone (Independent of Antigravity / Any IDE)

Double-click or execute the master launcher — it automatically activates `.venv`, checks/builds missing model artifacts, picks a free port, starts the Mission Control server, waits for `/api/health`, and opens your browser:

- **Windows (Double-Click):** `START_SAGE_EDGE.bat`
- **Windows / macOS / Linux CLI:**
  ```powershell
  python run_sage_edge.py                 # Standalone launch + auto-open browser
  python run_sage_edge.py --lan           # Bind 0.0.0.0 + print LAN URL for judges
  python run_sage_edge.py --run-tests     # Verify smoke + 13 pytest tests before launch
  python run_sage_edge.py --rebuild       # Retrain & rebuild all 10 compressed models
  python run_sage_edge.py --no-browser    # Headless mode (Raspberry Pi / SSH)
  python run_sage_edge.py --setup         # First-time auto venv + pip install
  ```
- **Raspberry Pi 4 / Linux:**
  ```bash
  chmod +x start_sage_edge.sh
  ./start_sage_edge.sh --lan --no-browser
  ```

---

## Key Capabilities

1. **Validated Inference Engine (`core/inference_engine.py`)**
   - Loads verified `.npz` model artifacts with separate `load_time_ms` tracking and explicit `gc.collect()` resource release on model switches.
   - Validates input shape (`(N, 64)` or `(N, 8, 8)`), dtype, finiteness, and batch size limits; outputs `InferenceRecord` with top-1 class, softmax confidence, latency, and error state.
2. **Candidate Registry (`core/registry.py`)**
   - Verifies artifact existence, SHA-256 checksums, and `.npz` loadability from `artifacts/candidate_manifest.json` before exposing candidates to the controller.
3. **Real-Time Host Telemetry (`core/telemetry.py`)**
   - Streams live CPU %, per-core utilization, frequency, RAM used/available, swap, disk/network I/O, SoC/CPU temperature (when exposed by OS), process RSS, thread count, queue length, and deadline misses into a thread-safe 60-sample ring buffer.
4. **Adaptive Decision Controller (`core/controller.py`)**
   - Filters candidates by hard constraints (`p95_latency_ms <= deadline_ms`, `tensor_memory_kb <= memory_budget_kb`, `energy_per_inference_mj <= energy_budget_mj`).
   - Ranks feasible candidates using configurable policies (`balanced`, `accuracy_first`, `latency_first`, `low_energy`) with cooldown/hysteresis protection, post-switch inference verification, automatic rollback on failure, and honest infeasible fallback.
5. **Orthogonal Compression & INT8 Quantization (`core/compression.py`)**
   - **FP32** baseline floating point (`4 bytes/param`).
   - **FP16** half-precision floating point (`2 bytes/param`, `[-65000, 65000]` overflow clamp).
   - **INT8** symmetric signed integer (`1 byte/param`, **per-tensor** and **per-channel**) using a safe 3-stage pipeline (`Quantize → INT32 Accumulate → Dequantize`) to prevent `int8 @ int8` modulo-256 overflow.
   - **Structured L1 Neuron Pruning** (physically slicing rows/columns/biases + optional SGD fine-tuning recovery) and **Low-Rank SVD Factorization**.
6. **Priority + EDF Workload Scheduler (`core/scheduler.py`)**
   - Bounded request queue (`max_queue_size=64`) supporting Priority + Earliest-Deadline-First scheduling with starvation-aging protection and `perf_counter()` deadline-miss accounting.
7. **Bounded Hardware-Aware Architecture Search (`core/arch_search.py`)**
   - Reproducible fixed-seed (`42`) evaluation of 6 compact MLP architectures on the frozen `digits` split, saving feasibility and ranking results to `results/arch_search_results.json`.
8. **Offline-Safe Mission Control Dashboard (`dashboard/`)**
   - FastAPI + Uvicorn backend with zero-CDN HTML5 Canvas UI across 5 tabs:
     1. **Mission Control** (active candidate, constraint headroom gauges, profile triggers, rejected candidates, cooldown state, live switch timeline)
     2. **Inference Console & EDF Scheduler** (real model inference on test samples + mixed-priority workload burst testing)
     3. **Live PC / Task Manager** (60s rolling Canvas sparklines, per-core CPU matrix, hardware counters)
     4. **Compression, Lab & Arch Search** (FP32/FP16/INT8 comparison, live Matrix Ops Lab, Candidate Builder, Controlled Benchmark Runner, Bounded Arch Search, Pareto Frontier plot)
     5. **Baselines, Manifest & Audit** (Static vs Fixed vs Adaptive comparison, searchable manifest, experiment ledger, raw CSV/JSON downloads)

---

## Repository Structure

```text
SAGE/
├── core/
│   ├── arch_search.py          # Reproducible bounded architecture search (<= 6 compact MLPs)
│   ├── benchmarks.py           # Warmup + 40-trial benchmark runner, raw CSVs, manifest & ledger writers
│   ├── compression.py          # FP32, FP16, INT8 (per-tensor/per-channel), L1 pruning, SVD, Matrix Lab
│   ├── controller.py           # Constraint filter, policy ranker, cooldown/hysteresis, verified switch & rollback
│   ├── data_contract.py        # Strict schemas & validators (Candidate, RuntimeEvent, Inference, Benchmark)
│   ├── inference_engine.py     # Validated .npz inference runner with separate load_time_ms & cleanup
│   ├── models.py               # Frozen load_digits split, MLP trainer, SGD fine-tuning, .npz serialization
│   ├── registry.py             # Artifact existence, SHA-256, and loadability verifier
│   ├── scheduler.py            # Bounded Priority + EDF workload scheduler with starvation aging
│   └── telemetry.py            # Live PC / Raspberry Pi 4 OS & process telemetry collector
├── dashboard/
│   ├── app.js                  # Pure HTML5 Canvas charts, live polling, interactive labs (zero CDN)
│   ├── index.html              # 5-tab Mission Control & Task Manager UI
│   ├── server.py               # FastAPI + Uvicorn local API and static server
│   ├── styles.css              # Dark engineering theme driven by theme_config.json CSS variables
│   └── theme_config.json       # User-editable palette, title, badge, font scale, and refresh rate
├── scripts/
│   ├── register_experiment.py  # CLI to build, benchmark, and register a new compressed candidate
│   ├── run_adaptation_test.py  # Unattended 6-step profile transition + baseline comparison script
│   ├── run_smoke_test.py       # Fast host hardware, telemetry, and quick MLP smoke check
│   └── train_and_build.py      # Trains base models and builds the 8-candidate manifest
├── tests/
│   ├── test_acceptance.py      # End-to-end tests A, B, D, F, I, J (inference, rollback, EDF, search, API)
│   └── test_contract.py        # Schema, INT8 int32-accumulation, pruning, SVD, and cooldown tests
├── artifacts/                  # Frozen eval split, candidate_manifest.json, and versioned .npz models
├── results/                    # Immutable raw benchmark CSVs, summary.csv, ledger, and runtime_events.jsonl
├── docs/
│   ├── ARCHITECTURE.md         # System diagram, controller algorithm, and provenance model
│   ├── COMPRESSION_GUIDE.md    # Format decision matrix, Pareto reading, debugging, and INA219 upgrade guide
│   └── HANDOFF.md              # Verified run results, launch commands, and compliance notes
└── requirements.txt
```

---

## Quick Start (Windows / macOS / Linux PC)

```powershell
# 1. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Verify host hardware & telemetry
.\.venv\Scripts\python.exe scripts/run_smoke_test.py

# 3. Train base MLPs, build 8 compressed candidates, and benchmark
.\.venv\Scripts\python.exe scripts/train_and_build.py

# 4. Run 6-step adaptation & baseline comparison
.\.venv\Scripts\python.exe scripts/run_adaptation_test.py

# 5. Run full automated acceptance & contract test suite (12 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 6. Launch Mission Control Dashboard (open http://127.0.0.1:8080)
.\.venv\Scripts\python.exe dashboard/server.py --host 127.0.0.1 --port 8080
```

## Quick Start (Raspberry Pi 4 Model B 4 GB — ARM64)

```bash
# Prefer system-packaged scientific libraries on Raspberry Pi OS ARM64
sudo apt update && sudo apt install -y python3-venv python3-numpy python3-psutil python3-sklearn
python3 -m venv --system-site-packages .venv
.venv/bin/pip install fastapi uvicorn pytest

.venv/bin/python scripts/run_smoke_test.py
.venv/bin/python scripts/train_and_build.py
.venv/bin/python scripts/run_adaptation_test.py
.venv/bin/python -m pytest tests/ -v

# Launch locally or expose on LAN for demo judges:
.venv/bin/python dashboard/server.py --host 0.0.0.0 --port 8080
```

---

## Customization & Further Reading

- **Theme & Refresh Rate:** Edit [dashboard/theme_config.json](dashboard/theme_config.json) (no code changes required).
- **Compression Playbook:** [docs/COMPRESSION_GUIDE.md](docs/COMPRESSION_GUIDE.md)
- **System Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Verified Handoff Report:** [docs/HANDOFF.md](docs/HANDOFF.md)

---

## Attributions & Licenses

- **Dataset:** UCI ML / `scikit-learn` `load_digits` dataset (1,797 samples, 64 features, 10 classes), BSD-3-Clause (`scikit-learn`).
- **Python Libraries:** `numpy` (BSD-3-Clause), `scipy` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `psutil` (BSD-3-Clause), `fastapi` (MIT), `uvicorn` (BSD-3-Clause), `pytest` (MIT).

## Known Limitations & Provenance Notes

- **Estimated Energy (`energy_source: "estimated"`):** Energy per inference uses the analytical model `energy_per_inference_mj = P_active_watts * median_latency_ms` (`15.0 W` PC / `4.5 W` Raspberry Pi 4) unless a physical INA219 or USB power meter is connected.
- **OS Sensor Availability (`unavailable`):** Metrics not exposed by the host OS (such as CPU temperature or disabled Windows PDH performance counters) are reported honestly as `unavailable`.
- **Raspberry Pi 4 FP16 Behavior:** ARM Cortex-A72 has NEON SIMD for FP32 but no native FP16 arithmetic unit; FP16 halves tensor RAM (`0.50x`) while compute latency may exceed FP32.
