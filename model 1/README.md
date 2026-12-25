# SAGE-Edge | Independent model-orchestration build

SAGE-Edge is a local Python demonstration of a small edge inference runtime. It verifies a registry of compressed digit-classification MLPs, observes host telemetry, filters candidates against latency, tensor-memory and energy budgets, chooses a candidate, runs a verification inference, and records a decision. This folder is a separately prepared copy; the original working model remains outside it.

## What it demonstrates

- NumPy MLP inference for a frozen `scikit-learn` `load_digits` split (64 inputs, 10 classes).
- FP32, FP16, INT8 (per-tensor and per-channel), structured pruning, low-rank factorization and mixed-precision candidates.
- Manifest validation, artifact SHA-256 checks, shape/finiteness validation, verified switch and rollback path.
- Feasibility-first selection with balanced, accuracy-first, latency-first and low-energy policies, cooldown and hysteresis.
- Host telemetry, a bounded priority/EDF scheduler, benchmark scripts, baseline comparison and local dashboard.
- Optional UCI HAR six-class smartphone inertial-sensor workload (561 features/window) alongside digits; raw data is downloaded only on explicit request.
- A live dashboard action that remeasures candidate inference latency on the current PC/Pi before applying an operator-provided p95 SLA.
- A Pi-friendly hardware benchmark bundle and strict external meter CSV ingestion with measured energy/temperature provenance.
- Optional server-side OpenAI Responses API engineering helper. It has a local demo mode without credentials.

## Architecture

```text
profile + host telemetry
          |
          v
candidate registry --> feasibility filter --> policy ranking
          |                                      |
          +------ artifact integrity <-----------+
                                                 v
                                    load + verification inference
                                                 |
                         dashboard <-- event log + benchmark exports
```

The Python implementation is split among `core/` (data contracts, models, inference, compression, registry, controller, telemetry, scheduler and benchmarks), `dashboard/` (FastAPI plus static browser UI), `scripts/` (build, smoke, adaptation and candidate evaluation), and `tests/` (acceptance, contract and assistant tests).

## Setup (Windows PowerShell)

From this folder, use Python 3.10 or later. To use a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below use the workspace's already installed virtual environment one folder above this copy. If you created the local `.venv`, replace the executable with `.\.venv\Scripts\python.exe`.

## Run and verify

```powershell
..\.venv\Scripts\python.exe -m pytest tests -q
..\.venv\Scripts\python.exe scripts/run_smoke_test.py
..\.venv\Scripts\python.exe scripts/run_adaptation_test.py
..\.venv\Scripts\python.exe scripts/evaluate_candidates.py mlp_full_fp32 test_1
..\.venv\Scripts\python.exe scripts/run_hardware_benchmark.py --candidate-id mlp_full_fp32 --candidate-id mlp_compact_int8_tensor --warmup 20 --runs 100
..\.venv\Scripts\python.exe run_sage_edge.py --no-browser
```

The launcher searches for an available local port and checks `/api/health` before reporting ready. Open the printed URL in a browser. `scripts/train_and_build.py` rebuilds candidate artifacts and benchmarks; it writes files under `artifacts/` and `results/`, so preserve the supplied baseline before running it.

Click **Measure this host & adapt** in Mission Control for a fresh per-candidate single-sample latency pass on the current host, then apply the p95 SLA entered beside the button. The event distinguishes measured latency from the operator-provided SLA and from simulated profile buttons. The candidate test-accuracy delta is manifest/held-out metadata, not a live prediction metric. Energy is not turned into measured evidence by this control.

The candidate evaluation command prints held-out accuracy, macro precision/recall/F1 and a confusion matrix. It evaluates the frozen digits split; it does not claim generalization beyond `load_digits`. For the optional UCI HAR feature workload, follow [data/README.md](data/README.md). For Raspberry Pi and power-meter capture/ingestion, follow [docs/HARDWARE_EVIDENCE.md](docs/HARDWARE_EVIDENCE.md).

## Configuration and AI helper

The server runs without an API key. To enable the optional helper, set `OPENAI_API_KEY` in the server process environment and optionally set `OPENAI_MODEL` (default `gpt-4.1-mini`). `.env.example` documents names only; no dotenv auto-loader is used. The browser never receives the key. Calls have a timeout and bounded question length. Unit tests mock the service; no live API call was made in this verification. API use may incur charges.

## Evidence and screening

See `reports/initial_assessment.md`, `reports/requirements_traceability.md`, `reports/testing_report.md`, `reports/comparison_report.md`, `reports/panel_preparation.md`, and `reports/final_screening_checklist.md`. Technical design notes remain in `docs/`.

The official event instructions summarized in the supplied execution guide weight problem/impact (30%), technical execution (25%), demo (25%), and team execution/communication (20%). The `submission/` folder has a public README draft, runbook, pitch and contribution/provenance templates; no public repository was created or published. Confirm current portal rules and organizer interpretation before submission. This copy is not represented as eligible or guaranteed a particular score: active-sprint authorship and AI assistance rules remain unresolved, and Raspberry Pi plus physical meter validation are not evidenced.

## Limitations

- Current physical-host software benchmark is Windows 11 AMD64; Raspberry Pi/ARM64 is not verified.
- UCI HAR option is implemented, but the data download could not run in this network-restricted environment; no real HAR metric is claimed. Run it with `--download` in a network-enabled environment or provide the extracted archive.
- Manifest energy per inference is analytical and labeled estimated; the meter-log ingestion tool can save separate measured gross-energy evidence when a real, aligned meter CSV is supplied.
- Scenario profiles are simulated inputs. The demonstrated switch proves orchestration on this host, not a field deployment.
- The custom `test_1` candidate meets the strict scripted deadline with lower held-out accuracy than the full FP32 model.
- The small digits dataset is a software testbed, not a representative defense workload.
- One sklearn convergence warning appears in a bounded architecture-search acceptance test.
- Provenance/eligibility rules for the event and use of AI assistance need organizer confirmation.
