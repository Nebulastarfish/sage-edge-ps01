# SAGE-EDGE — Raspberry Pi 4 Model B (4 GB) Package (`rasp ver 1`)

Minimal, self-contained runtime bundle for **AICUXORA 2027 · Defense · PS-01 (*Self-Adaptive, Energy-Aware Edge AI Framework*)** containing only the files required to install, verify, benchmark, and run SAGE-EDGE on a **Raspberry Pi 4 Model B (4 GB RAM, ARM64 / Raspberry Pi OS)**.

---

## 1. What's Included (and What Was Stripped)

- **Included:**
  - `run_sage_edge.py` — Standalone master launcher (auto-uses `.venv`, picks a free port, checks `/api/health`).
  - `setup_pi4.sh` — One-time Pi OS ARM64 setup (`apt` scientific libs + `--system-site-packages` `.venv` + Pi 4 re-benchmark + tests).
  - `start_sage_edge.sh` — One-command launcher for Raspberry Pi / Linux.
  - `requirements.txt` — Lightweight ARM64-safe dependencies (no PyTorch, TensorFlow, ONNX Runtime, or Streamlit bloat).
  - `core/` — Full adaptive runtime (`telemetry`, `compression`, `models`, `inference_engine`, `registry`, `controller`, `scheduler`, `arch_search`, `benchmarks`, `data_contract`).
  - `dashboard/` — Offline-safe FastAPI + HTML5 Canvas Mission Control UI (`theme_config.json`, zero external CDNs).
  - `artifacts/` — Frozen `digits_eval_split.npz`, `candidate_manifest.json`, and all 10 verified `.npz` models.
  - `scripts/` — `run_smoke_test.py`, `train_and_build.py`, `run_adaptation_test.py`, `register_experiment.py`.
  - `tests/` — `test_contract.py` and `test_acceptance.py` (13 automated tests).
  - `results/raw/` — Clean empty directory ready for genuine Pi 4 logs.
- **Excluded (not needed on Pi 4):**
  - `.venv/`, `__pycache__/`, `.pytest_cache/`, `.git/`
  - Windows launcher (`START_SAGE_EDGE.bat`)
  - Legacy `sage_edge/` ONNX prototype, `sage_test_1.py`, `sage_edge_events.jsonl`, `chat.md`
  - Prior Windows laptop benchmark logs in `results/` and extra documentation files

---

## 2. Quick Start on Raspberry Pi 4 (4 GB ARM64)

Copy the `rasp ver 1` folder (or unzip `rasp ver 1.zip`) onto your Raspberry Pi (e.g. `~/sage-pi`), then run:

```bash
cd ~/sage-pi
chmod +x setup_pi4.sh start_sage_edge.sh

# 1. One-time install + real Pi 4 re-benchmark + full verification
./setup_pi4.sh

# 2. Launch Mission Control (headless over SSH, accessible on LAN)
./start_sage_edge.sh --lan --no-browser

# Or on Raspberry Pi Desktop with browser auto-open:
./start_sage_edge.sh --lan
```

Then open `http://<PI_IP_ADDRESS>:8080` from your laptop/phone on the same Wi-Fi (or `http://127.0.0.1:8080` on the Pi Desktop).

---

## 3. Useful Commands

```bash
.venv/bin/python run_sage_edge.py --smoke-only    # Quick health + 13-test check
.venv/bin/python run_sage_edge.py --run-tests     # Verify before starting server
.venv/bin/python run_sage_edge.py --rebuild       # Re-train & re-benchmark on Pi 4
.venv/bin/python scripts/run_adaptation_test.py   # 6-step PS-01 defense adaptation audit
```

---

## 4. Raspberry Pi 4 Hardware Notes

- **SoC Temperature:** Automatically read from `/sys/class/thermal/thermal_zone0/temp` (`measured`).
- **FP16 Trade-Off:** Cortex-A72 has NEON SIMD for FP32 but **no native FP16 ALU**. `W16A32 BLAS` halves tensor RAM (`0.50x`); native `float16` compute may be slower than FP32.
- **Energy Model:** Defaults to `estimated` at `4.5 W` active power on Raspberry Pi 4 (`energy_per_inference_mj = 4.5 * median_latency_ms`). Replace `estimate_active_power_watts()` in `core/benchmarks.py` with an INA219 sensor reading to switch `energy_source` to `"measured"`.
- **Re-benchmark on Pi:** The bundled `candidate_manifest.json` starts with dev-machine numbers until `setup_pi4.sh` (or `--rebuild`) runs on the Pi 4 to record real Cortex-A72 timings.
