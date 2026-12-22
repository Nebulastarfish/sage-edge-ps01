# SAGE-Edge — Self-Adaptive, Energy-Aware Edge AI Framework

**AICUXORA 2027 · Defense · PS-01**

SAGE-Edge is a proposed team project for demonstrating an Edge AI runtime that automatically selects model configurations under changing resource, workload, deadline, and energy constraints. Develop locally first, then deploy and measure on a borrowed Raspberry Pi where available.

> **Status:** Initial project scaffold only. This is not yet a completed PS-01 solution. Candidate metrics in the demo are synthetic examples. Real model inference, measured compression, working quantization, genuine candidate architecture search, multi-task scheduling, and measured/calibrated energy evaluation remain to be implemented and verified.

## Start locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run tests:

```bash
python -m pytest
```

## Key files

- `app.py` — Streamlit dashboard concept using clearly labelled illustrative metrics.
- `src/sage_edge/controller.py` — deterministic feasibility-first candidate selector; this is not NAS and does not run neural-network inference.
- `src/sage_edge/profiles.py` — sample candidates and resource profiles, explicitly marked synthetic.
- `tests/` — initial controller tests.
- `docs/` — architecture, workflow, requirements traceability, team roles, collaboration guidance, and recruitment blueprint.

## PS-01 capabilities to implement and validate

1. Automatic adaptation to changing hardware/resource conditions.
2. Dynamic compression responsive to resource budgets.
3. Hardware-aware architecture search considering latency, memory and energy.
4. Adaptive numerical precision, such as FP32/INT8 where the backend supports it.
5. Real-time inference optimization under variable workloads and deadlines.
6. Energy-aware computation and resource allocation across tasks.
7. Monitoring for accuracy, latency, memory and energy.
8. Comparisons against static, fixed-compression and fixed-precision baselines under changing conditions.
9. Demonstration that the runtime adapts without manual retuning.

See `docs/requirements-traceability.md` for acceptance tests and evidence.

## Proposed stack

Python · PyTorch/TorchVision · supported inference/quantization backend · NumPy/Pandas · `psutil` · Streamlit · Plotly · pytest · Raspberry Pi OS 64-bit for optional physical deployment.

## Design workspace

Editable Figma file: https://www.figma.com/design/kRxDmhw5MebhQGC0GhpCcG

## Team workflow and attribution

See `CONTRIBUTING.md` and `docs/team-roles.md`. Use personal accounts and reviewable pull requests. Never commit passwords or tokens. Attribute public code, datasets, and models, and check AICUXORA's active-sprint and AI-assisted-code rules before submission.

Never present simulated values, placeholder metrics, or uncalibrated energy estimates as device measurements. This repository is a working scaffold, not a claim that the official requirements are already satisfied.
