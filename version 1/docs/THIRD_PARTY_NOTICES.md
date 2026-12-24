# Third-Party Notices & Attributions

This document lists open-source libraries, datasets, and tooling used by the active SAGE-EDGE runtime (`version 1/`).

## Dataset

- **`load_digits` (UCI Optical Recognition of Handwritten Digits)**
  - Accessed via `scikit-learn` (`sklearn.datasets.load_digits`)
  - 1,797 samples, 64 features (8×8), 10 classes
  - Frozen split saved in `version 1/artifacts/digits_eval_split.npz` (`sha256:A217BF514EC3`)
  - License: BSD-3-Clause (`scikit-learn`) / CC BY 4.0 (UCI ML Repository attribution)

## Python Dependencies (`version 1/requirements.txt`)

| Package | Version Constraint | License | Purpose |
| :--- | :--- | :--- | :--- |
| `numpy` | `>=1.26.0` | BSD-3-Clause | Tensor ops, `.npz` serialization, FP32/FP16/INT8 math |
| `scikit-learn` | `>=1.4.0` | BSD-3-Clause | `load_digits` dataset & baseline `MLPClassifier` training |
| `psutil` | `>=5.9.0` | BSD-3-Clause | Live host CPU, RAM, swap, disk/net I/O, process RSS telemetry |
| `fastapi` | `>=0.110.0` | MIT | Local Mission Control HTTP API |
| `uvicorn` | `>=0.27.0` | BSD-3-Clause | ASGI server |
| `pytest` | `>=8.0.0` | MIT | Automated contract, acceptance, live-snapshot & workload tests |

## Frontend Assets

- Zero external CDN assets, web fonts, or third-party JS charting libraries. All charts use native HTML5 `<canvas>` in `version 1/dashboard/app.js`.

## Project History & Provenance Note

- Earlier repository scaffold and `version 1/` commits (`3544a26`–`5fff69a`) are preserved in Git history without squashing or rewriting timestamps.
- Contributions on `feat/janith-live-integration` extend `version 1/` directly; AI-assisted development should be disclosed per AICUXORA organizer guidance (`aicuxora2027@gmail.com`).
