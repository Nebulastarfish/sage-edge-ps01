# Model One — Final Screening Checklist

| Criterion | Status | Evidence |
|---|---|---|
| Project installable & self-contained | PASS | `requirements.txt`, `run_sage_edge.py`, `START_SAGE_EDGE.bat`, `start_sage_edge.sh` |
| Visually professional & cohesive UI | PASS | Tactical olive-emerald sidebar UI inspired by `Sage_edge_dashboard-main` |
| Main workflow obvious to reviewers | PASS | 7-view sidebar + hero active candidate + headroom gauges + terminal |
| Real vs estimated/simulated separated | PASS | Explicit `MEASURED`, `ESTIMATED`, `SIMULATED` badges across UI and API |
| Metrics backed by actual execution | PASS | 11 `.npz` artifacts + `candidate_manifest.json` + raw CSV logs |
| Invalid inputs handled cleanly | PASS | Verified by `test_b_candidate_and_input_validation` and `test_workloads.py` |
| Secrets protected | PASS | No hard-coded keys; `.env.example` & `.gitignore` present |
| Automated tests passing | PASS | `24 passed, 0 failed` in `6.27s` |
| Physical Pi 4 power meter attached | NOT VERIFIABLE | Pending on-hardware INA219 test (log ingestion code verified) |
