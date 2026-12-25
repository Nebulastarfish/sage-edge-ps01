# Model One — Requirements Traceability Matrix

| Requirement | Source | Implementation File(s) | Verification Method | Status | Evidence | Remaining Work |
|---|---|---|---|---|---|---|
| Separate `model_one/` folder preserving originals | Prompt §2 | `model_one/` | Directory check | PASS | Created via copy; `chatgpt_model_one/` and `final dashboard one/` untouched | None |
| Visible title `Model One` | Prompt §2 | `dashboard/theme_config.json`, `dashboard/index.html` | File & UI inspection | PASS | Title, brand name, and badge updated to `Model One` | None |
| Real validated inference engine | Prompt §3, §5 | `core/inference_engine.py` | `test_a_*`, `test_b_*` | PASS | Included in `24 passed` pytest run | None |
| Candidate registry & SHA-256 verification | Prompt §3 | `core/registry.py` | `test_manifest_and_artifact_reload_contract` | PASS | 11 verified `.npz` candidates | None |
| Dynamic compression & per-layer quantization | PS-01 | `core/compression.py`, `core/models.py` | `test_contract.py` | PASS | FP32, FP16, INT8, MIXED, L1 prune, SVD | None |
| Bounded hardware-aware NAS | PS-01 | `core/arch_search.py` | `test_f_bounded_arch_search_reproducible` | PASS | 6-arch search (seed `42`) | Optional larger CNN space |
| Priority + EDF workload scheduler | PS-01 | `core/scheduler.py` | `test_j_workload_scheduler_edf_and_misses` | PASS | Passed with miss counting | None |
| Tactical dashboard + Benchmarking Terminal | Prompt §3–4 | `dashboard/index.html`, `styles.css`, `app.js`, `server.py` | Live HTTP probe | PASS | 7 views + `/api/terminal/run` | On-Pi browser check |
| Physical wattage measurement | PS-01 | `core/energy_evidence.py`, `scripts/ingest_power_log.py` | `test_energy_evidence.py` | PARTIAL | Log ingestion tested; no physical INA219 attached | Attach INA219 on Pi 4 |
