# Code provenance and AI assistance record

**Status: draft, team confirmation required.** This file records known assistance in this independent copy; it does not establish event eligibility. The original working-model authors, contribution dates and organizer interpretation are not independently verified here.

## Known source boundaries

| Source | Current knowledge | Verification needed |
|---|---|---|
| Existing `01_Working_Model/version 1` code and artifact content | Supplied as the user's existing project; original authorship and third-party content history unknown | Team adds names, dates, repository history, model/data/license attribution, and review sign-off |
| `chatgpt_model_one` copied modules/artifacts | Based on that supplied working model; copy is separate | Team verifies file-level history and each member's contributions before publication |
| Changes made for this copy | AI-assisted edits by ChatGPT Codex during this work, including strict schema fix, controller recovery/profile logic, evaluation script and documentation; subsequent changes in this upgrade also include UCI HAR adapter/workload script, live host-measurement path, energy CSV ingestion, dashboard and tests | Team reviews each change, edits as needed, records reviewer and date in contribution log |
| UCI HAR data | Proposed optional public dataset, not presently bundled | Cite Reyes-Ortiz et al., DOI 10.24432/C54S4K, CC BY 4.0; preserve attribution and confirm exact archive/version when downloaded |
| OpenAI integration | Existing optional server-side helper, tested with mocks; no live request in our checks | Team records whether it remains in public build and checks event rules for AI use |

## AI-assisted file map for this copy

The following files were created or edited with AI assistance in this work (including the earlier independent-copy pass). This is a disclosure list, not a claim that every line in each file originated here:

- Runtime/controller and schema: `core/controller.py`, `core/data_contract.py`, `core/benchmarks.py`, `core/workloads.py`, `core/energy_evidence.py`, `artifacts/candidate_manifest.json`.
- Dashboard: `dashboard/server.py`, `dashboard/index.html`, `dashboard/app.js`, `dashboard/styles.css`.
- Commands: `scripts/evaluate_candidates.py`, `scripts/run_adaptation_test.py`, `scripts/run_har_workload.py`, `scripts/run_hardware_benchmark.py`, `scripts/ingest_power_log.py`.
- Tests: `tests/test_contract.py`, `tests/test_acceptance.py`, `tests/test_workloads.py`, `tests/test_energy_evidence.py`.
- Project and screening material: `README.md`, `.gitignore`, `data/README.md`, `docs/HARDWARE_EVIDENCE.md`, all files under `reports/`, and all files under `submission/`.
- Copied model artifacts and other untouched inherited source are not relabeled as authored by this assistant. Their original human authorship remains unknown until the team supplies evidence.

## AI-assistance disclosure draft

“ChatGPT Codex was used to inspect the supplied project, propose and implement edits in the independent `chatgpt_model_one` copy, add tests and draft documentation. Team members must review, understand, test and take responsibility for all submitted code. The original project was user-supplied; the available evidence does not establish which original lines were authored by which team member or whether they meet the event's active-sprint rules. No claim of eligibility is made until the organizers confirm their policy in writing.”

## Team verification before publication

- [ ] List every team member and personal contribution with dated evidence.
- [ ] Review Git history/working files to distinguish pre-existing, new human-authored and AI-assisted content.
- [ ] Record human reviewer for each AI-assisted change and their understanding/approval.
- [ ] Identify all imported code, datasets, model artifacts and licenses/attributions.
- [ ] Keep the raw dataset outside Git unless repository size and license requirements are reviewed.
- [ ] Ask organizers about active-sprint authorship and AI assistance; attach their written response.
- [ ] Publish only claims supported by saved run records and exact host/workload metadata.

No names or approvals are prefilled because they were not provided or verified.
