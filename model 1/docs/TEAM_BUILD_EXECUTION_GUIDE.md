# SAGE-EDGE Team Build and AI Agent Execution Guide

This is the working plan for completing the next SAGE-EDGE build. It assigns human ownership, defines how AI agents should work, lists the project files each workstream owns, and sets evidence gates for model accuracy and integration.

## 1. Outcome and working rules

Deliver a reproducible SAGE-EDGE release that improves or protects model quality, adds agreed capabilities, and keeps the dashboard understandable and customizable. A change is complete only when its code, evidence, documentation, and handoff are present in the same change set.

- **You — project lead and integrator:** decide scope and acceptance targets, assign work, resolve tradeoffs, review evidence, and approve integration and release.
- **Janet — model quality and feature development:** owns model experiments and model/backend feature work.
- **Santosh — UI and customization:** owns dashboard behavior, presentation, and user-facing customization.
- **AI agents — scoped implementers and reviewers:** work on one named task and file area at a time. The human owner reviews and accepts every change.

Keep all source and project documentation inside `version 1/`. Do not edit generated artifacts or change shared interfaces without stating why and identifying downstream files. Do not let two agents edit the same files concurrently.

## 2. File ownership and change map

| Work | Owner | Main files | Expected output |
|---|---|---|---|
| Accuracy baseline and experiments | Janet | `core/models.py`, `scripts/train_and_build.py`, `scripts/register_experiment.py`, `artifacts/digits_eval_split.npz` | Reproducible candidate, validation evidence, test-set result recorded once for final evaluation |
| Runtime/model capability | Janet | `core/inference_engine.py`, `core/compression.py`, `core/registry.py`, `core/data_contract.py`, `core/controller.py` | Implemented capability with contract and regression coverage |
| UI and customization | Santosh | `dashboard/index.html`, `dashboard/app.js`, `dashboard/styles.css`, `dashboard/theme_config.json` | Usable dashboard change with clear states, sensible defaults, and documented settings |
| API integration | Janet + Santosh; lead coordinates | `dashboard/server.py`, `core/data_contract.py`, related UI/API files | Agreed request/response contract, error and loading states, integration evidence |
| Verification and release notes | You; owners supply evidence | `tests/`, `docs/`, `results/`, `README.md` | Recorded commands, outcomes, limitations, and user-facing instructions |

Add a new file only when it has a clear owner, purpose, and entry point. Prefer extending an existing module when the change belongs to its current responsibility. Keep one concern per new module and add a concise docstring or README entry explaining how it is used.

## 3. Build sequence and gates

### Stage A — agree scope and freeze the baseline

**Lead:** you. **Support:** Janet and Santosh.

1. Pick the next deliverable in plain language: one model-quality goal, one agreed feature goal, and any UI work needed to expose them.
2. Write measurable acceptance criteria before implementation. Include the expected behavior, target hardware, constraints, and how the result will be measured. If an accuracy target is not agreed, do not invent one; compare against the current baseline and report the tradeoff.
3. Confirm the frozen split at `artifacts/digits_eval_split.npz` and the current reference in `docs/HANDOFF.md`. Record the commit SHA and environment used for the baseline.
4. Create separate task branches or isolated work areas for independent work. Keep shared interfaces and integration changes with the lead until the owners agree on the contract.

**Gate A:** scope, acceptance criteria, owner, files, and baseline are written down. No agent begins broad implementation without these.

### Stage B — model accuracy and candidate work

**Owner:** Janet. **AI agent role:** model experiment implementer; a separate reviewer agent can inspect methodology after implementation.

1. Inspect `core/models.py`, `scripts/train_and_build.py`, `scripts/register_experiment.py`, the frozen split, and existing results before editing.
2. Form a hypothesis for each experiment. Change one major factor at a time where practical; preserve a comparable baseline and record random seed, architecture, training settings, compression settings, and host.
3. Use training data for fitting and validation data for candidate choice. Keep the test split as a final holdout; do not repeatedly tune against test accuracy.
4. Register each candidate with a unique ID and artifact path. Record validation/test accuracy, latency, memory, compression, metric provenance, and run ID. Never overwrite the baseline or a prior result silently.
5. Run the existing focused checks and full acceptance suite after the candidate is ready. Compare accuracy and resource tradeoffs against the recorded baseline, including failed or inconclusive experiments.

**Gate B:** Janet provides the candidate ID, exact commands, run ID, reproducibility details, comparison table, test outcome, and known limitations. The lead checks the evidence before promotion.

### Stage C — feature and UI work

**Owners:** Janet for backend/model behavior; Santosh for dashboard behavior.

1. Janet documents the API/data shape and status/error cases before the UI depends on a new capability.
2. Santosh implements the UI from that agreed contract, including empty, loading, success, invalid-input, and failure states as applicable.
3. Keep visual customization in `dashboard/theme_config.json` where possible; avoid hidden magic values or duplicated settings.
4. Verify that displayed metrics match the backend response and retain their provenance. Label estimated, simulated, and unavailable values accurately.
5. Review keyboard use, readable contrast, layout at the expected viewport, and whether the user can understand what action happened.

**Gate C:** backend and UI owners demonstrate the same agreed scenario end to end. Each owner signs off on their area and documents any remaining limitations.

### Stage D — integration and verification

**Lead:** you. **Owners:** Janet and Santosh fix issues in their areas.

1. Integrate only reviewed changes. Resolve shared-file conflicts together and re-check all affected behavior.
2. Run the checks from the repository root (`version 1/`):

   ```powershell
   python -m pytest tests/
   python scripts/run_smoke_test.py
   python scripts/run_adaptation_test.py
   ```

   If the environment uses the project virtual environment, replace `python` with `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux.

3. Launch the app with `python run_sage_edge.py --no-browser` and verify the health endpoint and the changed UI flow. For hardware-specific claims, record which machine was used; do not present simulated or estimated measurements as direct hardware measurements.
4. Capture command, pass/fail result, platform, and relevant run IDs in the handoff. Fix failures before calling the work complete; if a failure predates the change, document it and show the comparison.

**Gate D:** acceptance criteria pass, results are reproducible enough for another teammate to follow, no unexplained regressions remain, and docs match the shipped behavior.

### Stage E — release and handoff

1. Update `docs/HANDOFF.md` with the candidate/run details and verified commands. Update `README.md` or the relevant guide if user steps changed.
2. Use a specific commit message and push the reviewed commit to the shared Sage repository. The lead confirms the remote branch contains the intended files.
3. Send Janet and Santosh a concise handoff: what changed, where it lives, how to run it, evidence, and any next action.

## 4. AI agent task brief

Copy this brief for each agent and fill in every bracketed field before starting:

> **Task:** [one concrete outcome]  
> **Human owner:** [Janet / Santosh / project lead]  
> **Allowed files:** [explicit paths]  
> **Do not change:** [shared interfaces, baselines, unrelated files]  
> **Acceptance criteria:** [observable behavior and numeric target, if agreed]  
> **Evidence required:** [commands, outputs, screenshots, metrics, run IDs]  
> **Context to read first:** [relevant docs and modules]
>
> Inspect the current code before editing. Propose a short file plan, then make only the scoped change. Preserve existing public behavior unless the task explicitly changes it. Do not claim a test or metric passed unless you ran it and can show the result. Keep the frozen test split for final evaluation rather than tuning. At completion, report files changed, design decisions, exact verification commands and outcomes, risks or limitations, and any follow-up needed. Do not commit or push unless the human owner explicitly assigned that step.

### Suggested independent agent assignments

- **Agent 1 — model experiment:** Janet owns the task; agent investigates one accuracy hypothesis and produces a candidate plus reproducible evidence. It must not change UI files.
- **Agent 2 — UI implementation:** Santosh owns the task; agent implements one agreed UI flow against a supplied API contract. It must not change model artifacts or training behavior.
- **Agent 3 — reviewer:** project lead owns the task; agent reviews the diff for data leakage, interface mismatches, missing states, regressions, and unsupported claims. It reports findings without editing the same files as implementers.

Parallelize only Agent 1 and Agent 2 when their file sets and contracts are independent. Run the reviewer after the implementation diff exists. The project lead integrates changes and owns final acceptance.

## 5. Accuracy and evidence rules

- Keep the split, labels, and candidate baseline versioned and identifiable. Record seeds and dependency/runtime versions for model comparisons.
- Select models with validation evidence. Use the holdout test result for final reporting, not repeated candidate tuning.
- Report a metric with its unit, source, dataset split, run ID, and provenance. Distinguish measured, estimated, simulated, and unavailable data.
- Compare accuracy together with latency, memory, and energy claims. A higher accuracy result does not pass if it breaks an agreed hard constraint.
- Show the full comparison, including regressions and unsuccessful candidates. Do not hide or overwrite prior experiment records.
- Treat an accuracy gain as unproven if the split changed, the evaluation path differs, or the candidate cannot be loaded through the production inference path.

## 6. Completion checklist

- [ ] Scope, owners, allowed files, and acceptance criteria are recorded.
- [ ] New files have a clear purpose and are linked from the relevant docs or code entry point.
- [ ] Janet's candidate evidence includes validation, final holdout result, resource metrics, run ID, and baseline comparison.
- [ ] Santosh's UI work uses the agreed contract and covers relevant user states.
- [ ] Required tests and app-level checks have actual recorded outcomes.
- [ ] Documentation and handoff reflect the code that was shipped.
- [ ] Project lead reviewed the final diff and confirmed the shared GitHub branch.
