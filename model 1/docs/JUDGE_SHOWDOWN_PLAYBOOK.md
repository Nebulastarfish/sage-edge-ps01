# SAGE-EDGE Judge Showdown Playbook

**Track:** AICUXORA 2027 · Defense PS-01 · Self-Adaptive, Energy-Aware Edge AI Framework  
**Purpose:** turn the existing prototype into a credible, judge-ready demonstration with a clear proof chain.  
**Evidence snapshot:** Windows 11 AMD64, Python 3.12.10; local checkout at `5fff69a` (see the release gate below before presenting this SHA as the final sprint commit).

## Executive position

SAGE-EDGE is a local edge inference runtime that uses resource and deadline budgets to choose among verified model variants, runs inference through the selected artifact, and records the decision. The strongest current demo is the measurable adaptation path, not the size of the feature list.

Observed in this checkout: the acceptance suite passed **13 tests**; the smoke script passed; the six-step adaptation script made **one automatic candidate switch** from `mlp_prune35_int8_channel` to `mlp_compact_int8_tensor` under a strict deadline, completed inference on the feasible steps, and reported the deliberately impossible profile as `INFEASIBLE`. The current adaptation output showed a cooldown hold during recovery, so describe this as one verified constrained switch plus honest infeasibility handling. Do not claim a demonstrated recovery switch from this run.

Energy values in the comparison are **estimated**, based on a fixed active-watt assumption. This run is Windows PC evidence, not Raspberry Pi evidence. Temperature was unavailable in the smoke run. The dataset is the public `load_digits` demonstration set and does not establish defense-domain accuracy.

## Official brief and scoring lens

The current official PS-01 page asks for live switching among compression, precision, and architecture variants, a monitor for accuracy, latency, memory, and energy, real-time workload/deadline handling, energy-aware allocation, and comparison against static, fixed-compression, and fixed-precision baselines. It explicitly says a dashboard without runtime behavior changes is insufficient.

| Criterion | Weight | Evidence the panel needs | SAGE-EDGE show-and-tell |
|---|---:|---|---|
| Innovation & novelty | 30% | A distinct adaptation idea and why it helps | Explain the feasibility-first controller: hard constraints first, then policy ranking, cooldown/hysteresis, post-switch inference verification, and rollback behavior. Show that the decision is driven by a changed budget and the runtime—not the operator—selects the artifact. State that the current run showed one switch; do not imply a broad novelty claim beyond what is demonstrated. |
| Technical execution & architecture | 25% | Reproducible implementation, modularity, tests, actual inference | Show the real sequence: telemetry/profile → controller → registry-verified candidate → inference engine → decision/run log. Show 13 passing tests, smoke result, exact commands, candidate ID, and raw adaptation output. Open the UI only after checking health and the same decision/run IDs. |
| Real-world feasibility & impact | 25% | Fit to constrained sensing nodes, realistic deployment, measurable trade-offs | Frame the use case as a lawful, resource-constrained sensing node that keeps useful inference running as budgets change. Show deadline/memory constraints and fixed-vs-adaptive results. Label the current Windows measurements and estimated energy. Explain Pi validation and calibrated power measurement as remaining deployment evidence if not captured. |
| UX & presentation | 20% | Clear controls, legible evidence, crisp pitch, confident Q&A | Keep one flow on screen: target/provenance, workload/profile, candidate decision, inference outcome, comparison, downloadable log. Put units and provenance beside every metric. Use a deterministic 3-minute sequence and prepare short answers to the questions below. |

## Proof chain for the live demo

1. **Identify the build.** Show the active project root (`version 1/`), commit SHA, host label, app health, and session/run ID. The checkout has both a root scaffold README and a nested active build. The root currently describes a scaffold; it is not the judge entry point unless it is updated and verified.
2. **Establish the baseline.** State the baseline candidate and show its verified registry/artifact status. Keep the same workload and input sequence for all comparisons.
3. **Change a condition.** Start a bounded workload or select a clearly labeled simulated resource profile. If the profile is simulated, say so aloud and on screen.
4. **Show automatic selection.** Display the sampled/profile budget, rejected or infeasible candidates, selected candidate, and controller reason. Do not manually select the candidate during the claimed automatic step.
5. **Prove the selected path.** Show candidate load status, a real inference result, latency, and status after the switch. A chart or dropdown alone is not proof.
6. **Show failure truthfully.** Trigger or show the infeasible case. Make the constraint violations and fallback status visible; do not call it a successful adaptation.
7. **Compare and export.** Show static FP32, fixed-compression, fixed-precision, and adaptive rows from the same scenario, then download the CSV/JSON log and match its run ID to the UI.
8. **Close with boundaries.** Separate measured, estimated, simulated, and unavailable values. State whether a real Pi was tested and whether physical energy was measured.

## Current evidence ledger

| Check | Observed result in this workspace | Judge-safe claim |
|---|---|---|
| `python -m pytest tests -q` via parent `.venv` | **PASS:** 13 passed, 1 sklearn convergence warning, 12.89s | 13 current tests passed on this checkout; disclose the benign convergence warning if asked. |
| `python scripts/run_smoke_test.py` via parent `.venv` | **PASS:** Windows 11 AMD64, Python 3.12.10; telemetry CPU/RAM/RSS present; temperature unavailable; quick MLP and matrix lab ran | Local smoke path and host telemetry were observed. These are not Pi results. |
| `python scripts/run_adaptation_test.py` via parent `.venv` | **PASS with expected infeasible row:** 6 profiles; one switch at `strict_deadline`; inference `ok=True` for feasible steps; `extreme_infeasible` reported with fallback; recovery stayed on cooldown | A constrained candidate switch and infeasibility report were observed. Avoid claiming a second recovery switch. |
| Baseline comparison emitted by adaptation script | Static FP32: 98.10% avg test, 2.2728 ms latency sum, 34.092 mJ estimated, 2 misses/4 memory violations; fixed pruned FP32: 96.83%, 2.9508 ms, 44.262 mJ estimated, 2/2; fixed full INT8: 98.10%, 2.8494 ms, 42.741 mJ estimated, 2/1; adaptive: 96.40%, 1.1896 ms, 17.844 mJ estimated, 1/1, 1 switch | The script reports lower summed latency and estimated energy for adaptive in this sequence, with lower mean accuracy and one intended infeasible violation. Say “this scripted benchmark sequence,” not general superiority. |
| Raspberry Pi / power meter | Not tested/confirmed in this evidence snapshot | Mark Pi performance NOT TESTED unless a real Pi run is captured. Energy is ESTIMATED unless calibrated physical measurement is recorded. |
| Organizer ruling on existing scaffold / AI-assisted code | Not in workspace evidence | Must obtain and preserve the organizer’s written interpretation before relying on ambiguous provenance. |

Commands were run from `version 1/` using `..\.venv\Scripts\python.exe` because the nested project has no `.venv` and system Python did not have pytest. Exact commands:

```powershell
..\.venv\Scripts\python.exe -m pytest tests -q
..\.venv\Scripts\python.exe scripts/run_smoke_test.py
..\.venv\Scripts\python.exe scripts/run_adaptation_test.py
```

The prior handoff/manifest under `version 1/` records run ID `20261222T022439Z`; the adaptation script output in this turn should be saved under a fresh run ID before final submission. The console output above is observed evidence but is not yet an attached immutable run artifact.

## Twelve-hour execution approach

Treat these as elapsed-time gates from team kickoff. If the team’s actual sprint window has already moved, preserve the order and apply the cut rules immediately.

| Time | Project handler action | Exit evidence |
|---|---|---|
| T+00:00–00:30 | Confirm the current brief, portal cutoff/time zone, repo/branch/commit, active root, environment, ownership, and baseline. Freeze a claim/evidence table. | SHA, clean-status record, owner/file map, exact current brief and cutoff source. |
| T+00:30–01:15 | Run baseline tests, smoke, inference/adaptation, inspect candidate files and hashes. Record which values are live, profiled, estimated, or unavailable. | Raw command output, candidate registry status, blocker list. |
| T+01:15–03:45 | Close only the smallest gaps in the required end-to-end path. Agree API/data contracts before cross-file work. Keep candidate artifacts immutable and use separate file ownership. | Snapshot/profile → decision → load → inference → log works once. |
| T+03:45–04:00 | Hard scope gate. If baseline inference or logging is broken, cut mini-game and optional workloads. | PASS/PARTIAL/NOT COMPLETE table updated from observed behavior. |
| T+04:00–06:00 | Integrate one bounded workload, decision reason, inference result, and log/export flow into the existing app. Verify the candidate came from the registry. | One reproducible run with matching UI, log, and run ID. |
| T+06:00–07:30 | Test normal/tight/infeasible profiles, stop behavior, stale/unavailable sensor display, and candidate load failure/fallback. Compare the same input sequence across four strategies. | Raw outputs for each scenario; no fabricated zeros or hidden failed row. |
| T+07:30–08:30 | Reconcile architecture-search candidate counts and artifact provenance; test only candidates the runtime can actually load and infer with. | Search results reconcile with manifest and runtime checks. |
| T+08:30–09:15 | Freeze feature scope; finish architecture diagram and technical PDF or ≤10-slide deck; assemble limitations and attribution. | Design artifact maps every box/claim to code and test evidence. |
| T+09:15–10:00 | Rehearse deterministic 3-minute unedited screen recording and Q&A; verify public repo and demo from a fresh browser/device. | Rehearsal checklist and capture script; no dead controls. |
| T+10:00–11:00 | Record the unedited pitch. Keep app, logs, and evidence visible; no simulated behavior narrated as live. | Playable approximately 3-minute video; matching claims. |
| T+11:00–12:00 | No feature work. Run final tests on final commit, verify docs/setup/attribution, submit all required items, and save portal receipt. | Final SHA, raw outputs, public links, portal confirmation. |

**Cut rules:** at T+4, remove extras if the proof chain is not working; at T+6, label profile-only behavior as simulated and stop claiming live adaptation; at T+9, stop coding; at T+11, freeze. A mini-game is a demo workload, not PS-01 evidence.

## Ownership and operating rhythm

Use the actual team roster (the PDF names Janith, Apurva, and Purushotam; repository notes also use other names, so reconcile this at kickoff). Assign one owner per file set and give each owner one visible artifact:

| Role | Owns | Must report each checkpoint |
|---|---|---|
| Project handler / lead | Scope, acceptance matrix, integration, rule clarification, release narrative, final portal check | Current pass/partial gaps, exact next decision, final claim approval. |
| Runtime/integration | Telemetry/profile → controller → candidate → inference | Candidate IDs, switch reason, inference status, rollback/infeasible path, exact command. |
| Workload/UI | Bounded workload controls, charts, decision/run table, downloads | Start/stop result, UI/API contract, matching run IDs, accessibility/legibility issue. |
| Model/evaluation | Candidate build, compression/precision evidence, baseline comparison, search reconciliation | Artifact/hash, validation/test split, same-sequence metrics, provenance and failures. |

Every 60–90 minutes, require this concise update: `OWNER / DONE / FILES / COMMAND / RESULT / EVIDENCE / BLOCKER / NEXT`. No file has two active editors. Do not treat an item as done until another teammate can reproduce it.

## Submission packet and final gates

1. Public GitHub repository with honest commit history, root README pointing to the tested active build, clean setup/test/run commands, known limitations, and third-party attributions.
2. System architecture diagram and one technical design PDF or a deck of at most 10 slides.
3. Reachable working demo link with a fresh-device check; identify PC/hardware simulation accurately.
4. One unedited 3-minute pitch showing real controls and the proof chain.
5. Portal receipt/status saved. The official timeline gives December 25, 2026 as registration close; verify the actual submission portal cutoff and time zone instead of inferring a cutoff hour.

Before claiming PASS, attach the exact run and commit to the requirement. Use these labels consistently: **PASS** (tested on exact run/commit), **PARTIAL** (some path works; gap listed), **NOT TESTED** (no test or hardware run), **SIMULATED**, **ESTIMATED**, **UNAVAILABLE**, **NOT COMPLETE**.

## Provenance and eligibility risk

The official rules state solution code must be authored during the active sprint; public libraries/frameworks are allowed with attribution. The existing repository contains a prior scaffold/history and the team guide flags AI-assisted-code interpretation as unclear. Passing the technical tests does not clear this eligibility risk. Preserve real history and diffs, do not rewrite timestamps, and ask the organizer for written guidance about the existing scaffold, AI-assisted work, and exact cutoff time. Do not claim older code was authored in the active sprint. Keep the submitted scope and statements consistent with the written ruling.

The prepared clarification to send is in the supplied team guide; the project handler should send it through the team’s authorized channel and preserve the reply. No message has been sent as part of this playbook.

## Three-minute pitch script and screen sequence

**0:00–0:20 — Need.** “A sensing node cannot assume compute, memory, deadlines, or energy budgets stay constant. SAGE-EDGE tests whether an edge runtime can keep inference useful as those limits change.” Show title and actual target host.

**0:20–0:45 — Mechanism.** “The controller filters candidates against latency, memory, and energy budgets, then ranks feasible choices. The selected artifact must load and run inference.” Show candidate ID, registry status, and provenance labels.

**0:45–1:15 — Workload.** Start one bounded workload/profile and monitoring. Point to time axis, units, CPU/RAM/RSS source, and run ID. Say whether this scenario uses live telemetry or a simulated profile.

**1:15–1:50 — Adapt.** Tighten the deadline. Show the automatic selection from `mlp_prune35_int8_channel` to `mlp_compact_int8_tensor`, and read the controller reason. Keep the operator’s hands off candidate selection.

**1:50–2:15 — Prove.** Show the selected candidate’s inference result and latency, then show the deliberately infeasible event and safe/reporting behavior. Do not stage a recovery switch; the current adaptation run held the compact candidate during cooldown.

**2:15–2:40 — Compare.** Show same-sequence static, fixed-compression, fixed-precision, and adaptive results, including lower adaptive average accuracy and estimated energy provenance. Download the CSV/JSON and match run ID.

**2:40–3:00 — Impact and limits.** “This run demonstrates one automatic constrained switch and reports infeasible conditions. Energy is estimated; this is a Windows result; Pi performance remains unverified unless we show a real Pi run.” Close with the deployment path and the next evidence gate.

## Judge Q&A: crisp, accurate answers

- **What is the novel part?** “The contribution we can demonstrate is a runtime decision path that filters candidates under changing budgets, verifies inference after selection, and reports infeasibility. We are careful to distinguish that engineering contribution from the underlying public model and libraries.”
- **Is energy measured?** “No. These figures are estimated from the documented active-watt assumption. We will call them measured only after a calibrated external power measurement.”
- **Did it run on a Pi?** “The evidence shown here is Windows 11 AMD64. Pi is not a demonstrated result unless we present an actual run log from the Pi.”
- **Does the switch happen automatically?** “In the captured strict-deadline scenario, yes: the runtime changed candidate without a manual candidate selection and the selected model completed inference. The current sequence showed one switch; recovery remained on cooldown.”
- **Is the accuracy representative of defense sensing?** “No. `load_digits` validates runtime mechanics and candidate trade-offs only. It is not field or defense-domain validation.”
- **What if no model meets the budget?** “The controller reports infeasibility and the fallback, with the violated constraints. We do not label that row as a successful feasible adaptation.”
- **How do you handle provenance?** “We preserve the true commit history, attribute dependencies, and are seeking the organizer’s written interpretation of the active-sprint and AI-assistance rules before representing ambiguous prior scaffold as eligible.”

## Official references checked for this playbook

- [AICUXORA official guidelines and judging rubric](https://aicuxora.incuxai.com/guidelines)
- [Official Defense problem list](https://aicuxora.incuxai.com/explore/defense/problems)
- [Official Defense PS-01 brief](https://aicuxora.incuxai.com/explore/defense/problems/PS-01)
- [Official event timeline](https://aicuxora.incuxai.com/timeline)
- [SAGE-EDGE public repository](https://github.com/Nebulastarfish/sage-edge-ps01)

