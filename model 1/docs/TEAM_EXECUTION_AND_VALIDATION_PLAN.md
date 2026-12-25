# SAGE-EDGE — Team Execution and Validation Plan

**Purpose:** convert the AICUXORA 2027 PS-01 brief into an executable plan for a five-person team (lead + four teammates).

## 1. What the brief asks us to prove

PS-01 asks for an edge inference runtime that changes its computational cost automatically as conditions change. Its core proof is a live switch among model candidates when deadline, memory, workload, or energy budgets change, followed by monitored inference. A dashboard that only displays telemetry does not meet the brief.

The project is already a substantial prototype: it has an inference engine, candidate registry, compression and quantization paths, an adaptive controller, a priority/EDF scheduler, telemetry, dashboard, candidate artifacts, and a six-profile adaptation script. The next phase is evidence and hardening, not a broad rewrite.

## 2. Evidence status and boundaries

| Claim | Current evidence in `version 1/` | What is still needed |
|---|---|---|
| Runtime automatically selects a feasible candidate | Controller checks p95 latency, tensor memory, and energy budgets; adaptation script uses six changing profiles | Run it on the current checkout and save raw output; verify candidates really switch as budgets change |
| Compression and precision variants | Ten registered `.npz` candidates include FP32, FP16, INT8, mixed, pruning, and SVD | Confirm artifact hashes/loading; explain which methods are actually used by the runtime |
| Hardware-aware architecture search | Saved Pareto file contains five candidates | Reconcile with handoff's six-candidate statement; rerun and preserve output |
| Real-time workload handling | Priority/EDF scheduler and acceptance tests exist | Run tests and a workload burst; record deadline misses and queue behavior |
| Latency and memory | Prior Windows AMD64 benchmark run `20261222T022439Z` records median/p95 and tensor memory | Reproduce on current code, document machine/software, use Pi measurements if claiming Pi performance |
| Energy | Candidate manifest explicitly says `estimated`, using a fixed active-watt model | Keep every energy figure labeled estimated unless measured with a physical meter; avoid claims of measured energy savings |
| Accuracy | Prior `load_digits` split results; e.g. FP32 98.10% test and compact INT8 96.19% test | Treat as a small public benchmark demonstration, not a defense-domain accuracy claim; reserve test split for final comparison |
| Raspberry Pi deployment | Documentation describes Pi 4 commands and limitations | No inspected artifact proves a run on actual Pi hardware; perform and log a real ARM64 run before claiming it |

The brief permits public datasets and simulated or real hardware profiles. Be explicit that scripted profiles are simulated. Do not label them live hardware constraints. The current `load_digits` MLP proves orchestration mechanics, not sensing performance or field readiness.

## 3. One source of truth for files

Use `version 1/` as the active project root because its team build guide says all source and project docs belong there. Keep root-level files and `rasp ver 1/` as comparison/reference snapshots; do not copy changes into them during the sprint unless the lead explicitly promotes a release. Keep generated models, manifests, and benchmark outputs with the code version that produced them.

- `core/`: runtime and model behavior (controller, inference, compression, scheduler, telemetry, registry, contracts, benchmarks, architecture search).
- `scripts/`: reproducible build, smoke, adaptation, experiment registration.
- `tests/`: correctness and acceptance checks.
- `dashboard/`: UI and API; agree on response/data contract before cross-area edits.
- `artifacts/`: frozen split, manifest, and model artifacts. Never overwrite the baseline silently.
- `results/`: immutable raw runs plus derived summaries and event logs.
- `docs/`: architecture, decisions, validation results, limitations, handoff.

For each task, write: owner, exact files, expected behavior, acceptance criteria, evidence command, and dependencies. One owner edits each file set at a time. A change is done only when implementation, verification evidence, and docs agree.

## 4. Five-person ownership

| Person | Role | Owns | Main deliverable |
|---|---|---|---|
| You | Project lead / integrator / demo owner | Scope, acceptance criteria, shared contracts, integration, release evidence, final narrative | Keep the project pointed at PS-01 and approve claims only when backed by artifacts |
| Teammate 1 (Janet in current notes) | Model quality and candidate pipeline | `core/models.py`, `core/compression.py`, `scripts/train_and_build.py`, `scripts/register_experiment.py`, model artifacts | Reproducible baseline and candidate comparison; no repeated tuning on the holdout test split |
| Teammate 2 (Santosh in current notes) | Dashboard and user experience | `dashboard/index.html`, `dashboard/app.js`, `dashboard/styles.css`, `dashboard/theme_config.json` | Show active candidate, constraint change, switch reason, provenance, and failure/infeasible state clearly |
| Teammate 3 | Runtime, scheduler, and adaptation | `core/controller.py`, `core/inference_engine.py`, `core/scheduler.py`, `core/telemetry.py`, runtime-focused tests | Reliable automatic switch, verification inference, rollback, and workload behavior |
| Teammate 4 | Evaluation, hardware, and evidence | `core/benchmarks.py`, `core/arch_search.py`, `scripts/run_*`, `results/`, validation docs | Reproducible baseline/adaptive comparisons, architecture-search consistency, PC/Pi evidence and limitations |

The lead owns shared interfaces and integrates work. Teammates 1 and 3 coordinate before touching model/controller contracts; Teammates 2 and 3 agree the API payload before UI/backend integration. Teammate 4 can prepare evaluation scenarios independently but must not replace source results with manually edited values.

## 5. Build order and gates

### Gate A — freeze scope and baseline

1. Confirm PS-01 and the five-person ownership above.
2. Record current commit, Python/dependency versions, host, and hashes of the frozen split and baseline candidate.
3. Agree on acceptance outcomes before further tuning: correct candidate loads; a condition change produces a visible automatic switch when a different feasible candidate is required; infeasible conditions are reported honestly; predictions remain valid; baseline comparison is repeatable.
4. Make a one-page claim/evidence matrix and decide whether actual Raspberry Pi testing is available. If not, keep Pi behavior as unvalidated.

### Gate B — establish reproducible technical proof

1. Get a clean environment in `version 1/` and run the existing contract and acceptance tests. Save exact command and output.
2. Run smoke test, architecture search, then six-step adaptation script. Save raw output under a new run ID.
3. Inspect whether the controller changes candidate across profiles and whether it can recover after an infeasible profile. Fix behavior or revise claims based on observed results.
4. Compare adaptive against static FP32, fixed compression, and fixed precision under the exact same profile sequence. Keep accuracy, latency, memory, deadline misses, switches, and energy provenance side by side.

### Gate C — close the highest-risk gaps

1. Reconcile architecture-search count and output; current saved Pareto artifact says 5 evaluated, while handoff says 6.
2. Verify all candidate files and manifest checksums; establish a clean rebuild path from the frozen split.
3. Check that profile constraints and measured runtime metrics are not mixed silently. Explain when a decision uses benchmark p95 versus live latency.
4. Validate energy arithmetic and labels. Estimated energy is acceptable as a model, but cannot support a measured power claim.
5. Run the same representative tests on the actual Pi 4 if available; keep PC and Pi results separate.

### Gate D — integration and demo acceptance

1. Integrate reviewed changes only; run tests, smoke, adaptation, dashboard health, and one end-to-end live scenario.
2. Verify the dashboard displays profile/budget change, selected candidate, switch reason, accuracy source, latency, memory, and energy source, plus infeasible/rollback states.
3. Demonstrate a fixed baseline failing at least one deliberately constrained profile while the adaptive runtime selects a feasible candidate, if current measured evidence supports it.
4. Record artifacts/run IDs and have all owners explain their subsystem and limitation.

### Gate E — release and handoff

Update `docs/HANDOFF.md` with commands actually run, host, run IDs, outcomes, comparison table, known limitations, and the final commit. Make the public narrative match the code and results exactly.

## 6. Feasibility priorities

**Must prove:** automatic switching tied to changing budgets; real candidate inference after switch; comparison against static/fixed baselines; reliable fallback; reproducible output.

**Should prove:** queue/deadline behavior under a repeatable workload burst; candidate integrity; bounded reproducible architecture search; readable live monitor.

**Nice to have:** Pi-specific measured results, physical energy meter, richer dataset, additional backends. Do not let optional expansions block the core proof.

Avoid spending the remaining schedule adding many compression methods or dashboard decoration until the core adaptation experiment is repeatable. More candidates only help if they create distinct feasible tradeoffs and are actually selectable.

## 7. Daily human orchestration

- Start with a 10-minute sync: each owner states yesterday's artifact, today's concrete output, blocker, and files touched.
- Maintain one shared task board with `Ready → Doing → Review → Verified`; every task names one owner and acceptance evidence.
- Each owner posts a short update with branch/commit, changed files, exact command, result, and next dependency.
- Integrate at fixed checkpoints, not while two people are editing the same interface. The lead resolves contract questions before parallel implementation.
- Review failures and negative results in the open; record them as useful evidence instead of hiding them.
- End each day with a runnable main branch and a new handoff note for unfinished work.

## 8. Demo story

1. Introduce PS-01: a sensing node faces shifting compute, memory, deadline, and energy budgets.
2. Show the fixed FP32 candidate and its profile constraints.
3. Trigger a memory or deadline profile; show the runtime filtering candidates, selecting a different verified artifact, and running inference.
4. Trigger recovery; show the runtime returns to a higher-quality candidate without manual retuning.
5. Show the same profile sequence against fixed baselines and explain all metrics, including estimated energy and simulated budgets.
6. Show the infeasible case and safe/reporting behavior; say clearly what is not satisfied.

## 9. Current blockers to clear before strong claims

- Local test run could not be reproduced during this review: `version 1/.venv` is absent; system Python does not have `pytest`. Set up the documented environment before treating the prior `13/13` claim as current.
- Prior handoff's acceptance count (`13/13`) does not match the two visible test modules' likely collected count; capture actual current output.
- Architecture search artifact reports five candidates, but handoff says six.
- Search Pareto and other run artifacts include absolute Windows paths and PC estimated energy; test path portability and do not conflate these with Pi results.
- Current root README describes an initial scaffold, while `version 1/README.md` describes a mature prototype. Keep the chosen source of truth and status consistent in the final submission.
- Prior adaptive comparison shows one switch across six profiles; inspect per-step candidate IDs and feasibility before claiming broad adaptation coverage.

## 10. Completion checklist

- [ ] One active project root and one versioned baseline are named.
- [ ] Each of five people has a single accountable deliverable and bounded file scope.
- [ ] Current test, smoke, architecture search, and adaptation commands ran successfully or failures are documented.
- [ ] Candidate checksums/loadability pass; all switches execute real inference.
- [ ] Same profiles and workload used for adaptive and fixed baselines.
- [ ] Every metric has units, source, host, run ID, and provenance.
- [ ] Architecture count and run artifacts agree with handoff.
- [ ] PC and Pi claims are separated; Pi is claimed only after real device validation.
- [ ] Dashboard tells the adaptation story, including infeasible and failure states.
- [ ] Final docs and demo claims match the evidence.
