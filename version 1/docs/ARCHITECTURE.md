# SAGE-EDGE Architecture & Data Flow

## System Component Diagram

```mermaid
flowchart LR
    subgraph Build["1. Build & Compression Pipeline"]
        DS["sklearn load_digits\n(Frozen Split .npz)"] --> TR["MLP Trainer\n(FP32 Reference)"]
        TR --> CMP["core/compression.py\n(L1 Prune / SVD / FP16 / INT8)"]
        CMP --> ART["artifacts/models/*.npz\n+ SHA-256"]
        ART --> BM["core/benchmarks.py\n(Reload, 40 Trials, tracemalloc)"]
        BM --> MAN["artifacts/candidate_manifest.json"]
        BM --> RAW["results/raw/*.csv\n+ summary.csv\n+ experiment_ledger.csv"]
    end

    subgraph Runtime["2. Live Telemetry & Adaptive Control"]
        TEL["core/telemetry.py\n(60-Sample Ring Buffer)"] --> CTL["core/controller.py\n(Filter -> Policy Rank -> Cooldown)"]
        MAN --> CTL
        PROF["Profile Event\n(deadline, mem, energy)"] --> CTL
        CTL --> EVT["results/runtime_events.jsonl"]
        CTL --> INF["Live .npz Forward Pass"]
        INF --> TEL
    end

    subgraph UI["3. Mission Control Dashboard (Offline-Safe)"]
        SRV["dashboard/server.py\n(FastAPI + Uvicorn)"] <--> CTL
        SRV <--> TEL
        SRV <--> BM
        WEB["index.html + styles.css + app.js\n(Canvas Sparklines + Pareto + theme_config.json)"] <--> SRV
    end
```

## Controller Algorithm (`core/controller.py`)

1. **Hard Constraint Filter:** Keep candidates where `p95_latency_ms <= deadline_ms`, `tensor_memory_kb <= memory_budget_kb`, and `energy_per_inference_mj <= energy_budget_mj`.
2. **Policy Objective Ranker:** Normalize `validation_accuracy_pct`, `median_latency_ms`, `tensor_memory_kb`, and `energy_per_inference_mj` across the manifest and score according to `balanced`, `accuracy_first`, `latency_first`, or `low_energy`.
3. **Cooldown & Hysteresis Guard:** Hold active candidate if still feasible and `steps_since_switch < cooldown_steps` or score gain `< min_score_delta`. **Immediately overridden** if the active candidate violates any new constraint.
4. **Honest Infeasible Fallback:** If 0 candidates are feasible, set `switch_success = false`, record exact violated constraints in `error_message`, and execute the minimum-violation fallback candidate.

## Provenance & Data Contract (`core/data_contract.py`)

Every metric carries explicit provenance: `measured` (OS/clock/`psutil`/`tracemalloc`), `estimated` (analytical energy formula `P_active_watts * median_latency_ms`), `simulated` (scripted profile budgets), or `unavailable` (missing hardware sensor such as CPU temp on Windows).
