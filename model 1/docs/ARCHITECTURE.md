# Model One — Architecture

```mermaid
flowchart LR
  UI["Tactical Dashboard (7 Views)\n+ Benchmark Terminal"] <--> API["FastAPI Server\n(dashboard/server.py)"]
  API <--> CTL["AdaptiveController\n(Filter -> Rank -> Cooldown -> Rollback)"]
  API <--> ENG["InferenceEngine\n(Validated .npz)"]
  API <--> TEL["TelemetryCollector\n(psutil 60-sample buffer)"]
  CTL --> REG["CandidateRegistry\n(SHA-256 + layers_meta)"]
  API --> SCH["WorkloadScheduler\n(Priority + EDF)"]
  API --> NAS["Bounded Arch Search\n(6 MLPs, seed 42)"]
```

All components communicate in-process with strict dataclasses in `core/data_contract.py` and zero external CDN dependencies.
