# SAGE-Edge: evidence-first adaptive inference for edge workloads

SAGE-Edge explores adaptive model selection under edge inference deadlines and resource budgets. The project contains a small digits sanity path and an optional UCI Human Activity Recognition smartphone-sensor workload. The runtime verifies candidate artifacts, measures current-host inference latency for live adaptation, selects a feasible candidate, verifies inference and logs the decision.

## Evidence status

- Automated suite: see `reports/testing_report.md` for the latest exact count and warning.
- Live adaptation: the Mission Control **Measure this host & adapt** path benchmarks each verified candidate locally and selects under an operator-provided p95 SLA. The input SLA is operator-provided; current-host timings and host telemetry are measured. This does not mean every resource budget is measured.
- Scripted profile buttons and six-step run are labeled simulated.
- Energy is estimated/unavailable until a matched external meter CSV is ingested with `scripts/ingest_power_log.py`. Meter outputs are gross energy; idle power is not subtracted.
- Raspberry Pi instructions are in `docs/HARDWARE_EVIDENCE.md`. Do not publish Pi results until they were collected on the named device.
- `load_digits` is only a fast sanity dataset. UCI HAR is a public mobile inertial-sensor benchmark, not a defense dataset.

## Quick start

```bash
python -m venv .venv
# Activate the environment using your platform's command.
python -m pip install -r requirements.txt
python -m pytest tests -q
python run_sage_edge.py --no-browser
```

For an explicit live host pass, use the Mission Control live measurement control or run `python scripts/run_hardware_benchmark.py`. For UCI HAR, run `python scripts/run_har_workload.py --download`; see `data/README.md` for attribution and dataset limitations.

## Architecture

`core/` contains contracts, candidate registry, model/inference utilities, controller, telemetry, workload loader and physical-energy evidence ingestion. `dashboard/` contains a FastAPI service and static browser UI. `scripts/` contains reproducible workload, device benchmark and ingestion entry points. `reports/` records evaluation and screening status. `submission/` contains panel material and team evidence templates.

## Reproducibility and provenance

Every public claim should cite a saved run JSON and its host/workload metadata. Do not edit the historical manifest to replace prior metrics with a device run; keep the device result as a separate record. Fill `submission/team_contributions.csv` and `submission/provenance_and_ai_assistance.md` with team-confirmed authorship/review records before publishing. Organizer eligibility interpretation is not currently verified.

## Safety and scope

This is an engineering research demonstration, not an operational defense decision system. No field performance, Pi run, physical energy result, or panel score is claimed unless supported by a real run artifact.
