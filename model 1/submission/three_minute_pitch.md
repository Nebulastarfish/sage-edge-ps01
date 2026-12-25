# Three-minute pitch draft

**0:00–0:30 — Problem.** Edge workloads change while hardware, deadlines and power budgets remain tight. A fixed model may miss the service deadline or spend resources that a smaller model could save. We are building an inspectable runtime that can make and verify a candidate choice.

**0:30–1:00 — System.** SAGE-Edge checks a manifest of compressed model artifacts, reads current host telemetry, measures candidate latency on the current host when asked, and applies an operator-provided deadline and budgets. It filters infeasible options, ranks the remaining candidates, runs real inference after selection, and records the reason. Scripted profiles and fresh measurements are visibly distinct.

**1:00–1:40 — Workloads.** `digits` gives us a fast deterministic sanity test. The optional UCI HAR workload uses smartphone accelerometer and gyroscope windows with 561 time/frequency features and a subject-separated test split. It is a more grounded edge-sensor benchmark, though not a defense dataset.

**1:40–2:15 — Trade-off.** Under a tighter deadline, the runtime can select a candidate with lower held-out accuracy because the higher-accuracy choice exceeds the deadline. We show the prior and selected p95 values, the SLA, the test-accuracy delta, and successful verification. If no candidate fits, the service says so.

**2:15–2:40 — Evidence.** The software suite includes workload schema, measured telemetry, meter-log validation, live selection and accuracy-explanation checks. Pi and physical-energy claims will only be added after real device and meter runs. Estimated energy remains labeled estimated.

**2:40–3:00 — Provenance and next steps.** We will publish the source, contribution ledger and AI-assistance log only after every team member confirms authorship and review. We still need organizer clarification on active-sprint/AI eligibility, repeated Pi benchmarks and calibrated meter evidence. Our goal is a reproducible engineering result, not a performance claim beyond our evidence.
