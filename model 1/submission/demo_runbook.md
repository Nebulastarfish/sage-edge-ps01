# Panel demo runbook (3 minutes)

## Preflight

1. Record commit/hash, host and software versions. Do not stage unverified claims.
2. Run `python -m pytest tests -q`; record exact pass count and warnings.
3. Start `python run_sage_edge.py --no-browser`, open the printed URL, and confirm `/api/health`.
4. Keep the optional UCI HAR demo separate unless the archive is downloaded and the actual run result is saved. Digits remains the instant UI sanity path.
5. Set a p95 deadline appropriate to the demonstration. Explain that the SLA is operator-provided.

## Sequence

- **0:00–0:25**: problem, device, workload and provenance badges.
- **0:25–0:55**: show current host (CPU/RAM/temp), candidate set, measured/manifest latency distinction.
- **0:55–1:25**: click **Measure this host & adapt**. The API measures candidates on this host and applies the stated SLA.
- **1:25–1:55**: point to event reason: prior p95 vs SLA, selected p95, held-out test accuracy metadata delta. Clarify it is dataset accuracy, not live sample truth.
- **1:55–2:20**: compare measured current-host latency with prior baseline and discuss precision/accuracy trade-off.
- **2:20–2:40**: show physical-energy record only if actual meter evidence exists; otherwise say energy is estimated/unavailable.
- **2:40–3:00**: say what is simulated, what was measured on the named host, what remains unverified, and the next Pi/meter step.

## Failure handling

If no candidate satisfies the SLA, show the explicit infeasible result. Do not loosen the deadline silently or describe the least-violating fallback as feasible. If a selected candidate fails verification, show the rollback. If live benchmark evidence fails, switch to the scripted scenario and call it simulated.
