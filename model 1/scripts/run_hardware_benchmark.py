"""Measure candidate latency and host thermal/resource context on PC or Raspberry Pi."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import forward_artifact, load_artifact
from core.registry import CandidateRegistry
from core.telemetry import TelemetryCollector, detect_host_profile


def run(candidate_ids: list[str] | None, warmup: int, runs: int) -> dict[str, object]:
    registry = CandidateRegistry(ROOT)
    available = registry.verified_candidates()
    selected = [c for c in available if candidate_ids is None or c["candidate_id"] in candidate_ids]
    if candidate_ids and {c["candidate_id"] for c in selected} != set(candidate_ids):
        raise ValueError("One or more requested candidate IDs are missing or fail registry verification")
    split = np.load(ROOT / "artifacts" / "digits_eval_split.npz")
    sample = split["x_test"][:1]
    telemetry = TelemetryCollector(refresh_ms=500)
    results: list[dict[str, object]] = []
    for candidate in selected:
        artifact = load_artifact(ROOT / candidate["artifact_path"])
        for _ in range(warmup):
            forward_artifact(artifact, sample)
        latencies: list[float] = []
        for _ in range(runs):
            started = time.perf_counter()
            forward_artifact(artifact, sample)
            latencies.append((time.perf_counter() - started) * 1000.0)
        context = telemetry.collect_once().to_dict()
        results.append({
            "candidate_id": candidate["candidate_id"],
            "precision": candidate["precision"],
            "warmup_runs": warmup,
            "measured_runs": runs,
            "batch_size": 1,
            "latency_source": "measured",
            "median_latency_ms": round(float(np.median(latencies)), 5),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 5),
            "raw_latency_ms": [round(value, 5) for value in latencies],
            "host_context": {
                "cpu_percent": context["cpu_percent"],
                "ram_available_mb": context["ram_available_mb"],
                "process_rss_mb": context["process_rss_mb"],
                "cpu_temp_c": context["cpu_temp_c"],
                "cpu_temp_provenance": context["cpu_temp_provenance"],
            },
            "energy_source": "unavailable",
        })
    return {
        "schema_version": "1.0",
        "run_id": datetime.now(timezone.utc).strftime("device_%Y%m%dT%H%M%SZ"),
        "dataset": "digits single-sample inference microbenchmark",
        "host": detect_host_profile(),
        "latency_provenance": "measured on the host named in this record",
        "energy_provenance": "unavailable until external meter log is ingested",
        "candidates": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", action="append", help="repeat to select candidates; default benchmarks all verified candidates")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 5:
        parser.error("warmup must be >= 0 and runs must be >= 5")
    result = run(args.candidate_id, args.warmup, args.runs)
    output = args.output or ROOT / "results" / "device_benchmarks" / f"{result['run_id']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"run_id": result["run_id"], "host": result["host"], "candidates": result["candidates"]}, indent=2))
    print(f"Evidence saved to {output}")


if __name__ == "__main__":
    main()
