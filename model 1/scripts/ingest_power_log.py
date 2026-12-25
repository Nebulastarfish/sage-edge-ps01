"""Validate and log an external meter CSV as measured physical-energy evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.energy_evidence import ingest_power_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--meter-name", required=True, help="meter model or logger identifier")
    parser.add_argument("--inferences", type=int, required=True, help="inference count inside the CSV capture window")
    args = parser.parse_args()
    if not args.csv_path.is_file():
        parser.error(f"CSV does not exist: {args.csv_path}")
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", args.run_id)
    evidence = ingest_power_csv(
        args.csv_path,
        candidate_id=args.candidate_id,
        run_id=args.run_id,
        meter_name=args.meter_name,
        inference_count=args.inferences,
    )
    output = ROOT / "results" / "physical_energy" / f"{safe_id}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))
    print(f"Evidence saved to {output}")


if __name__ == "__main__":
    main()
