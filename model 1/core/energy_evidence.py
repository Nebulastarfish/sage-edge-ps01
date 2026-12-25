"""Strict ingestion and integration for external physical power-meter logs."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {"elapsed_s", "voltage_v", "current_a"}


def ingest_power_csv(
    csv_path: Path,
    *,
    candidate_id: str,
    run_id: str,
    meter_name: str,
    inference_count: int,
) -> dict[str, Any]:
    """Integrate sampled V×I using trapezoids and return explicitly measured gross energy."""
    if not candidate_id.strip() or not run_id.strip() or not meter_name.strip():
        raise ValueError("candidate_id, run_id, and meter_name are required")
    if inference_count < 1:
        raise ValueError("inference_count must be >= 1")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        if not REQUIRED_COLUMNS.issubset(fields):
            raise ValueError(f"Power CSV requires columns {sorted(REQUIRED_COLUMNS)}")
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError("Power CSV needs at least two time samples")

    times: list[float] = []
    watts: list[float] = []
    temps: list[float] = []
    for idx, row in enumerate(rows, start=2):
        try:
            elapsed = float(row["elapsed_s"])
            voltage = float(row["voltage_v"])
            current = float(row["current_a"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric meter value on CSV row {idx}") from exc
        if not all(math.isfinite(value) for value in (elapsed, voltage, current)):
            raise ValueError(f"Non-finite meter value on CSV row {idx}")
        if elapsed < 0 or voltage < 0 or current < 0:
            raise ValueError(f"Negative time, voltage, or current on CSV row {idx}")
        if times and elapsed <= times[-1]:
            raise ValueError("elapsed_s values must be strictly increasing")
        times.append(elapsed)
        watts.append(voltage * current)
        raw_temp = row.get("temperature_c", "").strip()
        if raw_temp:
            temperature = float(raw_temp)
            if not math.isfinite(temperature):
                raise ValueError(f"Non-finite temperature on CSV row {idx}")
            temps.append(temperature)

    gross_j = sum(
        (watts[i - 1] + watts[i]) * 0.5 * (times[i] - times[i - 1])
        for i in range(1, len(times))
    )
    return {
        "schema_version": "1.0",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "candidate_id": candidate_id,
        "meter_name": meter_name,
        "source_file": csv_path.name,
        "sample_count": len(rows),
        "duration_s": round(times[-1] - times[0], 6),
        "mean_power_w": round(sum(watts) / len(watts), 6),
        "peak_power_w": round(max(watts), 6),
        "peak_temperature_c": round(max(temps), 3) if temps else None,
        "inference_count": inference_count,
        "gross_energy_j": round(gross_j, 8),
        "gross_energy_per_inference_mj": round(gross_j * 1000.0 / inference_count, 6),
        "energy_source": "measured",
        "measurement_scope": "gross_metered_energy; idle baseline not subtracted",
        "temperature_source": "measured" if temps else "unavailable",
    }
