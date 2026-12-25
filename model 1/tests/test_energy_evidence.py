"""Tests for meter CSV validation and measured energy evidence output."""

from pathlib import Path

import pytest

from core.energy_evidence import ingest_power_csv


def test_power_csv_integrates_measured_energy_and_temperature(tmp_path: Path) -> None:
    path = tmp_path / "meter.csv"
    path.write_text(
        "elapsed_s,voltage_v,current_a,temperature_c\n0,5,1,45\n1,5,1.5,48\n2,5,1,50\n",
        encoding="utf-8",
    )
    result = ingest_power_csv(
        path, candidate_id="candidate-a", run_id="run-1", meter_name="INA219", inference_count=100
    )
    assert result["energy_source"] == "measured"
    assert result["gross_energy_j"] == 12.5
    assert result["gross_energy_per_inference_mj"] == 125.0
    assert result["peak_temperature_c"] == 50.0
    assert result["measurement_scope"].startswith("gross_metered_energy")


@pytest.mark.parametrize(
    "contents, expected",
    [
        ("elapsed_s,voltage_v\n0,5\n1,5\n", "requires columns"),
        ("elapsed_s,voltage_v,current_a\n0,5,1\n0,5,1\n", "strictly increasing"),
    ],
)
def test_power_csv_rejects_missing_or_nonmonotonic_samples(
    tmp_path: Path, contents: str, expected: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        ingest_power_csv(path, candidate_id="c", run_id="r", meter_name="meter", inference_count=1)
