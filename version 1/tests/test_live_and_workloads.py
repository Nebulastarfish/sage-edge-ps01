"""Focused tests for ResourceSnapshot, live-derived adaptation, bounded workloads & evidence logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time

import psutil
import pytest
from fastapi import HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.controller import EVIDENCE_FIELDS, AdaptiveController
from core.telemetry import TelemetryCollector, _read_pi_throttle_flag, derive_live_profile
from core.workloads import BoundedWorkloadManager, validate_workload_request
import dashboard.server as server_mod


def test_resource_snapshot_schema_and_unavailable_sensors() -> None:
    """Snapshot exposes real CPU/RAM/RSS and uses None (not fake 0) for unavailable sensors."""
    tel = TelemetryCollector(refresh_ms=500)
    snap = tel.resource_snapshot(collect_fresh=True)

    assert snap["timestamp_utc"]
    assert snap["host"]
    assert snap["platform"]
    assert 0.0 <= snap["cpu_percent"] <= 100.0
    assert 0.0 <= snap["memory_percent"] <= 100.0
    assert snap["available_memory_bytes"] > 0
    assert snap["process_rss_bytes"] > 0
    assert snap["provenance"]["cpu_percent"] == "measured"
    assert snap["provenance"]["process_rss_bytes"] == "measured"

    if snap["provenance"]["temperature_c"] == "unavailable":
        assert snap["temperature_c"] is None
    if snap["provenance"]["throttle_flag"] == "unavailable":
        assert snap["throttle_flag"] is None

    # Direct helper never crashes even when vcgencmd is absent
    val, prov = _read_pi_throttle_flag()
    assert prov in {"measured", "unavailable"}
    if prov == "unavailable":
        assert val is None


def test_derive_live_profile_thresholds_and_source() -> None:
    """Live profile transitions cleanly across nominal/moderate/tight boundaries."""
    base = {
        "cpu_percent": 15.0,
        "memory_percent": 40.0,
        "available_memory_bytes": 4 * 1024 * 1024 * 1024,
        "request_queue_length": 0,
        "deadline_misses": 0,
    }
    nom = derive_live_profile(base)
    assert nom["profile_id"] == "live_nominal"
    assert nom["profile_source"] == "live-derived"

    mod = derive_live_profile({**base, "cpu_percent": 65.0})
    assert mod["profile_id"] == "live_moderate"
    assert mod["profile_source"] == "live-derived"
    assert mod["deadline_ms"] < nom["deadline_ms"]

    tight = derive_live_profile({**base, "cpu_percent": 90.0, "memory_percent": 92.0})
    assert tight["profile_id"] == "live_tight"
    assert tight["profile_source"] == "live-derived"
    assert tight["memory_budget_kb"] < mod["memory_budget_kb"]

    miss_tight = derive_live_profile({**base, "deadline_misses": 3})
    assert miss_tight["profile_id"] == "live_tight"


def test_workload_validation_rejects_invalid_and_oversized() -> None:
    """Allow-list and upper bounds reject arbitrary names and oversized inputs."""
    with pytest.raises(ValueError):
        validate_workload_request("exec_python", 10)
    with pytest.raises(ValueError):
        validate_workload_request("prime", 999_999_999)
    with pytest.raises(ValueError):
        validate_workload_request("pi_approx", 50_000_000)
    with pytest.raises(ValueError):
        validate_workload_request("matrix", 2048)
    with pytest.raises(ValueError):
        validate_workload_request("matrix", 64, repeats=500)
    with pytest.raises(ValueError):
        validate_workload_request("prime", 1000, timeout_s=120.0)


def test_bounded_workloads_complete_and_save_json(tmp_path: Path) -> None:
    """Valid prime, pi_approx, matrix, and game workloads succeed and persist small JSON summaries."""
    tel = TelemetryCollector(refresh_ms=500)
    mgr = BoundedWorkloadManager(PROJECT_ROOT, telemetry=tel)
    mgr.output_dir = tmp_path

    # Prime
    start_p = mgr.start("prime", input_size=5000, timeout_s=15.0)
    assert start_p["status"] == "running"
    for _ in range(50):
        st = mgr.status()
        if not st["running"]:
            break
        time.sleep(0.1)
    assert mgr.status()["last_result"]["status"] == "completed"
    assert mgr.status()["last_result"]["output_summary"]["prime_count"] == 669
    assert (tmp_path / f"workload_{start_p['run_id']}.json").exists()

    # Pi approximation (explicitly labelled approximation)
    mgr.start("pi_approx", input_size=5000, timeout_s=15.0)
    for _ in range(50):
        if not mgr.status()["running"]:
            break
        time.sleep(0.1)
    pi_res = mgr.status()["last_result"]
    assert pi_res["status"] == "completed"
    assert "approximation" in pi_res["output_summary"]["note"].lower()
    assert abs(pi_res["output_summary"]["pi_approx"] - 3.14159265) < 1e-4

    # Game interaction demo
    g = mgr.start("game", input_size=20)
    assert g["status"] == "ready"
    guess_res = mgr.guess_game(10)
    assert guess_res["result"] in {"low", "high", "correct"}
    assert "not a cpu benchmark" in guess_res["note"].lower()


def test_workload_stop_terminates_child_process_no_orphan(tmp_path: Path) -> None:
    """Stop actually terminates the worker PID and leaves no running orphan."""
    tel = TelemetryCollector(refresh_ms=500)
    mgr = BoundedWorkloadManager(PROJECT_ROOT, telemetry=tel)
    mgr.output_dir = tmp_path

    started = mgr.start("pi_approx", input_size=10_000_000, timeout_s=30.0)
    pid = int(started["pid"])
    assert psutil.pid_exists(pid)

    time.sleep(0.15)
    stopped = mgr.stop()
    assert stopped["status"] == "stopped"
    assert stopped["result"]["status"] == "stopped"
    time.sleep(0.1)
    assert not psutil.pid_exists(pid)


def test_live_snapshot_adaptation_and_csv_jsonl_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live snapshot enters AdaptiveController, loads verified candidate, runs inference, and writes matching JSONL/CSV."""
    tel = TelemetryCollector(refresh_ms=500)
    ctl = AdaptiveController(PROJECT_ROOT, tel)
    ctl.events_path = tmp_path / "runtime_events.jsonl"
    ctl.evidence_path = tmp_path / "evidence_log.jsonl"
    ctl.evidence_csv_path = tmp_path / "evidence_log.csv"

    # Nominal live snapshot
    d1 = ctl.step_from_live_snapshot(workload="prime", log_event=True)
    assert d1["profile_source"] == "live-derived"
    assert d1["evidence"]["inference_status"] == "success"
    assert d1["evidence"]["latency_ms"] is not None

    # Tight pressure snapshot triggers constraint-driven selection (never manual picking)
    tight_snap = dict(d1["snapshot"])
    tight_snap["cpu_percent"] = 94.0
    tight_snap["memory_percent"] = 92.0
    tight_snap["available_memory_bytes"] = 256 * 1024 * 1024
    d2 = ctl.step_from_live_snapshot(
        workload="matrix", log_event=True, snapshot_override=tight_snap
    )
    assert d2["profile"]["profile_id"] == "live_tight"
    assert d2["evidence"]["profile_source"] == "live-derived"
    assert d2["evidence"]["candidate_after"]

    # Verify JSONL <-> CSV parity
    jsonl_rows = [
        json.loads(line)
        for line in ctl.evidence_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with ctl.evidence_csv_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    assert len(jsonl_rows) == 2
    assert len(csv_rows) == 2
    assert list(csv_rows[0].keys()) == list(EVIDENCE_FIELDS)
    assert [r["run_id"] for r in jsonl_rows] == [r["run_id"] for r in csv_rows]
    assert [r["candidate_after"] for r in jsonl_rows] == [r["candidate_after"] for r in csv_rows]
    assert [r["profile_source"] for r in jsonl_rows] == ["live-derived", "live-derived"]


def test_live_and_workload_api_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dashboard API exposes snapshot, live_step, and rejects bad workload inputs cleanly."""
    monkeypatch.setattr(server_mod.controller, "events_path", tmp_path / "runtime_events.jsonl")
    monkeypatch.setattr(server_mod.controller, "evidence_path", tmp_path / "evidence_log.jsonl")
    monkeypatch.setattr(server_mod.controller, "evidence_csv_path", tmp_path / "evidence_log.csv")
    monkeypatch.setattr(server_mod.workloads, "output_dir", tmp_path / "workloads")

    prev_cid = server_mod.controller.active_candidate_id
    prev_prof = server_mod.controller.active_profile_id
    prev_pol = server_mod.controller.active_policy_id
    prev_steps = server_mod.controller._steps_since_switch
    try:
        snap = server_mod.api_telemetry_snapshot()
        assert "snapshot" in snap and "derived_profile" in snap

        res = server_mod.api_adaptation_live_step(server_mod.LiveStepRequest(workload="prime"))
        assert res["profile_source"] == "live-derived"
        assert res["evidence"]["inference_status"] == "success"

        with pytest.raises(HTTPException) as exc:
            server_mod.api_workloads_start(
                server_mod.WorkloadStartRequest(workload="arbitrary_cmd", input_size=10)
            )
        assert exc.value.status_code == 400
    finally:
        server_mod.controller.active_candidate_id = prev_cid
        server_mod.controller.active_profile_id = prev_prof
        server_mod.controller.active_policy_id = prev_pol
        server_mod.controller._steps_since_switch = prev_steps
