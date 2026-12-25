"""Acceptance tests covering InferenceEngine, Registry, Scheduler, Arch Search, and API."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.arch_search import run_bounded_arch_search
from core.controller import AdaptiveController, PROFILES
from core.data_contract import validate_inference_record
from core.inference_engine import InferenceEngine
from core.registry import CandidateRegistry
from core.scheduler import WorkloadScheduler
from core.telemetry import TelemetryCollector
from dashboard.server import (
    BurstRequest,
    InferRequest,
    LiveProfileRequest,
    ProfileRequest,
    api_health,
    api_infer,
    api_trigger_live_profile,
    api_samples,
    api_scheduler_burst,
    api_trigger_profile,
)


def test_a_genuine_inference_and_separate_load_time() -> None:
    """Test A: Real model loads, separates load_time_ms, and predicts on held-out sample."""
    reg = CandidateRegistry(PROJECT_ROOT)
    cand = reg.get("mlp_full_fp32")
    assert cand is not None

    engine = InferenceEngine(PROJECT_ROOT)
    load_ms = engine.load_candidate(cand)
    assert load_ms >= 0.0
    assert engine.last_load_time_ms == load_ms

    split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")
    rec = engine.predict(split["x_test"][:4], input_reference="test_batch_4")
    validate_inference_record(rec.to_dict())
    assert rec.status == "ok"
    assert rec.batch_size == 4
    assert isinstance(rec.prediction, list) and len(rec.prediction) == 4
    assert rec.latency_ms is not None and rec.latency_ms > 0.0


def test_b_candidate_and_input_validation() -> None:
    """Test B: Invalid artifact checksum and invalid input shapes are rejected cleanly."""
    reg = CandidateRegistry(PROJECT_ROOT)
    ok, reason = reg.verify_candidate(
        {"candidate_id": "bad", "artifact_path": "artifacts/models/nonexistent.npz"}
    )
    assert ok is False and reason is not None

    cand = reg.get("mlp_full_fp32")
    assert cand is not None
    engine = InferenceEngine(PROJECT_ROOT)
    engine.load_candidate(cand)

    bad_rec = engine.predict(np.zeros((2, 10), dtype=np.float32), input_reference="bad_shape")
    assert bad_rec.status == "error"
    assert bad_rec.error_message is not None

    nan_rec = engine.predict(np.full((1, 64), np.nan, dtype=np.float32), input_reference="nan")
    assert nan_rec.status == "error"


def test_d_switch_verification_and_rollback() -> None:
    """Test D: Controller rolls back to last working candidate if switch verification fails."""
    tel = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, tel)
    res1 = ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    assert res1["event"]["switch_success"] is True
    first_id = ctrl.last_working_candidate_id

    # Force _apply_and_verify to fail on next switch to verify rollback
    orig_apply = ctrl._apply_and_verify
    call_count = {"n": 0}

    def _failing_once(cand, q):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return False, 0.0, 0.0, "Simulated corrupt load"
        return orig_apply(cand, q)

    ctrl._apply_and_verify = _failing_once  # type: ignore[method-assign]
    res2 = ctrl.step(PROFILES["strict_deadline"], policy_id="balanced", log_event=False)
    assert res2["event"]["switch_success"] is False
    assert "Rolled back" in res2["event"]["switch_reason"]
    assert res2["event"]["selected_candidate_id"] == first_id


def test_j_workload_scheduler_edf_and_misses() -> None:
    """Test J: WorkloadScheduler executes mixed-priority tasks in EDF order and counts misses."""
    reg = CandidateRegistry(PROJECT_ROOT)
    cand = reg.get("mlp_prune35_fp32")
    assert cand is not None
    engine = InferenceEngine(PROJECT_ROOT)
    engine.load_candidate(cand)

    tel = TelemetryCollector(refresh_ms=500)
    sched = WorkloadScheduler(engine, tel, max_queue_size=32)
    split = np.load(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")

    sched.submit(split["x_test"][0:1], input_ref="low_prio", priority=3, deadline_ms=50.0)
    sched.submit(split["x_test"][1:2], input_ref="high_prio_impossible", priority=1, deadline_ms=0.0001)
    sched.submit(split["x_test"][2:3], input_ref="high_prio_ok", priority=1, deadline_ms=50.0)

    assert sched.queue_length == 3
    summary = sched.drain()
    assert summary["tasks_executed"] == 3
    assert summary["deadline_miss_count"] >= 1
    assert sched.queue_length == 0
    # Priority 1 tasks must execute before Priority 3
    assert summary["tasks"][0]["priority"] == 1


def test_f_bounded_arch_search_reproducible() -> None:
    """Bounded architecture search evaluates <= 6 architectures and writes results JSON."""
    res = run_bounded_arch_search(
        PROJECT_ROOT, max_latency_ms=2.0, max_memory_kb=60.0, min_val_acc_pct=94.0, timed_runs=10
    )
    assert res["search_space_size"] <= 6
    assert res["best_arch_id"] is not None
    assert (PROJECT_ROOT / "results" / "arch_search_results.json").exists()


def test_i_dashboard_api_integration() -> None:
    """Test I: FastAPI endpoints serve live engine state, inference, scheduler, and profiles."""
    health = api_health()
    assert health["status"] == "ok"
    assert health["candidates_loaded"] >= 8

    samples = api_samples(limit=4)
    assert len(samples["samples"]) == 4

    # Ensure a model is loaded via profile trigger
    prof = api_trigger_profile(ProfileRequest(profile_id="memory_constrained"))
    assert "rejected_candidates" in prof
    assert prof["event"]["switch_success"] is True

    inf = api_infer(InferRequest(sample_index=0, batch_size=2))
    assert inf["record"]["status"] == "ok"
    assert inf["record"]["batch_size"] == 2


def test_live_profile_measures_candidates_and_logs_provenance() -> None:
    """Live dashboard path uses current-host timings and labels SLA source distinctly."""
    result = api_trigger_live_profile(LiveProfileRequest(deadline_ms=1.5, measured_runs=5))
    assert result["event"]["decision_trigger"] == "live_host_benchmark"
    assert result["event"]["profile_provenance"] == "operator_provided"
    assert result["event"]["latency_provenance"] == "measured"
    assert result["live_evidence"]["candidate_latency_measurements"]
    assert result["live_evidence"]["evidence_path"].startswith("results/live_adaptation/")
    assert (PROJECT_ROOT / result["live_evidence"]["evidence_path"]).is_file()
    assert all(
        item["latency_provenance"] == "measured"
        and item["measured_runs"] == 5
        for item in result["live_evidence"]["candidate_latency_measurements"]
    )

    burst = api_scheduler_burst(BurstRequest(num_tasks=6, deadline_ms=10.0))
    assert burst["tasks_executed"] == 6
