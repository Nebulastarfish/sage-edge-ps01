"""Automated contract, compression math, and controller verification tests."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.compression import (
    int8_linear_forward,
    quantize_symmetric_int8,
    structured_l1_prune_mlp,
    svd_factorize_matrix,
)
from core.controller import AdaptiveController, PROFILES
from core.data_contract import (
    validate_energy_source,
    validate_manifest,
    validate_runtime_event,
)
from core.models import forward_artifact, load_artifact
from core.telemetry import TelemetryCollector


def test_int8_int32_accumulation_overflow_safety() -> None:
    """Verify int8_linear_forward avoids silent int8 @ int8 modulo-256 overflow."""
    x = np.full((2, 64), 2.0, dtype=np.float32)
    w = np.full((64, 8), 2.0, dtype=np.float32)
    b = np.zeros(8, dtype=np.float32)

    w_q, w_s, _ = quantize_symmetric_int8(w, "per_tensor")
    out = int8_linear_forward(x, w_q, w_s, b)
    expected = x @ w + b  # 64 * 4.0 = 256.0 (would wrap to 0 in naive int8 @ int8!)
    assert np.allclose(out, expected, atol=2.0)


def test_structured_l1_pruning_shrinks_shapes() -> None:
    """Verify structured L1 pruning physically slices weight matrices and biases."""
    w1 = np.random.default_rng(1).normal(size=(64, 100)).astype(np.float32)
    b1 = np.zeros(100, dtype=np.float32)
    w2 = np.random.default_rng(2).normal(size=(100, 10)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

    pw, pb = structured_l1_prune_mlp([w1, w2], [b1, b2], prune_ratio=0.40)
    assert pw[0].shape == (64, 60)
    assert pb[0].shape == (60,)
    assert pw[1].shape == (60, 10)
    assert pb[1].shape == (10,)


def test_svd_factorization_rank_and_reconstruction() -> None:
    """Verify SVD factorization produces (m, k) and (k, n) factors with low error."""
    rng = np.random.default_rng(7)
    u_true = rng.normal(size=(64, 8)).astype(np.float32)
    v_true = rng.normal(size=(8, 32)).astype(np.float32)
    w = u_true @ v_true

    u_s, vt, k = svd_factorize_matrix(w, rank=8)
    assert u_s.shape == (64, 8)
    assert vt.shape == (8, 32)
    assert k == 8
    assert np.allclose(u_s @ vt, w, atol=1e-4)


def test_manifest_and_artifact_reload_contract() -> None:
    """Verify candidate_manifest.json passes strict schema and every .npz reloads cleanly."""
    manifest_path = PROJECT_ROOT / "artifacts" / "candidate_manifest.json"
    assert manifest_path.exists(), "Run scripts/train_and_build.py before pytest"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    assert len(manifest["candidates"]) >= 8

    x_dummy = np.zeros((4, 64), dtype=np.float32)
    for cand in manifest["candidates"]:
        art = load_artifact(PROJECT_ROOT / cand["artifact_path"])
        out = forward_artifact(art, x_dummy)
        assert out.shape == (4, 10)


def test_energy_source_enum_validation() -> None:
    for valid in ("measured", "estimated", "simulated", "unavailable"):
        validate_energy_source(valid)
    with pytest.raises(ValueError):
        validate_energy_source("guessed")


def test_controller_cooldown_and_infeasible_fallback() -> None:
    """Verify infeasibility reports safely and recovery can escape fallback cooldown."""
    telemetry = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, telemetry, cooldown_steps=2, min_score_delta=0.01)

    res1 = ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    validate_runtime_event(res1["event"])
    assert res1["event"]["switch_success"] is True

    # Under infeasible profile, constraint override must trigger switch_success=False
    res_inf = ctrl.step(PROFILES["extreme_infeasible"], policy_id="balanced", log_event=False)
    validate_runtime_event(res_inf["event"])
    assert res_inf["event"]["switch_success"] is False
    assert "INFEASIBLE" in str(res_inf["event"]["error_message"])

    # Recovery after an infeasible profile must not be trapped by the cooldown
    # started while selecting the least-violating fallback.
    # Use a changed policy during recovery so the desired feasible candidate is
    # different from the least-violating emergency fallback. This proves that
    # fallback cooldown cannot prevent a valid post-recovery switch.
    res_recovery = ctrl.step(PROFILES["recovery_normal"], policy_id="accuracy_first", log_event=False)
    validate_runtime_event(res_recovery["event"])
    assert res_recovery["event"]["switch_success"] is True
    assert "recovery override after infeasible profile" in res_recovery["event"]["switch_reason"]
    assert res_recovery["event"]["selected_candidate_id"] != res_inf["event"]["selected_candidate_id"]


def test_deadline_switch_explains_accuracy_tradeoff() -> None:
    """A deadline-driven switch records p95 provenance and held-out accuracy delta."""
    telemetry = TelemetryCollector(refresh_ms=500)
    ctrl = AdaptiveController(PROJECT_ROOT, telemetry)
    ctrl.step(PROFILES["normal"], policy_id="balanced", log_event=False)
    result = ctrl.step(PROFILES["strict_deadline"], policy_id="balanced", log_event=False)
    event = result["event"]
    assert event["previous_candidate_id"] != event["selected_candidate_id"]
    assert "Deadline gate" in event["switch_reason"]
    assert "percentage points" in event["switch_reason"]
    assert event["previous_test_accuracy_pct"] > event["selected_test_accuracy_pct"]
    assert event["accuracy_delta_pp"] < 0
    assert event["latency_provenance"] == "manifest"


def test_per_layer_mixed_precision_artifact() -> None:
    """Verify PS-01 per-layer mixed-precision quantization preserves distinct layer dtypes."""
    from core.compression import convert_mlp_to_precision

    rng = np.random.default_rng(11)
    ws = [
        rng.normal(size=(64, 32)).astype(np.float32),
        rng.normal(size=(32, 16)).astype(np.float32),
        rng.normal(size=(16, 10)).astype(np.float32),
    ]
    bs = [
        np.zeros(32, dtype=np.float32),
        np.zeros(16, dtype=np.float32),
        np.zeros(10, dtype=np.float32),
    ]
    bundle = convert_mlp_to_precision(
        ws,
        bs,
        precision="mixed",
        quant_granularity="per_layer_mixed",
        layer_precisions={0: ("fp16", "none"), 1: ("int8", "per_channel"), 2: ("fp32", "none")},
    )
    assert bundle["arrays"]["w_0"].dtype == np.float16
    assert bundle["arrays"]["w_1"].dtype == np.int8
    assert bundle["arrays"]["w_2"].dtype == np.float32
    assert [m["precision"] for m in bundle["layers_meta"]] == ["fp16", "int8", "fp32"]
