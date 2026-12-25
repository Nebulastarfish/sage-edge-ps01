"""Lightweight FastAPI + Uvicorn server for SAGE-EDGE Mission Control."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

# Ensure project root is on sys.path when launched as `python dashboard/server.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from core.arch_search import run_bounded_arch_search
from core.benchmarks import (
    append_experiment_ledger,
    benchmark_candidate_artifact,
    save_manifest,
    write_raw_benchmark_csv,
    write_summary_csv,
)
from core.compression import run_precision_matrix_lab
from core.chat_assistant import AssistantError, ask_assistant, assistant_status
from core.controller import AdaptiveController, POLICIES, PROFILES
from core.models import (
    ARCHITECTURES,
    build_candidate_artifact,
    forward_artifact,
    load_artifact,
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.scheduler import WorkloadScheduler
from core.telemetry import TelemetryCollector

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
THEME_PATH = DASHBOARD_DIR / "theme_config.json"


def _load_theme() -> dict[str, Any]:
    return json.loads(THEME_PATH.read_text(encoding="utf-8"))


theme_cfg = _load_theme()
telemetry = TelemetryCollector(refresh_ms=int(theme_cfg.get("refresh_ms", 1000)))
controller = AdaptiveController(PROJECT_ROOT, telemetry)
scheduler = WorkloadScheduler(controller.engine, telemetry)
_last_controller_decision: dict[str, Any] = {}
_last_test_runs: dict[str, dict[str, Any]] = {}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    global _last_controller_decision
    telemetry.start()
    if controller.candidates and controller.active_candidate_id is None:
        try:
            _last_controller_decision = controller.step(
                PROFILES["normal"], policy_id="balanced", log_event=False,
                decision_trigger="startup",
            )
        except Exception:
            pass
    try:
        yield
    finally:
        telemetry.stop()


app = FastAPI(title="SAGE-EDGE Mission Control API", version="2.0.0", lifespan=_lifespan)


class ProfileRequest(BaseModel):
    profile_id: str
    policy_id: str | None = None


class LiveProfileRequest(BaseModel):
    deadline_ms: float = Field(default=1.5, ge=0.05, le=100.0)
    memory_budget_kb: float = Field(default=100.0, ge=0.5, le=500.0)
    energy_budget_mj: float = Field(default=12.0, ge=0.01, le=500.0)
    policy_id: str = "balanced"
    measured_runs: int = Field(default=11, ge=5, le=50)


class AssistantRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


class CustomConstraintRequest(BaseModel):
    profile_id: str = "custom"
    deadline_ms: float = Field(default=1.0, ge=0.01, le=100.0)
    memory_budget_kb: float = Field(default=40.0, ge=0.5, le=500.0)
    energy_budget_mj: float = Field(default=8.0, ge=0.01, le=500.0)
    min_val_acc_pct: float = Field(default=95.0, ge=0.0, le=100.0)
    request_queue_length: int = Field(default=2, ge=1, le=64)
    policy_id: str = "balanced"
    weights: dict[str, float] | None = None


class PolicyRequest(BaseModel):
    policy_id: str


class ThemeUpdateRequest(BaseModel):
    title: str | None = None
    subtitle: str | None = None
    badge_text: str | None = None
    refresh_ms: int | None = Field(default=None, ge=400, le=10000)
    density: str | None = None
    font_scale: float | None = Field(default=None, ge=0.8, le=1.3)
    preset: str | None = None
    palette: dict[str, str] | None = None


class MatrixLabRequest(BaseModel):
    size: int = Field(default=256, ge=32, le=1024)
    repeats: int = Field(default=20, ge=5, le=100)


class ExperimentBuildRequest(BaseModel):
    candidate_id: str
    architecture_id: str = "mlp_full"
    prune_ratio: float = Field(default=0.0, ge=0.0, le=0.8)
    svd_rank: int | None = Field(default=None, ge=0, le=128)
    precision: str = "int8"
    quant_granularity: str = "per_channel"
    fine_tune_epochs: int = Field(default=10, ge=0, le=40)


class InferRequest(BaseModel):
    sample_index: int | None = Field(default=0, ge=0, le=500)
    pixels: list[float] | None = None
    batch_size: int = Field(default=1, ge=1, le=64)
    standardize: bool = False
    compute_mode: str = "blas_fast"


class BurstRequest(BaseModel):
    num_tasks: int = Field(default=12, ge=2, le=48)
    deadline_ms: float = Field(default=5.0, ge=0.1, le=100.0)


class BenchmarkRunRequest(BaseModel):
    candidate_id: str
    warmup_runs: int = Field(default=5, ge=1, le=20)
    measured_runs: int = Field(default=30, ge=5, le=100)


class ArchSearchRequest(BaseModel):
    max_latency_ms: float = Field(default=1.5, ge=0.1, le=50.0)
    max_memory_kb: float = Field(default=55.0, ge=1.0, le=500.0)
    min_val_acc_pct: float = Field(default=95.0, ge=50.0, le=100.0)


class TestRunRequest(BaseModel):
    test_id: str


class TerminalCommandRequest(BaseModel):
    command: str


TERMINAL_COMMANDS_CATALOG: list[dict[str, str]] = [
    {"cmd": "help", "desc": "List all available benchmarking terminal commands"},
    {"cmd": "status", "desc": "Print host specs, active model, policy, profile, and live CPU/RAM"},
    {"cmd": "models", "desc": "Print compact table of all registered model candidates & metrics"},
    {"cmd": "smoke", "desc": "Run scripts/run_smoke_test.py (host + telemetry + quick MLP + Matrix Lab)"},
    {"cmd": "adapt", "desc": "Run scripts/run_adaptation_test.py (6-step PS-01 adaptation + baselines)"},
    {"cmd": "hardware", "desc": "Run scripts/run_hardware_benchmark.py on this host"},
    {"cmd": "har", "desc": "Run scripts/run_har_workload.py workload evaluation"},
    {"cmd": "nas", "desc": "Run bounded 6-architecture hardware-aware search (seed 42)"},
    {"cmd": "bench mlp_prune35_int8_channel", "desc": "Benchmark a specific candidate (warmup + 30 timed runs)"},
    {"cmd": "lab 256", "desc": "Run 7-path Matrix Ops Lab (sizes: 128, 256, 384, 512)"},
    {"cmd": "pytest", "desc": "Run the full pytest acceptance & contract test suite"},
]


ALLOWLISTED_TESTS: dict[str, dict[str, Any]] = {
    "smoke_test": {
        "test_id": "smoke_test",
        "name": "Host Smoke Test",
        "description": "Checks OS/CPU detection, psutil telemetry, quick MLP fit, and 7-path Matrix Lab.",
        "args": ["scripts/run_smoke_test.py"],
    },
    "adaptation_test": {
        "test_id": "adaptation_test",
        "name": "6-Step Adaptation & Baseline Audit",
        "description": "Runs scripted profile transitions (normal → memory → deadline → energy → infeasible → recovery) and compares baselines.",
        "args": ["scripts/run_adaptation_test.py"],
    },
    "pytest_suite": {
        "test_id": "pytest_suite",
        "name": "Full Pytest Acceptance, Workload & Evidence Suite",
        "description": "Executes inference/API, contracts, compression, scheduler, live adaptation, UCI HAR validation, and physical-energy ingestion tests.",
        "args": ["-m", "pytest", "tests/", "-v", "--tb=short"],
    },
}


def _parse_pytest_cases(output: str) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    pattern = re.compile(r"^(tests/[^\s:]+::[^\s]+)\s+(PASSED|FAILED|ERROR|SKIPPED)", re.MULTILINE)
    for m in pattern.finditer(output):
        cases.append({"name": m.group(1), "status": m.group(2)})
    return cases


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": telemetry.host_profile,
        "candidates_loaded": len(controller.candidates),
        "active_candidate_id": controller.active_candidate_id,
        "active_profile_id": controller.active_profile_id,
        "active_policy_id": controller.active_policy_id,
    }


@app.get("/api/assistant/status")
def api_assistant_status() -> dict[str, str | bool]:
    return assistant_status()


@app.post("/api/assistant")
def api_assistant(req: AssistantRequest) -> dict[str, str]:
    try:
        return ask_assistant(req.message)
    except AssistantError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/api/theme")
def api_theme() -> dict[str, Any]:
    return _load_theme()


@app.post("/api/theme")
def api_update_theme(req: ThemeUpdateRequest) -> dict[str, Any]:
    current = _load_theme()
    if req.title is not None:
        current["title"] = req.title
    if req.subtitle is not None:
        current["subtitle"] = req.subtitle
    if req.badge_text is not None:
        current["badge_text"] = req.badge_text
    if req.refresh_ms is not None:
        current["refresh_ms"] = int(req.refresh_ms)
        telemetry.refresh_ms = int(req.refresh_ms)
    if req.density in {"compact", "comfortable"}:
        current["density"] = req.density
    if req.font_scale is not None:
        current["font_scale"] = round(float(req.font_scale), 2)
    if req.preset is not None:
        current["preset"] = req.preset
    if req.palette:
        current.setdefault("palette", {}).update(req.palette)
    THEME_PATH.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


@app.get("/api/telemetry")
def api_telemetry() -> dict[str, Any]:
    return {
        "host": telemetry.host_profile,
        "latest": telemetry.latest(),
        "history": telemetry.history(),
    }


@app.get("/api/manifest")
def api_manifest() -> dict[str, Any]:
    manifest_path = ARTIFACTS_DIR / "candidate_manifest.json"
    if not manifest_path.exists():
        return {"candidates": [], "host_profile": telemetry.host_profile}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    reg_map = {c["candidate_id"]: c for c in controller.registry.all_candidates()}
    enriched = []
    for c in data.get("candidates", []):
        rc = reg_map.get(c["candidate_id"])
        item = dict(c)
        item["layers_meta"] = rc.get("layers_meta", []) if rc else []
        enriched.append(item)
    data["candidates"] = enriched
    return data


@app.get("/api/compression/report")
def api_compression_report() -> dict[str, Any]:
    candidates = controller.candidates
    baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
    if not baseline:
        return {"baseline_id": None, "rows": []}

    b_mem = float(baseline["tensor_memory_kb"])
    b_disk = float(baseline["artifact_size_kb"])
    b_mac = max(1.0, float(baseline["mac_count"]))
    b_lat = max(1e-6, float(baseline["median_latency_ms"]))
    b_peak = max(1e-6, float(baseline["peak_memory_mb"]))
    b_eng = max(1e-6, float(baseline["energy_per_inference_mj"]))

    rows = []
    for c in candidates:
        mem = float(c["tensor_memory_kb"])
        disk = float(c["artifact_size_kb"])
        mac = float(c["mac_count"])
        lat = float(c["median_latency_ms"])
        peak = float(c["peak_memory_mb"])
        eng = float(c["energy_per_inference_mj"])
        rows.append(
            {
                "candidate_id": c["candidate_id"],
                "precision": c["precision"],
                "quant_granularity": c["quant_granularity"],
                "compression_method": c["compression_method"],
                "tensor_memory_kb": mem,
                "tensor_reduction_pct": round((1.0 - mem / b_mem) * 100.0, 1),
                "compression_ratio_x": round(b_mem / max(mem, 1e-6), 2),
                "artifact_size_kb": disk,
                "disk_reduction_pct": round((1.0 - disk / b_disk) * 100.0, 1),
                "mac_count": int(mac),
                "mac_reduction_pct": round((1.0 - mac / b_mac) * 100.0, 1),
                "median_latency_ms": lat,
                "speedup_x": round(b_lat / max(lat, 1e-6), 2),
                "peak_memory_mb": peak,
                "peak_reduction_pct": round((1.0 - peak / b_peak) * 100.0, 1),
                "energy_per_inference_mj": eng,
                "energy_reduction_pct": round((1.0 - eng / b_eng) * 100.0, 1),
                "validation_accuracy_pct": float(c["validation_accuracy_pct"]),
                "test_accuracy_pct": float(c["test_accuracy_pct"]),
            }
        )
    return {"baseline_id": baseline["candidate_id"], "rows": rows}


@app.get("/api/events")
def api_events(limit: int = 80) -> dict[str, Any]:
    events_path = RESULTS_DIR / "runtime_events.jsonl"
    events: list[dict[str, Any]] = []
    if events_path.exists():
        lines = events_path.read_text(encoding="utf-8").splitlines()
        for line in lines[-max(1, min(limit, 500)) :]:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    active_cand = next(
        (c for c in controller.candidates if c["candidate_id"] == controller.active_candidate_id),
        None,
    )
    active_prof = _last_controller_decision.get("profile") or PROFILES.get(
        controller.active_profile_id, PROFILES["normal"]
    )
    matrix = controller.build_feasibility_matrix(active_prof, policy_id=controller.active_policy_id)
    return {
        "active_candidate": active_cand,
        "active_profile": active_prof,
        "active_policy_id": controller.active_policy_id,
        "policies": list(POLICIES),
        "profiles": PROFILES,
        "rejected_candidates": _last_controller_decision.get("rejected_candidates", []),
        "feasibility_matrix": matrix,
        "cooldown_state": _last_controller_decision.get("cooldown_state", {}),
        "inference_records": controller.engine.recent_records(25),
        "scheduler_history": scheduler.recent_completed(25),
        "events": list(reversed(events)),
    }


@app.get("/api/ledger")
def api_ledger() -> dict[str, Any]:
    ledger_path = RESULTS_DIR / "experiment_ledger.csv"
    if not ledger_path.exists():
        return {"rows": []}
    with ledger_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {"rows": list(reversed(rows))}


@app.get("/api/baselines")
def api_baselines(policy_id: str = "balanced") -> dict[str, Any]:
    seq_keys = [
        "normal",
        "memory_constrained",
        "strict_deadline",
        "low_energy",
        "extreme_infeasible",
        "recovery_normal",
    ]
    seq = [PROFILES[k] for k in seq_keys]
    rows = controller.evaluate_baselines(seq, policy_id=policy_id)
    return {"policy_id": policy_id, "profile_sequence": seq_keys, "rows": rows}


@app.post("/api/profile")
def api_trigger_profile(req: ProfileRequest) -> dict[str, Any]:
    global _last_controller_decision
    if req.profile_id not in PROFILES:
        raise HTTPException(status_code=400, detail=f"Unknown profile_id: {req.profile_id}")
    _last_controller_decision = controller.step(
        PROFILES[req.profile_id], policy_id=req.policy_id, log_event=True
    )
    return _last_controller_decision


@app.post("/api/profile/live")
def api_trigger_live_profile(req: LiveProfileRequest) -> dict[str, Any]:
    """Measure current-host candidate latency, then select against the supplied SLA."""
    global _last_controller_decision
    if req.policy_id not in POLICIES:
        raise HTTPException(status_code=400, detail=f"Unknown policy_id: {req.policy_id}")
    telemetry_before = telemetry.collect_once().to_dict()
    try:
        latency_measurements = controller.measure_candidate_latencies(
            warmup_runs=3, measured_runs=req.measured_runs
        )
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=f"Live candidate measurement failed: {exc}") from None
    telemetry_after = telemetry.collect_once().to_dict()
    profile = {
        "profile_id": "live_host_observed",
        "label": "Live host measured inference",
        "deadline_ms": req.deadline_ms,
        "memory_budget_kb": req.memory_budget_kb,
        "energy_budget_mj": req.energy_budget_mj,
        "request_queue_length": telemetry_after["request_queue_length"],
        "provenance": "operator_provided",
        "constraint_note": "SLA and budgets supplied by operator; current-host per-candidate latency freshly measured.",
    }
    _last_controller_decision = controller.step(
        profile,
        policy_id=req.policy_id,
        log_event=True,
        decision_trigger="live_host_benchmark",
        latency_provenance="measured",
    )
    live_run_id = datetime.now(timezone.utc).strftime("live_%Y%m%dT%H%M%S%fZ")
    evidence_path = RESULTS_DIR / "live_adaptation" / f"{live_run_id}.json"
    live_evidence = {
        "schema_version": "1.0",
        "run_id": live_run_id,
        "host": telemetry.host_profile,
        "telemetry_before": telemetry_before,
        "telemetry_after": telemetry_after,
        "candidate_latency_measurements": latency_measurements,
        "energy_source": "estimated_or_unavailable; live endpoint does not claim physical measurement",
        "decision": _last_controller_decision["event"],
    }
    try:
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text(json.dumps(live_evidence, indent=2), encoding="utf-8")
        live_evidence["evidence_path"] = str(evidence_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except OSError as exc:
        live_evidence["evidence_save_error"] = str(exc)
    _last_controller_decision["live_evidence"] = live_evidence
    return _last_controller_decision


@app.post("/api/evaluate_constraints")
def api_evaluate_constraints(req: CustomConstraintRequest) -> dict[str, Any]:
    """Non-mutating what-if constraint evaluator for live sliders."""
    prof = {
        "profile_id": req.profile_id,
        "label": "Custom Constraints",
        "deadline_ms": req.deadline_ms,
        "memory_budget_kb": req.memory_budget_kb,
        "energy_budget_mj": req.energy_budget_mj,
        "request_queue_length": req.request_queue_length,
        "provenance": "simulated",
    }
    matrix = controller.build_feasibility_matrix(
        prof,
        policy_id=req.policy_id,
        custom_weights=req.weights,
        min_val_acc_pct=req.min_val_acc_pct,
    )
    recommended = next((r["candidate_id"] for r in matrix if r["feasible"]), None)
    return {
        "profile": prof,
        "recommended_candidate_id": recommended,
        "feasible_count": sum(1 for r in matrix if r["feasible"]),
        "total_candidates": len(matrix),
        "matrix": matrix,
    }


@app.post("/api/profile/custom")
def api_apply_custom_profile(req: CustomConstraintRequest) -> dict[str, Any]:
    """Apply user-tuned constraints directly to the live AdaptiveController."""
    global _last_controller_decision
    prof = {
        "profile_id": "custom_live",
        "label": "Custom Live Constraints",
        "deadline_ms": req.deadline_ms,
        "memory_budget_kb": req.memory_budget_kb,
        "energy_budget_mj": req.energy_budget_mj,
        "request_queue_length": req.request_queue_length,
        "provenance": "operator_provided",
    }
    _last_controller_decision = controller.step(
        prof,
        policy_id=req.policy_id,
        log_event=True,
        custom_weights=req.weights,
        min_val_acc_pct=req.min_val_acc_pct,
        decision_trigger="operator_custom_profile",
    )
    return _last_controller_decision


@app.post("/api/policy")
def api_set_policy(req: PolicyRequest) -> dict[str, Any]:
    global _last_controller_decision
    if req.policy_id not in POLICIES:
        raise HTTPException(status_code=400, detail=f"Unknown policy_id: {req.policy_id}")
    prof = _last_controller_decision.get("profile") or PROFILES.get(
        controller.active_profile_id, PROFILES["normal"]
    )
    _last_controller_decision = controller.step(prof, policy_id=req.policy_id, log_event=True)
    return _last_controller_decision


@app.post("/api/adaptation/run")
def api_run_adaptation_sequence() -> dict[str, Any]:
    global _last_controller_decision
    seq_keys = [
        "normal",
        "memory_constrained",
        "strict_deadline",
        "low_energy",
        "extreme_infeasible",
        "recovery_normal",
    ]
    steps = []
    for k in seq_keys:
        dec = controller.step(
            PROFILES[k], policy_id=controller.active_policy_id, log_event=True,
            decision_trigger="scripted_scenario",
        )
        _last_controller_decision = dec
        steps.append(dec)
    return {"steps": steps}


@app.get("/api/samples")
def api_samples(limit: int = 16) -> dict[str, Any]:
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    mean = split.get("scaler_mean")
    scale = split.get("scaler_scale")
    n = min(limit, len(split["x_test"]))
    samples = []
    for idx in range(n):
        vec = split["x_test"][idx].astype(np.float32)
        if mean is not None and scale is not None:
            raw_vec = np.clip(vec * scale + mean, 0.0, 16.0)
        else:
            raw_vec = vec
        samples.append(
            {
                "index": idx,
                "true_label": int(split["y_test"][idx]),
                "features": [round(float(v), 4) for v in vec],
                "raw_grid_8x8": [[round(float(raw_vec[r * 8 + c]), 2) for c in range(8)] for r in range(8)],
                "raw_pixels": [round(float(v), 2) for v in raw_vec],
            }
        )
    return {"samples": samples}


@app.post("/api/infer")
def api_infer(req: InferRequest) -> dict[str, Any]:
    mode = req.compute_mode if req.compute_mode in {"blas_fast", "strict_low_prec"} else "blas_fast"
    if req.pixels is not None:
        arr = np.asarray(req.pixels, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        x_in = np.repeat(arr, req.batch_size, axis=0)
        ref = "custom_drawn_8x8"
        std = req.standardize
    else:
        split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
        idx = (req.sample_index or 0) % len(split["x_test"])
        row = split["x_test"][idx : idx + 1]
        x_in = np.repeat(row, req.batch_size, axis=0)
        ref = f"test_sample_{idx}_label_{int(split['y_test'][idx])}"
        std = False

    detail = controller.engine.predict_detailed(
        x_in, input_reference=ref, standardize=std, compute_mode=mode
    )
    return {
        "record": detail["record"].to_dict(),
        "input_stats": detail["input_stats"],
        "all_probs": detail["all_probs"],
        "top2_margin": detail["top2_margin"],
        "logits": detail.get("logits"),
        "compute_mode": detail["compute_mode"],
        "load_time_ms": detail.get("load_time_ms"),
        "active_candidate": controller.engine.active_candidate,
        "recent": controller.engine.recent_records(20),
    }


@app.post("/api/scheduler/burst")
def api_scheduler_burst(req: BurstRequest) -> dict[str, Any]:
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    for i in range(req.num_tasks):
        idx = i % len(split["x_test"])
        prio = 1 if i % 3 == 0 else (2 if i % 3 == 1 else 3)
        dl = req.deadline_ms * (0.6 if prio == 1 else 1.5)
        scheduler.submit(
            payload=split["x_test"][idx : idx + 1],
            input_ref=f"burst_{i}_prio{prio}",
            priority=prio,
            deadline_ms=dl,
        )
    return scheduler.drain(standardize=False)


@app.post("/api/benchmark/run")
def api_benchmark_run(req: BenchmarkRunRequest) -> dict[str, Any]:
    cand = controller.registry.get(req.candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail=f"Candidate {req.candidate_id!r} not found")
    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rec, raw_rows, _ = benchmark_candidate_artifact(
        candidate_meta=cand,
        artifact_path=PROJECT_ROOT / cand["artifact_path"],
        x_val=split["x_val"],
        y_val=split["y_val"],
        x_test=split["x_test"],
        y_test=split["y_test"],
        ref_val_logits=None,
        fp32_baseline_tensor_kb=float(cand["tensor_memory_kb"]),
        benchmark_run_id=run_id,
        warmup_runs=req.warmup_runs,
        timed_runs=req.measured_runs,
    )
    return {"candidate": rec.to_dict(), "trials": raw_rows[:25]}


@app.post("/api/arch_search/run")
def api_arch_search(req: ArchSearchRequest) -> dict[str, Any]:
    return run_bounded_arch_search(
        PROJECT_ROOT,
        max_latency_ms=req.max_latency_ms,
        max_memory_kb=req.max_memory_kb,
        min_val_acc_pct=req.min_val_acc_pct,
    )


@app.get("/api/tests/list")
def api_tests_list() -> dict[str, Any]:
    items = []
    for tid, meta in ALLOWLISTED_TESTS.items():
        items.append({**meta, "last_run": _last_test_runs.get(tid)})
    return {"tests": items}


@app.get("/api/terminal/commands")
def api_terminal_commands() -> dict[str, Any]:
    return {"commands": TERMINAL_COMMANDS_CATALOG}


@app.post("/api/terminal/run")
def api_terminal_run(req: TerminalCommandRequest) -> dict[str, Any]:
    """Execute safe, allowlisted benchmarking & diagnostic commands in the web terminal."""
    raw = req.command.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Command cannot be empty")
    parts = raw.split()
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""
    t0 = time.perf_counter()
    ts = datetime.now(timezone.utc).isoformat()

    def _finish(status: str, exit_code: int, output: str) -> dict[str, Any]:
        return {
            "command": raw,
            "status": status,
            "exit_code": exit_code,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "output": output.strip(),
            "timestamp": ts,
        }

    if cmd == "help":
        lines = ["SAGE-EDGE Benchmarking Terminal — Available Commands", "-" * 58]
        for item in TERMINAL_COMMANDS_CATALOG:
            lines.append(f"  {item['cmd']:32s}  {item['desc']}")
        return _finish("OK", 0, "\n".join(lines))

    if cmd == "status":
        h = telemetry.host_profile
        lat = telemetry.latest()
        lines = [
            f"Host       : {h['target_label']} | {h['logical_cores']} cores | {h['total_ram_mb']} MB RAM",
            f"Python     : {h['python_version']} | Pi4 FP16 Warn: {h['fp16_native_alu_warning']}",
            f"Live CPU   : {lat['cpu_percent']}% | RAM Used: {lat['ram_used_mb']} MB ({lat['ram_percent']}%)",
            f"Process RSS: {lat['process_rss_mb']} MB | Threads: {lat['thread_count']} | Temp: {lat['cpu_temp_c']}",
            f"Active Mod : {controller.active_candidate_id} | Profile: {controller.active_profile_id} | Policy: {controller.active_policy_id}",
            f"Candidates : {len(controller.candidates)} verified in registry",
        ]
        return _finish("OK", 0, "\n".join(lines))

    if cmd == "models":
        lines = [
            f"{'CANDIDATE ID':28s} {'FORMAT':8s} {'VAL%':>6s} {'TEST%':>6s} {'MED ms':>8s} {'RAM KB':>8s} {'MACs':>7s} {'mJ(est)':>8s}",
            "-" * 92,
        ]
        for c in controller.candidates:
            mark = "*" if c["candidate_id"] == controller.active_candidate_id else " "
            lines.append(
                f"{mark}{c['candidate_id']:27s} {c['precision']:8s} {c['validation_accuracy_pct']:6.2f} "
                f"{c['test_accuracy_pct']:6.2f} {c['median_latency_ms']:8.4f} {c['tensor_memory_kb']:8.2f} "
                f"{c['mac_count']:7d} {c['energy_per_inference_mj']:8.3f}"
            )
        lines.append("\n(* = active runtime candidate)")
        return _finish("OK", 0, "\n".join(lines))

    if cmd == "lab":
        size = int(arg) if arg.isdigit() else 256
        res = run_precision_matrix_lab(size=size, repeats=20)
        lines = [
            f"7-Path Matrix Ops Lab | shape={res['matrix_shape']} | batch={res['batch_size']} | repeats={res['repeats']}",
            f"{'MODE':30s} {'RAM KB':>8s} {'RATIO':>6s} {'MED ms':>8s} {'p95 ms':>8s} {'MAE':>10s} {'COSINE':>8s}",
            "-" * 88,
        ]
        for r in res["results"]:
            lines.append(
                f"{r['label']:30s} {r['weight_ram_kb']:8.2f} {r['ratio_vs_fp32']:5.2f}x "
                f"{r['median_ms']:8.4f} {r['p95_ms']:8.4f} {r['mae_vs_fp32']:10.6f} {r['cosine_sim_vs_fp32']:8.5f}"
            )
        return _finish("OK", 0, "\n".join(lines))

    if cmd == "bench":
        cid = arg or (controller.active_candidate_id or "mlp_full_fp32")
        cand = controller.registry.get(cid)
        if not cand:
            return _finish("ERROR", 1, f"Unknown candidate_id: {cid}\nRun 'models' to list valid candidates.")
        res = api_benchmark_run(BenchmarkRunRequest(candidate_id=cid, warmup_runs=5, measured_runs=30))
        c = res["candidate"]
        out = (
            f"Controlled Benchmark: {c['candidate_id']} (run_id={c['benchmark_run_id']})\n"
            f"  Format / Method : {c['precision']} ({c['quant_granularity']}) | {c['compression_method']}\n"
            f"  Val / Test Acc  : {c['validation_accuracy_pct']}% / {c['test_accuracy_pct']}%\n"
            f"  Median / p95    : {c['median_latency_ms']} ms / {c['p95_latency_ms']} ms\n"
            f"  Peak Alloc      : {c['peak_memory_mb']} MB | Tensor RAM: {c['tensor_memory_kb']} KB\n"
            f"  Est. Energy     : {c['energy_per_inference_mj']} mJ ({c['energy_source']})"
        )
        return _finish("OK", 0, out)

    if cmd == "nas":
        res = run_bounded_arch_search(PROJECT_ROOT, max_latency_ms=1.5, max_memory_kb=55.0, min_val_acc_pct=95.0)
        lines = [
            f"Bounded Architecture Search (seed={res['seed']}, space={res['search_space_size']})",
            f"Best Feasible: {res['best_arch_id']}",
            f"{'ARCH ID':20s} {'VAL%':>6s} {'p95 ms':>8s} {'RAM KB':>8s} {'FEAS':>5s} {'SCORE / REASON'}",
            "-" * 76,
        ]
        for r in res["results"]:
            tail = str(r["objective_score"]) if r["feasible"] else ", ".join(r["reject_reasons"])
            lines.append(
                f"{r['arch_id']:20s} {r['validation_accuracy_pct']:6.2f} {r['p95_latency_ms']:8.4f} "
                f"{r['tensor_memory_kb']:8.2f} {'YES' if r['feasible'] else 'NO':>5s} {tail}"
            )
        return _finish("OK", 0, "\n".join(lines))

    script_map = {
        "smoke": [sys.executable, "scripts/run_smoke_test.py"],
        "adapt": [sys.executable, "scripts/run_adaptation_test.py"],
        "hardware": [sys.executable, "scripts/run_hardware_benchmark.py"],
        "har": [sys.executable, "scripts/run_har_workload.py"],
        "pytest": [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
    }
    if cmd in script_map:
        proc = subprocess.run(
            script_map[cmd],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        combined = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
        return _finish("PASS" if proc.returncode == 0 else "FAIL", int(proc.returncode), combined)

    return _finish("ERROR", 127, f"Unknown command: '{cmd}'. Type 'help' to see available commands.")


@app.post("/api/tests/run")
def api_tests_run(req: TestRunRequest) -> dict[str, Any]:
    if req.test_id not in ALLOWLISTED_TESTS:
        raise HTTPException(status_code=400, detail=f"Unknown test_id: {req.test_id}")
    meta = ALLOWLISTED_TESTS[req.test_id]
    cmd = [sys.executable, *meta["args"]]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    combined = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
    cases = _parse_pytest_cases(combined) if req.test_id == "pytest_suite" else []

    result = {
        "test_id": req.test_id,
        "name": meta["name"],
        "command": " ".join(cmd),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "exit_code": int(proc.returncode),
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "duration_ms": duration_ms,
        "parsed_cases": cases,
        "output": combined.strip(),
    }
    _last_test_runs[req.test_id] = result
    return result


@app.post("/api/reset")
def api_reset() -> dict[str, Any]:
    global _last_controller_decision
    events_path = RESULTS_DIR / "runtime_events.jsonl"
    if events_path.exists():
        events_path.unlink()
    controller.active_candidate_id = None
    controller._steps_since_switch = 999
    if controller.candidates:
        _last_controller_decision = controller.step(
            PROFILES["normal"], policy_id="balanced", log_event=True
        )
    return {"status": "reset_ok"}


@app.post("/api/lab/matrix")
def api_matrix_lab(req: MatrixLabRequest) -> dict[str, Any]:
    return run_precision_matrix_lab(size=req.size, repeats=req.repeats)


@app.post("/api/experiments/build")
def api_build_experiment(req: ExperimentBuildRequest) -> dict[str, Any]:
    cid = req.candidate_id.strip().lower().replace(" ", "_")
    if not cid:
        raise HTTPException(status_code=400, detail="candidate_id cannot be empty")
    if req.architecture_id not in ARCHITECTURES:
        raise HTTPException(status_code=400, detail=f"Unknown architecture_id: {req.architecture_id}")
    if any(c["candidate_id"] == cid for c in controller.candidates):
        raise HTTPException(status_code=409, detail=f"Candidate {cid!r} already exists")

    split = prepare_frozen_digits_split(ARTIFACTS_DIR / "digits_eval_split.npz")
    base_w, base_b = train_mlp_fp32(
        split["x_train"],
        split["y_train"],
        hidden_layers=ARCHITECTURES[req.architecture_id],
    )

    manifest_data = api_manifest()
    candidates = list(manifest_data.get("candidates", []))
    baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
    base_tensor_kb = float(baseline["tensor_memory_kb"]) if baseline else 100.0
    ref_logits = (
        forward_artifact(load_artifact(PROJECT_ROOT / baseline["artifact_path"]), split["x_val"])
        if baseline
        else None
    )

    gran = req.quant_granularity if req.precision in {"int8", "mixed"} else "none"
    layer_precs = None
    if req.precision == "mixed":
        gran = "per_layer_mixed"
        layer_precs = {
            0: ("fp16", "none"),
            1: ("int8", "per_channel"),
            2: ("fp32", "none"),
        }
    svd_k = req.svd_rank if (req.svd_rank and req.svd_rank > 0) else None
    parts = []
    if req.prune_ratio > 0:
        parts.append(f"structured_l1_prune_{int(round(req.prune_ratio * 100))}")
    if svd_k:
        parts.append(f"low_rank_svd_k{svd_k}")
    if req.precision == "mixed":
        parts.append("per_layer_mixed_quant")
    comp_method = "+".join(parts) if parts else "none"
    comp_level = "custom" if parts or req.precision != "fp32" else "baseline"

    rel_artifact = f"artifacts/models/{cid}.npz"
    abs_artifact = PROJECT_ROOT / rel_artifact
    built = build_candidate_artifact(
        base_weights=base_w,
        base_biases=base_b,
        architecture_id=req.architecture_id,
        prune_ratio=req.prune_ratio,
        precision=req.precision,
        quant_granularity=gran,
        svd_rank=svd_k,
        fine_tune_epochs=req.fine_tune_epochs,
        x_train=split["x_train"],
        y_train=split["y_train"],
        artifact_path=abs_artifact,
        compression_method=comp_method,
        layer_precisions=layer_precs,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "candidate_id": cid,
        "architecture_id": req.architecture_id,
        "compression_level": comp_level,
        "compression_method": comp_method,
        "precision": req.precision,
        "quant_granularity": gran,
        "fine_tuned": built["fine_tuned"],
        "artifact_path": rel_artifact,
        "artifact_size_kb": built["artifact_size_kb"],
        "tensor_memory_kb": built["tensor_memory_kb"],
        "mac_count": built["mac_count"],
        "sha256_short": built["sha256_short"],
        "saturation_pct": built["saturation_pct"],
    }

    record, raw_rows, _ = benchmark_candidate_artifact(
        candidate_meta=meta,
        artifact_path=abs_artifact,
        x_val=split["x_val"],
        y_val=split["y_val"],
        x_test=split["x_test"],
        y_test=split["y_test"],
        ref_val_logits=ref_logits,
        fp32_baseline_tensor_kb=base_tensor_kb,
        benchmark_run_id=run_id,
    )
    rec_dict = record.to_dict()
    write_raw_benchmark_csv(RESULTS_DIR / "raw" / f"bench_{cid}_{run_id}.csv", raw_rows)

    candidates.append(rec_dict)
    save_manifest(ARTIFACTS_DIR / "candidate_manifest.json", candidates, telemetry.host_profile)
    write_summary_csv(RESULTS_DIR / "summary.csv", candidates)
    append_experiment_ledger(
        RESULTS_DIR / "experiment_ledger.csv",
        run_id=run_id,
        record=rec_dict,
        baseline_record=baseline,
        notes="Built from Mission Control Studio",
    )
    controller.reload_manifest()
    return {"candidate": rec_dict}


@app.get("/api/download/{kind}")
def api_download(kind: str) -> FileResponse:
    mapping = {
        "manifest": ARTIFACTS_DIR / "candidate_manifest.json",
        "summary": RESULTS_DIR / "summary.csv",
        "events": RESULTS_DIR / "runtime_events.jsonl",
        "ledger": RESULTS_DIR / "experiment_ledger.csv",
    }
    if kind not in mapping:
        raise HTTPException(status_code=404, detail="Unknown download type")
    path = mapping[kind]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{path.name} not found")
    return FileResponse(path, filename=path.name)


app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SAGE-EDGE Mission Control Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
