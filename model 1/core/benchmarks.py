"""Repeatable benchmark runner, raw CSV logger, and baseline-vs-adaptive evaluator."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from core.compression import compute_error_metrics
from core.data_contract import CandidateRecord, validate_candidate_record
from core.models import forward_artifact, load_artifact
from core.telemetry import detect_host_profile


def estimate_active_power_watts(host_profile: dict[str, Any] | None = None) -> float:
    """Return documented active compute power estimate in Watts for energy modeling."""
    profile = host_profile or detect_host_profile()
    if profile.get("is_raspberry_pi"):
        return 4.5  # Typical Raspberry Pi 4 Model B under single/multi-core CPU load
    return 15.0  # Typical laptop/desktop CPU active package power estimate


def benchmark_candidate_artifact(
    candidate_meta: dict[str, Any],
    artifact_path: Path,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ref_val_logits: np.ndarray | None,
    fp32_baseline_tensor_kb: float,
    benchmark_run_id: str,
    warmup_runs: int = 5,
    timed_runs: int = 40,
    active_watts: float | None = None,
) -> tuple[CandidateRecord, list[dict[str, Any]], np.ndarray]:
    """Reload .npz artifact from disk, benchmark inference, and return CandidateRecord + raw trials."""
    loaded = load_artifact(artifact_path)

    # Warmup
    for _ in range(warmup_runs):
        _ = forward_artifact(loaded, x_val)

    # Timed trials + peak allocation
    trial_latencies_ms: list[float] = []
    raw_rows: list[dict[str, Any]] = []
    tracemalloc.start()
    for trial_idx in range(timed_runs):
        t0 = time.perf_counter()
        val_logits = forward_artifact(loaded, x_val)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trial_latencies_ms.append(elapsed_ms)
        raw_rows.append(
            {
                "benchmark_run_id": benchmark_run_id,
                "candidate_id": candidate_meta["candidate_id"],
                "trial_idx": trial_idx,
                "batch_size": int(x_val.shape[0]),
                "latency_ms": round(elapsed_ms, 5),
                "precision": candidate_meta["precision"],
                "compression_method": candidate_meta["compression_method"],
            }
        )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    val_preds = np.argmax(val_logits, axis=1)
    val_acc = float(np.mean(val_preds == y_val) * 100.0)

    test_logits = forward_artifact(loaded, x_test)
    test_preds = np.argmax(test_logits, axis=1)
    test_acc = float(np.mean(test_preds == y_test) * 100.0)

    if ref_val_logits is None:
        err = {"mae_vs_fp32": 0.0, "cosine_sim_vs_fp32": 1.0}
    else:
        err = compute_error_metrics(ref_val_logits, val_logits)

    lat_arr = np.array(trial_latencies_ms, dtype=np.float64)
    median_ms = round(float(np.median(lat_arr)), 4)
    p95_ms = round(float(np.percentile(lat_arr, 95)), 4)
    peak_mb = round(peak_bytes / (1024.0 * 1024.0), 4)

    watts = active_watts if active_watts is not None else estimate_active_power_watts()
    # Energy (mJ) = Power (W = J/s) * Time (ms) -> W * ms = mJ
    energy_mj = round(watts * median_ms, 4)

    tensor_kb = float(candidate_meta["tensor_memory_kb"])
    ratio = round(fp32_baseline_tensor_kb / max(tensor_kb, 1e-6), 3)

    record = CandidateRecord(
        candidate_id=candidate_meta["candidate_id"],
        architecture_id=candidate_meta["architecture_id"],
        compression_level=candidate_meta["compression_level"],
        compression_method=candidate_meta["compression_method"],
        precision=candidate_meta["precision"],
        quant_granularity=candidate_meta["quant_granularity"],
        fine_tuned=bool(candidate_meta["fine_tuned"]),
        artifact_path=str(candidate_meta["artifact_path"]).replace("\\", "/"),
        artifact_size_kb=float(candidate_meta["artifact_size_kb"]),
        tensor_memory_kb=tensor_kb,
        mac_count=int(candidate_meta["mac_count"]),
        compression_ratio_vs_fp32=ratio,
        sha256_short=candidate_meta["sha256_short"],
        validation_accuracy_pct=round(val_acc, 2),
        test_accuracy_pct=round(test_acc, 2),
        median_latency_ms=median_ms,
        p95_latency_ms=p95_ms,
        peak_memory_mb=peak_mb,
        mae_vs_fp32=float(err["mae_vs_fp32"]),
        cosine_sim_vs_fp32=float(err["cosine_sim_vs_fp32"]),
        saturation_pct=float(candidate_meta["saturation_pct"]),
        energy_per_inference_mj=energy_mj,
        energy_source="estimated",
        benchmark_run_id=benchmark_run_id,
        layers_meta=list(candidate_meta.get("layers_meta", [])),
    )
    validate_candidate_record(record.to_dict())
    return record, raw_rows, val_logits


def write_raw_benchmark_csv(raw_path: Path, rows: list[dict[str, Any]]) -> None:
    """Write immutable raw trial logs to results/raw/bench_<run_id>.csv."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(summary_path: Path, records: list[dict[str, Any]]) -> None:
    """Write computed aggregate summary CSV from candidate records."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def append_experiment_ledger(
    ledger_path: Path,
    run_id: str,
    record: dict[str, Any],
    baseline_record: dict[str, Any] | None,
    notes: str = "",
) -> None:
    """Append one compression experiment row to results/experiment_ledger.csv."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = ledger_path.exists()
    fieldnames = [
        "timestamp",
        "run_id",
        "candidate_id",
        "architecture_id",
        "compression_method",
        "precision",
        "quant_granularity",
        "fine_tuned",
        "val_acc_pct",
        "test_acc_pct",
        "delta_val_acc_pct",
        "median_latency_ms",
        "delta_latency_ms",
        "tensor_memory_kb",
        "artifact_size_kb",
        "compression_ratio_vs_fp32",
        "energy_per_inference_mj",
        "energy_source",
        "notes",
    ]
    base_acc = float(baseline_record["validation_accuracy_pct"]) if baseline_record else float(record["validation_accuracy_pct"])
    base_lat = float(baseline_record["median_latency_ms"]) if baseline_record else float(record["median_latency_ms"])

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "candidate_id": record["candidate_id"],
        "architecture_id": record["architecture_id"],
        "compression_method": record["compression_method"],
        "precision": record["precision"],
        "quant_granularity": record["quant_granularity"],
        "fine_tuned": record["fine_tuned"],
        "val_acc_pct": record["validation_accuracy_pct"],
        "test_acc_pct": record["test_accuracy_pct"],
        "delta_val_acc_pct": round(float(record["validation_accuracy_pct"]) - base_acc, 2),
        "median_latency_ms": record["median_latency_ms"],
        "delta_latency_ms": round(float(record["median_latency_ms"]) - base_lat, 4),
        "tensor_memory_kb": record["tensor_memory_kb"],
        "artifact_size_kb": record["artifact_size_kb"],
        "compression_ratio_vs_fp32": record["compression_ratio_vs_fp32"],
        "energy_per_inference_mj": record["energy_per_inference_mj"],
        "energy_source": record["energy_source"],
        "notes": notes,
    }
    with ledger_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_manifest(manifest_path: Path, candidates: list[dict[str, Any]], host_profile: dict[str, Any]) -> None:
    """Persist candidate_manifest.json."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host_profile": host_profile,
        "energy_model": {
            "active_power_watts": estimate_active_power_watts(host_profile),
            "formula": "energy_per_inference_mj = active_power_watts * median_latency_ms",
            "energy_source": "estimated",
        },
        "candidates": candidates,
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
