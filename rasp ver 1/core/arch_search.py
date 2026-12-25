"""Bounded hardware-aware neural architecture search (reproducible, fixed seed)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import numpy as np

from core.benchmarks import estimate_active_power_watts
from core.compression import convert_mlp_to_precision
from core.models import (
    compute_mac_count,
    forward_artifact,
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.telemetry import detect_host_profile


BOUNDED_SEARCH_SPACE: list[dict[str, Any]] = [
    {"arch_id": "mlp_tiny_32", "hidden_layers": (32,)},
    {"arch_id": "mlp_narrow_64", "hidden_layers": (64,)},
    {"arch_id": "mlp_pyramid_64_32", "hidden_layers": (64, 32)},
    {"arch_id": "mlp_mid_96_48", "hidden_layers": (96, 48)},
    {"arch_id": "mlp_full_128_64", "hidden_layers": (128, 64)},
    {"arch_id": "mlp_deep_48_24_16", "hidden_layers": (48, 24, 16)},
]


def run_bounded_arch_search(
    project_root: Path,
    max_latency_ms: float = 1.5,
    max_memory_kb: float = 55.0,
    min_val_acc_pct: float = 95.0,
    seed: int = 42,
    timed_runs: int = 20,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate <= 6 compact architectures on frozen split, filter, rank, and persist."""
    split = prepare_frozen_digits_split(project_root / "artifacts" / "digits_eval_split.npz", seed=seed)
    host = detect_host_profile()
    watts = estimate_active_power_watts(host)

    evaluated: list[dict[str, Any]] = []
    for spec in BOUNDED_SEARCH_SPACE:
        layers = tuple(spec["hidden_layers"])
        ws, bs = train_mlp_fp32(
            split["x_train"],
            split["y_train"],
            hidden_layers=layers,
            max_iter=400,
            seed=seed,
        )
        bundle = convert_mlp_to_precision(ws, bs, precision="fp32", quant_granularity="none")
        art = {
            "metadata": {"layers_meta": bundle["layers_meta"]},
            "arrays": bundle["arrays"],
        }

        # Warmup + timed latency
        _ = forward_artifact(art, split["x_val"])
        times: list[float] = []
        tracemalloc.start()
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            logits = forward_artifact(art, split["x_val"])
            times.append((time.perf_counter() - t0) * 1000.0)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        val_acc = round(float(np.mean(np.argmax(logits, axis=1) == split["y_val"]) * 100.0), 2)
        med_ms = round(float(np.median(times)), 4)
        p95_ms = round(float(np.percentile(times, 95)), 4)
        mem_kb = float(bundle["tensor_memory_kb"])
        macs = compute_mac_count(bundle["layers_meta"], bundle["arrays"])
        est_energy_mj = round(watts * med_ms, 4)

        reject_reasons: list[str] = []
        if p95_ms > max_latency_ms:
            reject_reasons.append(f"p95({p95_ms})>{max_latency_ms}ms")
        if mem_kb > max_memory_kb:
            reject_reasons.append(f"mem({mem_kb})>{max_memory_kb}KB")
        if val_acc < min_val_acc_pct:
            reject_reasons.append(f"val_acc({val_acc})<{min_val_acc_pct}%")

        feasible = len(reject_reasons) == 0
        # Objective: higher val_acc, lower latency & memory
        score = round(val_acc - 4.0 * med_ms - 0.05 * mem_kb, 4) if feasible else -999.0

        evaluated.append(
            {
                "arch_id": spec["arch_id"],
                "hidden_layers": list(layers),
                "mac_count": macs,
                "tensor_memory_kb": mem_kb,
                "validation_accuracy_pct": val_acc,
                "median_latency_ms": med_ms,
                "p95_latency_ms": p95_ms,
                "peak_memory_mb": round(peak_b / (1024 * 1024), 4),
                "energy_per_inference_mj": est_energy_mj,
                "energy_source": "estimated",
                "feasible": feasible,
                "reject_reasons": reject_reasons,
                "objective_score": score,
            }
        )

    evaluated.sort(key=lambda r: (r["feasible"], r["objective_score"]), reverse=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "host_profile": host["target_label"],
        "constraints": {
            "max_latency_ms": max_latency_ms,
            "max_memory_kb": max_memory_kb,
            "min_val_acc_pct": min_val_acc_pct,
        },
        "search_space_size": len(BOUNDED_SEARCH_SPACE),
        "best_arch_id": evaluated[0]["arch_id"] if evaluated and evaluated[0]["feasible"] else None,
        "results": evaluated,
    }
    out_path = output_path or (project_root / "results" / "arch_search_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
