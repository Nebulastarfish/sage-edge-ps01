"""CLI tool to build, benchmark, and register a new compression experiment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.benchmarks import (
    append_experiment_ledger,
    benchmark_candidate_artifact,
    save_manifest,
    write_raw_benchmark_csv,
    write_summary_csv,
)
from core.models import (
    ARCHITECTURES,
    build_candidate_artifact,
    forward_artifact,
    load_artifact,
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.telemetry import detect_host_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a new SAGE-EDGE compression candidate")
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--arch", default="mlp_full", choices=list(ARCHITECTURES.keys()))
    parser.add_argument("--prune-ratio", type=float, default=0.0)
    parser.add_argument("--svd-rank", type=int, default=0)
    parser.add_argument("--precision", default="int8", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--granularity", default="per_channel", choices=["none", "per_tensor", "per_channel"])
    parser.add_argument("--fine-tune-epochs", type=int, default=10)
    parser.add_argument("--notes", default="Registered via CLI")
    args = parser.parse_args()

    artifacts_dir = PROJECT_ROOT / "artifacts"
    results_dir = PROJECT_ROOT / "results"
    manifest_path = artifacts_dir / "candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"candidates": []}
    candidates = list(manifest.get("candidates", []))

    if any(c["candidate_id"] == args.candidate_id for c in candidates):
        raise SystemExit(f"Candidate {args.candidate_id!r} already exists in manifest.")

    split = prepare_frozen_digits_split(artifacts_dir / "digits_eval_split.npz")
    base_w, base_b = train_mlp_fp32(split["x_train"], split["y_train"], hidden_layers=ARCHITECTURES[args.arch])
    baseline = next((c for c in candidates if c["candidate_id"] == "mlp_full_fp32"), None)
    base_tensor_kb = float(baseline["tensor_memory_kb"]) if baseline else 100.0
    ref_logits = (
        forward_artifact(load_artifact(PROJECT_ROOT / baseline["artifact_path"]), split["x_val"])
        if baseline
        else None
    )

    gran = args.granularity if args.precision == "int8" else "none"
    svd_k = args.svd_rank if args.svd_rank > 0 else None
    parts = []
    if args.prune_ratio > 0:
        parts.append(f"structured_l1_prune_{int(round(args.prune_ratio * 100))}")
    if svd_k:
        parts.append(f"low_rank_svd_k{svd_k}")
    comp_method = "+".join(parts) if parts else "none"

    rel_path = f"artifacts/models/{args.candidate_id}.npz"
    abs_path = PROJECT_ROOT / rel_path
    built = build_candidate_artifact(
        base_weights=base_w,
        base_biases=base_b,
        architecture_id=args.arch,
        prune_ratio=args.prune_ratio,
        precision=args.precision,
        quant_granularity=gran,
        svd_rank=svd_k,
        fine_tune_epochs=args.fine_tune_epochs,
        x_train=split["x_train"],
        y_train=split["y_train"],
        artifact_path=abs_path,
        compression_method=comp_method,
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    meta = {
        "candidate_id": args.candidate_id,
        "architecture_id": args.arch,
        "compression_level": "custom",
        "compression_method": comp_method,
        "precision": args.precision,
        "quant_granularity": gran,
        "fine_tuned": built["fine_tuned"],
        "artifact_path": rel_path,
        "artifact_size_kb": built["artifact_size_kb"],
        "tensor_memory_kb": built["tensor_memory_kb"],
        "mac_count": built["mac_count"],
        "sha256_short": built["sha256_short"],
        "saturation_pct": built["saturation_pct"],
    }
    record, raw_rows, _ = benchmark_candidate_artifact(
        candidate_meta=meta,
        artifact_path=abs_path,
        x_val=split["x_val"],
        y_val=split["y_val"],
        x_test=split["x_test"],
        y_test=split["y_test"],
        ref_val_logits=ref_logits,
        fp32_baseline_tensor_kb=base_tensor_kb,
        benchmark_run_id=run_id,
    )
    rec_dict = record.to_dict()
    write_raw_benchmark_csv(results_dir / "raw" / f"bench_{args.candidate_id}_{run_id}.csv", raw_rows)
    candidates.append(rec_dict)
    save_manifest(manifest_path, candidates, detect_host_profile())
    write_summary_csv(results_dir / "summary.csv", candidates)
    append_experiment_ledger(
        results_dir / "experiment_ledger.csv",
        run_id=run_id,
        record=rec_dict,
        baseline_record=baseline,
        notes=args.notes,
    )
    print(f"Registered {args.candidate_id}: val={rec_dict['validation_accuracy_pct']}% med={rec_dict['median_latency_ms']}ms")


if __name__ == "__main__":
    main()
