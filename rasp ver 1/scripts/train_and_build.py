"""Train base MLPs, build all 8 compression candidates, benchmark, and save manifest."""

from __future__ import annotations

from datetime import datetime, timezone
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
    prepare_frozen_digits_split,
    train_mlp_fp32,
)
from core.telemetry import detect_host_profile


def main() -> None:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifacts_dir = PROJECT_ROOT / "artifacts"
    models_dir = artifacts_dir / "models"
    results_dir = PROJECT_ROOT / "results"

    host_profile = detect_host_profile()
    split = prepare_frozen_digits_split(artifacts_dir / "digits_eval_split.npz")

    print(f"[train_and_build] Host: {host_profile['target_label']} | run_id={run_id}")
    base_models = {
        arch_id: train_mlp_fp32(split["x_train"], split["y_train"], hidden_layers=layers, max_iter=280)
        for arch_id, layers in ARCHITECTURES.items()
    }

    specs = [
        {
            "candidate_id": "mlp_full_fp32",
            "architecture_id": "mlp_full",
            "compression_level": "baseline",
            "compression_method": "none",
            "precision": "fp32",
            "quant_granularity": "none",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "notes": "Canonical FP32 baseline",
        },
        {
            "candidate_id": "mlp_full_fp16",
            "architecture_id": "mlp_full",
            "compression_level": "precision_only",
            "compression_method": "none",
            "precision": "fp16",
            "quant_granularity": "none",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "notes": "Half-precision IEEE float16",
        },
        {
            "candidate_id": "mlp_full_int8_tensor",
            "architecture_id": "mlp_full",
            "compression_level": "quantized",
            "compression_method": "none",
            "precision": "int8",
            "quant_granularity": "per_tensor",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "notes": "Symmetric INT8 per-tensor with INT32 accumulation",
        },
        {
            "candidate_id": "mlp_full_int8_channel",
            "architecture_id": "mlp_full",
            "compression_level": "quantized",
            "compression_method": "none",
            "precision": "int8",
            "quant_granularity": "per_channel",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "notes": "Symmetric INT8 per-channel with INT32 accumulation",
        },
        {
            "candidate_id": "mlp_prune35_fp32",
            "architecture_id": "mlp_full",
            "compression_level": "pruned",
            "compression_method": "structured_l1_prune_35",
            "precision": "fp32",
            "quant_granularity": "none",
            "prune_ratio": 0.35,
            "svd_rank": None,
            "fine_tune_epochs": 14,
            "notes": "35% structured L1 neuron pruning + fine-tune recovery",
        },
        {
            "candidate_id": "mlp_prune35_int8_channel",
            "architecture_id": "mlp_full",
            "compression_level": "hybrid_pruned_int8",
            "compression_method": "structured_l1_prune_35",
            "precision": "int8",
            "quant_granularity": "per_channel",
            "prune_ratio": 0.35,
            "svd_rank": None,
            "fine_tune_epochs": 14,
            "notes": "35% structured L1 pruning + fine-tune + per-channel INT8",
        },
        {
            "candidate_id": "mlp_svd_fp32",
            "architecture_id": "mlp_full",
            "compression_level": "factorized",
            "compression_method": "low_rank_svd_k24",
            "precision": "fp32",
            "quant_granularity": "none",
            "prune_ratio": 0.0,
            "svd_rank": 24,
            "fine_tune_epochs": 0,
            "notes": "Low-rank SVD factorization (k=24) on hidden layer",
        },
        {
            "candidate_id": "mlp_compact_int8_tensor",
            "architecture_id": "mlp_compact",
            "compression_level": "ultra_lean",
            "compression_method": "none",
            "precision": "int8",
            "quant_granularity": "per_tensor",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "notes": "Compact 64->32->10 MLP + per-tensor INT8",
        },
        {
            "candidate_id": "mlp_mixed_l0fp16_l1i8_l2fp32",
            "architecture_id": "mlp_full",
            "compression_level": "mixed_precision",
            "compression_method": "per_layer_adaptive_quant",
            "precision": "mixed",
            "quant_granularity": "per_layer_mixed",
            "prune_ratio": 0.0,
            "svd_rank": None,
            "fine_tune_epochs": 0,
            "layer_precisions": {
                0: ("fp16", "none"),
                1: ("int8", "per_channel"),
                2: ("fp32", "none"),
            },
            "notes": "PS-01 per-layer mixed precision: L0 FP16, L1 INT8(per-channel), L2 FP32",
        },
        {
            "candidate_id": "mlp_prune30_mixed_i8_f32",
            "architecture_id": "mlp_full",
            "compression_level": "hybrid_pruned_mixed",
            "compression_method": "structured_l1_prune_30+mixed_quant",
            "precision": "mixed",
            "quant_granularity": "per_layer_mixed",
            "prune_ratio": 0.30,
            "svd_rank": None,
            "fine_tune_epochs": 14,
            "layer_precisions": {
                0: ("int8", "per_channel"),
                1: ("int8", "per_channel"),
                2: ("fp32", "none"),
            },
            "notes": "PS-01 dynamic compression + per-layer mixed precision (L0/L1 INT8, L2 FP32)",
        },
    ]

    all_records: list[dict] = []
    all_raw_rows: list[dict] = []
    ref_val_logits = None
    fp32_baseline_tensor_kb = 1.0
    baseline_record = None

    for spec in specs:
        cid = spec["candidate_id"]
        base_w, base_b = base_models[spec["architecture_id"]]
        rel_path = f"artifacts/models/{cid}.npz"
        abs_path = models_dir / f"{cid}.npz"

        built = build_candidate_artifact(
            base_weights=base_w,
            base_biases=base_b,
            architecture_id=spec["architecture_id"],
            prune_ratio=spec["prune_ratio"],
            precision=spec["precision"],
            quant_granularity=spec["quant_granularity"],
            svd_rank=spec["svd_rank"],
            fine_tune_epochs=spec["fine_tune_epochs"],
            x_train=split["x_train"],
            y_train=split["y_train"],
            artifact_path=abs_path,
            compression_method=spec["compression_method"],
            layer_precisions=spec.get("layer_precisions"),
        )

        if cid == "mlp_full_fp32":
            fp32_baseline_tensor_kb = float(built["tensor_memory_kb"])

        meta = {
            "candidate_id": cid,
            "architecture_id": spec["architecture_id"],
            "compression_level": spec["compression_level"],
            "compression_method": spec["compression_method"],
            "precision": spec["precision"],
            "quant_granularity": spec["quant_granularity"],
            "fine_tuned": built["fine_tuned"],
            "artifact_path": rel_path,
            "artifact_size_kb": built["artifact_size_kb"],
            "tensor_memory_kb": built["tensor_memory_kb"],
            "mac_count": built["mac_count"],
            "sha256_short": built["sha256_short"],
            "saturation_pct": built["saturation_pct"],
        }

        record, raw_rows, val_logits = benchmark_candidate_artifact(
            candidate_meta=meta,
            artifact_path=abs_path,
            x_val=split["x_val"],
            y_val=split["y_val"],
            x_test=split["x_test"],
            y_test=split["y_test"],
            ref_val_logits=ref_val_logits,
            fp32_baseline_tensor_kb=fp32_baseline_tensor_kb,
            benchmark_run_id=run_id,
        )
        if ref_val_logits is None:
            ref_val_logits = val_logits
        rec_dict = record.to_dict()
        if baseline_record is None:
            baseline_record = rec_dict

        all_records.append(rec_dict)
        all_raw_rows.extend(raw_rows)
        append_experiment_ledger(
            results_dir / "experiment_ledger.csv",
            run_id=run_id,
            record=rec_dict,
            baseline_record=baseline_record,
            notes=spec["notes"],
        )
        print(
            f"  Built {cid:26s} | {spec['precision']:4s} ({spec['quant_granularity']:11s}) | "
            f"val={rec_dict['validation_accuracy_pct']:5.2f}% test={rec_dict['test_accuracy_pct']:5.2f}% | "
            f"med={rec_dict['median_latency_ms']:6.4f}ms | mem={rec_dict['tensor_memory_kb']:6.2f}KB"
        )

    write_raw_benchmark_csv(results_dir / "raw" / f"bench_{run_id}.csv", all_raw_rows)
    write_summary_csv(results_dir / "summary.csv", all_records)
    save_manifest(artifacts_dir / "candidate_manifest.json", all_records, host_profile)
    print(f"[train_and_build] Saved manifest ({len(all_records)} candidates) and raw CSV.")


if __name__ == "__main__":
    main()
