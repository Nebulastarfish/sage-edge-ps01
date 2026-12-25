"""Fast environment, telemetry, and single-model inference smoke test."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.compression import run_precision_matrix_lab
from core.models import prepare_frozen_digits_split, train_mlp_fp32
from core.telemetry import TelemetryCollector, detect_host_profile


def main() -> None:
    host = detect_host_profile()
    print("=== SAGE-EDGE SMOKE TEST ===")
    print(f"Target Host : {host['target_label']}")
    print(f"CPU Cores   : {host['logical_cores']} logical / {host['physical_cores']} physical")
    print(f"Total RAM   : {host['total_ram_mb']} MB")
    print(f"Python      : {host['python_version']}")
    print(f"Pi4 FP16 Warn: {host['fp16_native_alu_warning']}")

    collector = TelemetryCollector(refresh_ms=500)
    sample = collector.collect_once()
    print(
        f"Telemetry   : CPU={sample.cpu_percent}% | RAM={sample.ram_used_mb}/{sample.ram_total_mb} MB | "
        f"RSS={sample.process_rss_mb} MB | Temp={sample.cpu_temp_c} ({sample.cpu_temp_provenance})"
    )

    split = prepare_frozen_digits_split(PROJECT_ROOT / "artifacts" / "digits_eval_split.npz")
    ws, bs = train_mlp_fp32(split["x_train"], split["y_train"], hidden_layers=(32,), max_iter=60)
    print(f"Quick MLP   : trained {len(ws)} layers on {split['x_train'].shape[0]} samples")

    lab = run_precision_matrix_lab(size=128, repeats=5)
    print("Matrix Lab  :", [f"{r['mode']}={r['median_ms']}ms" for r in lab["results"]])
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
