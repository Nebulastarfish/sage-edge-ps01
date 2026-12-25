"""Train and measure a compact activity classifier on the public UCI HAR workload."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.telemetry import TelemetryCollector, detect_host_profile
from core.workloads import UCI_HAR_CITATION, download_uci_har, load_uci_har


def run(data_dir: Path, output_path: Path, warmup: int, runs: int, max_iter: int, download: bool = False) -> dict[str, object]:
    local_exists = any(data_dir.glob("**/train/X_train.txt"))
    if not local_exists and download:
        download_uci_har(data_dir)
    dataset = load_uci_har(data_dir)
    model = MLPClassifier(
        hidden_layer_sizes=(32,), activation="relu", solver="adam",
        random_state=42, max_iter=max_iter, early_stopping=True, n_iter_no_change=6,
    )
    train_started = time.perf_counter()
    model.fit(dataset.x_train, dataset.y_train)
    training_s = time.perf_counter() - train_started
    for _ in range(warmup):
        model.predict(dataset.x_test[:1])
    latencies_ms: list[float] = []
    for index in range(runs):
        sample = dataset.x_test[index % len(dataset.x_test) : index % len(dataset.x_test) + 1]
        started = time.perf_counter()
        model.predict(sample)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
    predicted = model.predict(dataset.x_test)
    telemetry = TelemetryCollector(refresh_ms=500)
    host_before = telemetry.collect_once().to_dict()
    result = {
        "schema_version": "1.0",
        "run_id": datetime.now(timezone.utc).strftime("uci_har_%Y%m%dT%H%M%SZ"),
        "dataset": "UCI HAR smartphone inertial sensor window features",
        "citation": UCI_HAR_CITATION,
        "dataset_source": "public dataset; subject-independent official train/test split",
        "training_rows": int(len(dataset.y_train)),
        "test_rows": int(len(dataset.y_test)),
        "feature_count": int(dataset.x_train.shape[1]),
        "class_count": int(len(np.unique(dataset.y_train))),
        "train_test_subject_overlap": sorted(set(dataset.subjects_train).intersection(dataset.subjects_test).tolist()),
        "model": {"type": "sklearn MLPClassifier", "hidden_layers": [32], "random_state": 42, "max_iter": max_iter, "n_iter": int(model.n_iter_)},
        "training_time_s": round(training_s, 4),
        "accuracy_pct": round(float(accuracy_score(dataset.y_test, predicted) * 100.0), 2),
        "macro_f1": round(float(f1_score(dataset.y_test, predicted, average="macro")), 4),
        "single_window_latency_ms": {
            "source": "measured", "warmup_runs": warmup, "measured_runs": runs,
            "median": round(float(np.median(latencies_ms)), 4),
            "p95": round(float(np.percentile(latencies_ms, 95)), 4),
        },
        "host": detect_host_profile(),
        "telemetry_sample": host_before,
        "energy": {"source": "unavailable", "reason": "Use the external meter CSV ingestion workflow; no energy value inferred."},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "uci_har")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "workloads" / "uci_har_latest.json")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--download", action="store_true", help="download the official UCI archive if local files are absent")
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 5 or args.max_iter < 1:
        parser.error("warmup must be >=0, runs >=5, max-iter >=1")
    try:
        result = run(args.data_dir, args.output, args.warmup, args.runs, args.max_iter, args.download)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"UCI HAR workload unavailable: {exc}\n")
    print(json.dumps({k: result[k] for k in ("run_id", "dataset", "training_rows", "test_rows", "feature_count", "accuracy_pct", "macro_f1", "single_window_latency_ms", "energy", "host")}, indent=2))
    print(f"Full evidence: {args.output}")


if __name__ == "__main__":
    main()
