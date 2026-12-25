"""Report classification metrics for selected registered model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.models import forward_artifact, load_artifact


def evaluate(candidate_id: str) -> dict[str, object]:
    """Evaluate one artifact on the frozen, held-out test split."""
    split = np.load(ROOT / "artifacts" / "digits_eval_split.npz")
    artifact = load_artifact(ROOT / "artifacts" / "models" / f"{candidate_id}.npz")
    truth = split["y_test"]
    predicted = forward_artifact(artifact, split["x_test"]).argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="macro", zero_division=0
    )
    return {
        "candidate_id": candidate_id,
        "n_test": int(truth.shape[0]),
        "accuracy_pct": round(float(accuracy_score(truth, predicted) * 100), 2),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(truth, predicted).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_ids", nargs="+", help="artifact IDs, e.g. mlp_full_fp32")
    args = parser.parse_args()
    print(json.dumps([evaluate(candidate_id) for candidate_id in args.candidate_ids], indent=2))


if __name__ == "__main__":
    main()
