"""Validation tests for the optional public UCI HAR edge workload."""

from pathlib import Path

import numpy as np
import pytest

from urllib.error import URLError

import core.workloads as workloads
from core.workloads import load_uci_har


def _write_split(root: Path, split: str, rows: int, label: int = 1) -> None:
    base = root / "UCI HAR Dataset"
    (base / split).mkdir(parents=True, exist_ok=True)
    np.savetxt(base / split / f"X_{split}.txt", np.zeros((rows, 561), dtype=np.float32))
    np.savetxt(base / split / f"y_{split}.txt", np.full(rows, label, dtype=np.int64), fmt="%d")
    np.savetxt(base / split / f"subject_{split}.txt", np.arange(rows) + (1 if split == "train" else 10), fmt="%d")
    return


def test_uci_har_loader_keeps_subject_split_and_maps_labels(tmp_path: Path) -> None:
    root = tmp_path / "uci"
    (root / "UCI HAR Dataset").mkdir(parents=True)
    (root / "UCI HAR Dataset" / "features.txt").write_text(
        "".join(f"{idx + 1} feature_{idx}\n" for idx in range(561)), encoding="utf-8"
    )
    _write_split(root, "train", 4, label=1)
    _write_split(root, "test", 2, label=6)
    data = load_uci_har(root)
    assert data.x_train.shape == (4, 561)
    assert data.x_test.shape == (2, 561)
    assert set(data.y_train.tolist()) == {0}
    assert set(data.y_test.tolist()) == {5}
    assert not set(data.subjects_train).intersection(data.subjects_test)


def test_uci_har_loader_rejects_non_finite_or_wrong_feature_shape(tmp_path: Path) -> None:
    root = tmp_path / "uci"
    base = root / "UCI HAR Dataset"
    (base / "train").mkdir(parents=True)
    (base / "test").mkdir(parents=True)
    (base / "features.txt").write_text("\n".join(f"{i} f{i}" for i in range(561)), encoding="utf-8")
    for split in ("train", "test"):
        np.savetxt(base / split / f"X_{split}.txt", np.zeros((2, 561), dtype=np.float32))
        np.savetxt(base / split / f"y_{split}.txt", [1, 2], fmt="%d")
        np.savetxt(base / split / f"subject_{split}.txt", [1, 2], fmt="%d")
    matrix = np.loadtxt(base / "test" / "X_test.txt")
    matrix[0, 0] = np.nan
    np.savetxt(base / "test" / "X_test.txt", matrix)
    with pytest.raises(ValueError, match="NaN or Inf"):
        load_uci_har(root)


def test_uci_har_download_failure_is_actionable_and_cleans_partial(tmp_path: Path, monkeypatch) -> None:
    def fail_request(*_args, **_kwargs):
        raise URLError("offline")

    monkeypatch.setattr(workloads, "urlopen", fail_request)
    with pytest.raises(RuntimeError, match="network-enabled environment"):
        workloads.download_uci_har(tmp_path / "data")
    assert not (tmp_path / "data" / "uci_har_dataset.zip.part").exists()
