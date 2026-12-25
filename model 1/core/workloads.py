"""Dataset adapters for reproducible edge-runtime workloads."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
import zipfile

import numpy as np


UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human%2Bactivity%2Brecognition%2Busing%2Bsmartphones.zip"
)
UCI_HAR_CITATION = "Reyes-Ortiz et al., UCI HAR, DOI: 10.24432/C54S4K (CC BY 4.0)"


@dataclass(frozen=True)
class HARWorkload:
    """Official subject-separated UCI HAR train/test arrays."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    subjects_train: np.ndarray
    subjects_test: np.ndarray
    feature_names: tuple[str, ...]


def _dataset_root(data_dir: Path) -> Path:
    candidates = [data_dir, data_dir / "UCI HAR Dataset"]
    candidates.extend(data_dir.glob("*/"))
    for candidate in candidates:
        if (candidate / "train" / "X_train.txt").is_file():
            return candidate
    raise FileNotFoundError(
        f"UCI HAR files not found under {data_dir}; expected train/X_train.txt. "
        "See data/README.md or pass --download."
    )


def download_uci_har(data_dir: Path, timeout_s: float = 30.0) -> Path:
    """Download and safely extract the public UCI HAR archive (about 58 MB)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "uci_har_dataset.zip"
    if not archive.exists():
        request = Request(UCI_HAR_URL, headers={"User-Agent": "SAGE-Edge-workload/1.0"})
        partial = archive.with_suffix(".zip.part")
        try:
            try:
                with urlopen(request, timeout=timeout_s) as response, partial.open("wb") as out:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > 100 * 1024 * 1024:
                            raise ValueError("UCI HAR download exceeded the 100 MB safety limit")
                        out.write(chunk)
            except URLError as exc:
                raise RuntimeError(
                    "Could not reach the UCI dataset host. Download the official UCI HAR ZIP "
                    "in a network-enabled environment and pass the extracted dataset directory."
                ) from exc
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)

    extract_dir = data_dir / "uci_har_extracted"
    if not (extract_dir / "UCI HAR Dataset" / "train" / "X_train.txt").exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            base = extract_dir.resolve()
            for member in zf.infolist():
                target = (extract_dir / member.filename).resolve()
                if target != base and base not in target.parents:
                    raise ValueError(f"Unsafe path in UCI HAR archive: {member.filename}")
            zf.extractall(extract_dir)
    return _dataset_root(extract_dir)


def load_uci_har(data_dir: Path) -> HARWorkload:
    """Load and validate official UCI HAR feature files without changing their split."""
    root = _dataset_root(data_dir)
    features = (root / "features.txt").read_text(encoding="utf-8").splitlines()
    feature_names = tuple(line.split(maxsplit=1)[1] for line in features if line.strip())

    def matrix(split: str, prefix: str) -> np.ndarray:
        return np.loadtxt(root / split / f"{prefix}_{split}.txt", dtype=np.float32)

    def vector(split: str, prefix: str) -> np.ndarray:
        return np.loadtxt(root / split / f"{prefix}_{split}.txt", dtype=np.int64).reshape(-1)

    x_train, y_train, s_train = matrix("train", "X"), vector("train", "y"), vector("train", "subject")
    x_test, y_test, s_test = matrix("test", "X"), vector("test", "y"), vector("test", "subject")
    if x_train.ndim != 2 or x_test.ndim != 2 or x_train.shape[1] != 561 or x_test.shape[1] != 561:
        raise ValueError("UCI HAR feature matrices must have exactly 561 columns")
    if len(feature_names) != 561 or x_train.shape[0] != len(y_train) or x_test.shape[0] != len(y_test):
        raise ValueError("UCI HAR feature/label schema mismatch")
    if len(s_train) != len(y_train) or len(s_test) != len(y_test):
        raise ValueError("UCI HAR subject/label row count mismatch")
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise ValueError("UCI HAR features contain NaN or Inf")
    if not set(np.unique(np.concatenate([y_train, y_test]))).issubset(set(range(1, 7))):
        raise ValueError("UCI HAR activity labels must be integers 1 through 6")
    return HARWorkload(x_train, y_train - 1, x_test, y_test - 1, s_train, s_test, feature_names)
