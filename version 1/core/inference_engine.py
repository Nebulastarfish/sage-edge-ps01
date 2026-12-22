"""Model inference engine with input validation, resource release, and error tracking."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import gc
import hashlib
from pathlib import Path
import time
from typing import Any
import uuid

import numpy as np

from core.data_contract import InferenceRecord
from core.models import forward_artifact, load_artifact


class InferenceEngine:
    """Loads verified .npz model artifacts and runs validated CPU inference."""

    def __init__(
        self,
        project_root: Path,
        device_id: str = "host-cpu",
        max_batch_size: int = 256,
        history_size: int = 100,
    ) -> None:
        self.project_root = project_root
        self.device_id = device_id
        self.max_batch_size = max_batch_size
        self._active_candidate: dict[str, Any] | None = None
        self._active_artifact: dict[str, Any] | None = None
        self._last_load_time_ms: float | None = None
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)

        self._scaler_mean: np.ndarray | None = None
        self._scaler_scale: np.ndarray | None = None
        split_path = project_root / "artifacts" / "digits_eval_split.npz"
        if split_path.exists():
            with np.load(split_path) as data:
                if "scaler_mean" in data.files and "scaler_scale" in data.files:
                    self._scaler_mean = data["scaler_mean"].astype(np.float32)
                    self._scaler_scale = data["scaler_scale"].astype(np.float32)

    @property
    def active_candidate(self) -> dict[str, Any] | None:
        return self._active_candidate

    @property
    def last_load_time_ms(self) -> float | None:
        return self._last_load_time_ms

    def recent_records(self, limit: int = 30) -> list[dict[str, Any]]:
        items = list(self._history)
        return list(reversed(items[-limit:]))

    def unload(self) -> None:
        """Release active model tensors from memory."""
        self._active_artifact = None
        self._active_candidate = None
        gc.collect()

    def load_candidate(self, candidate: dict[str, Any]) -> float:
        """Load a registered .npz candidate artifact, keeping load time separate from inference."""
        rel_path = candidate.get("artifact_path")
        if not rel_path:
            raise ValueError("Candidate missing artifact_path")
        abs_path = self.project_root / rel_path
        if not abs_path.exists():
            raise FileNotFoundError(f"Artifact not found: {abs_path}")

        expected_sha = candidate.get("sha256_short")
        if expected_sha:
            actual_sha = hashlib.sha256(abs_path.read_bytes()).hexdigest()[:12]
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for {candidate['candidate_id']}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        # Release previous model before loading the new one (important on 4 GB Pi)
        self.unload()
        t0 = time.perf_counter()
        artifact = load_artifact(abs_path)
        load_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        self._active_artifact = artifact
        self._active_candidate = dict(candidate)
        self._last_load_time_ms = load_ms
        return load_ms

    def _validate_and_prepare_input(
        self, x: Any, standardize: bool = False
    ) -> np.ndarray:
        if x is None:
            raise ValueError("Input payload is None")
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            if arr.shape[0] != 64:
                raise ValueError(f"Expected 64 features for 1D input, got {arr.shape}")
            arr = arr.reshape(1, 64)
        elif arr.ndim == 2:
            if arr.shape == (8, 8):
                arr = arr.reshape(1, 64)
            elif arr.shape[1] != 64:
                raise ValueError(f"Expected shape (N, 64) or (8, 8), got {arr.shape}")
        elif arr.ndim == 3 and arr.shape[1:] == (8, 8):
            arr = arr.reshape(arr.shape[0], 64)
        else:
            raise ValueError(f"Unsupported input shape {arr.shape}; expected (N, 64) or (N, 8, 8)")

        if arr.shape[0] == 0:
            raise ValueError("Batch size must be >= 1")
        if arr.shape[0] > self.max_batch_size:
            raise ValueError(
                f"Batch size {arr.shape[0]} exceeds safety limit {self.max_batch_size}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input contains NaN or Inf values")

        if standardize and self._scaler_mean is not None and self._scaler_scale is not None:
            arr = (arr - self._scaler_mean) / np.where(self._scaler_scale == 0, 1.0, self._scaler_scale)

        return arr.astype(np.float32, copy=False)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def compute_input_stats(self, x_batch: np.ndarray, standardized: bool = False) -> dict[str, Any]:
        """Return detailed diagnostics of the validated input tensor."""
        flat = x_batch.astype(np.float32, copy=False)
        nonzero_pct = float(np.mean(np.abs(flat) > 1e-6) * 100.0)
        return {
            "shape": list(flat.shape),
            "dtype": str(flat.dtype),
            "min": round(float(np.min(flat)), 4),
            "max": round(float(np.max(flat)), 4),
            "mean": round(float(np.mean(flat)), 4),
            "std": round(float(np.std(flat)), 4),
            "l2_norm": round(float(np.linalg.norm(flat[0])), 4),
            "sparsity_pct": round(100.0 - nonzero_pct, 2),
            "standardized": standardized,
            "byte_size": int(flat.nbytes),
        }

    def predict_detailed(
        self,
        x_input: Any,
        input_reference: str = "inline",
        standardize: bool = False,
        compute_mode: str = "blas_fast",
    ) -> dict[str, Any]:
        """Run inference and return InferenceRecord + input stats + full 10-class probs."""
        req_id = uuid.uuid4().hex[:10]
        ts = datetime.now(timezone.utc).isoformat()
        cid = self._active_candidate["candidate_id"] if self._active_candidate else None

        if self._active_artifact is None or self._active_candidate is None:
            rec = InferenceRecord(
                request_id=req_id,
                timestamp=ts,
                candidate_id=cid,
                input_reference=input_reference,
                batch_size=0,
                prediction=None,
                confidence=None,
                latency_ms=None,
                status="error",
                error_message="No active model loaded in InferenceEngine",
                device_id=self.device_id,
            )
            self._history.append(rec.to_dict())
            return {"record": rec, "input_stats": None, "all_probs": None, "top2_margin": None, "compute_mode": compute_mode}

        try:
            x_batch = self._validate_and_prepare_input(x_input, standardize=standardize)
            input_stats = self.compute_input_stats(x_batch, standardized=standardize)
            t0 = time.perf_counter()
            logits = forward_artifact(self._active_artifact, x_batch, compute_mode=compute_mode)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

            probs = self._softmax(logits)
            preds = [int(v) for v in np.argmax(probs, axis=1)]
            confs = [round(float(v), 4) for v in np.max(probs, axis=1)]
            first_probs = [round(float(v), 5) for v in probs[0]]
            sorted_p = sorted(first_probs, reverse=True)
            top2_margin = round(float(sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)), 4)

            rec = InferenceRecord(
                request_id=req_id,
                timestamp=ts,
                candidate_id=cid,
                input_reference=input_reference,
                batch_size=int(x_batch.shape[0]),
                prediction=preds[0] if len(preds) == 1 else preds,
                confidence=confs[0] if len(confs) == 1 else confs,
                latency_ms=latency_ms,
                status="ok",
                error_message=None,
                device_id=self.device_id,
            )
            self._history.append(rec.to_dict())
            return {
                "record": rec,
                "input_stats": input_stats,
                "all_probs": first_probs,
                "top2_margin": top2_margin,
                "logits": [round(float(v), 4) for v in logits[0]],
                "compute_mode": compute_mode,
                "load_time_ms": self._last_load_time_ms,
            }
        except Exception as exc:
            rec = InferenceRecord(
                request_id=req_id,
                timestamp=ts,
                candidate_id=cid,
                input_reference=input_reference,
                batch_size=0,
                prediction=None,
                confidence=None,
                latency_ms=None,
                status="error",
                error_message=str(exc),
                device_id=self.device_id,
            )
            self._history.append(rec.to_dict())
            return {"record": rec, "input_stats": None, "all_probs": None, "top2_margin": None, "compute_mode": compute_mode}

    def predict(
        self,
        x_input: Any,
        input_reference: str = "inline",
        standardize: bool = False,
    ) -> InferenceRecord:
        """Validate input, run actual inference, and record InferenceRecord."""
        return self.predict_detailed(x_input, input_reference=input_reference, standardize=standardize)["record"]
