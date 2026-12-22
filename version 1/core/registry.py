"""Candidate registry that verifies artifact existence, checksums, and loadability."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.data_contract import validate_manifest
from core.models import load_artifact


class CandidateRegistry:
    """Verifies and serves registered inference candidates from candidate_manifest.json."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.manifest_path = project_root / "artifacts" / "candidate_manifest.json"
        self._raw_manifest: dict[str, Any] = {"candidates": []}
        self._verified: list[dict[str, Any]] = []
        self._unavailable: list[dict[str, Any]] = []
        self.refresh()

    def refresh(self) -> None:
        """Reload manifest and verify every candidate artifact on disk."""
        self._verified = []
        self._unavailable = []
        if not self.manifest_path.exists():
            self._raw_manifest = {"candidates": []}
            return

        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        validate_manifest(data)
        self._raw_manifest = data

        for cand in data.get("candidates", []):
            ok, reason = self.verify_candidate(cand)
            enriched = dict(cand)
            enriched["backend"] = "numpy_npz"
            enriched["input_shape"] = [1, 64]
            enriched["availability_status"] = "available" if ok else "unavailable"
            enriched["validation_error"] = None if ok else reason
            if ok:
                enriched["layers_meta"] = self.enrich_layers_meta(cand)
                self._verified.append(enriched)
            else:
                enriched["layers_meta"] = []
                self._unavailable.append(enriched)

    def verify_candidate(self, cand: dict[str, Any]) -> tuple[bool, str | None]:
        """Verify artifact file exists, SHA-256 matches, and .npz loads cleanly."""
        rel_path = cand.get("artifact_path")
        if not rel_path:
            return False, "Missing artifact_path"
        abs_path = self.project_root / rel_path
        if not abs_path.exists():
            return False, f"Artifact file missing: {rel_path}"

        expected_sha = cand.get("sha256_short")
        if expected_sha:
            actual_sha = hashlib.sha256(abs_path.read_bytes()).hexdigest()[:12]
            if actual_sha != expected_sha:
                return False, f"Checksum mismatch ({actual_sha} != {expected_sha})"

        try:
            art = load_artifact(abs_path)
            if "metadata" not in art or "arrays" not in art:
                return False, "Malformed .npz artifact structure"
        except Exception as exc:
            return False, f"Artifact load failed: {exc}"

        return True, None

    def enrich_layers_meta(self, cand: dict[str, Any]) -> list[dict[str, Any]]:
        """Read per-layer precision/kind metadata directly from the verified .npz artifact."""
        rel_path = cand.get("artifact_path")
        if not rel_path:
            return []
        abs_path = self.project_root / rel_path
        if not abs_path.exists():
            return []
        try:
            art = load_artifact(abs_path)
            return list(art.get("metadata", {}).get("layers_meta", []))
        except Exception:
            return []

    def verified_candidates(self) -> list[dict[str, Any]]:
        return list(self._verified)

    def unavailable_candidates(self) -> list[dict[str, Any]]:
        return list(self._unavailable)

    def all_candidates(self) -> list[dict[str, Any]]:
        return list(self._verified) + list(self._unavailable)

    def get(self, candidate_id: str) -> dict[str, Any] | None:
        return next(
            (c for c in self._verified if c["candidate_id"] == candidate_id),
            None,
        )
