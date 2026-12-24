"""Self-adaptive, energy-aware runtime controller with verification, cooldown & fallback."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
import uuid

import numpy as np

from core.data_contract import RuntimeEvent, validate_runtime_event
from core.inference_engine import InferenceEngine
from core.registry import CandidateRegistry
from core.telemetry import TelemetryCollector, derive_live_profile

EVIDENCE_FIELDS: tuple[str, ...] = (
    "run_id",
    "timestamp_utc",
    "host",
    "platform",
    "workload",
    "profile_source",
    "profile_id",
    "cpu_percent",
    "memory_percent",
    "available_memory_bytes",
    "process_rss_bytes",
    "cpu_frequency_mhz",
    "temperature_c",
    "throttle_flag",
    "worker_pid",
    "worker_rss_bytes",
    "candidate_before",
    "candidate_after",
    "decision_reason",
    "inference_status",
    "latency_ms",
    "energy_status",
    "notes",
)


POLICIES: tuple[str, ...] = (
    "balanced",
    "accuracy_first",
    "latency_first",
    "low_energy",
)

PROFILES: dict[str, dict[str, Any]] = {
    "normal": {
        "profile_id": "normal",
        "label": "Nominal ISR Patrol",
        "node_condition": "Unconstrained sensing node — full battery, nominal thermal & link headroom",
        "deadline_ms": 1.5,
        "memory_budget_kb": 100.0,
        "energy_budget_mj": 12.0,
        "request_queue_length": 1,
        "provenance": "simulated",
    },
    "memory_constrained": {
        "profile_id": "memory_constrained",
        "label": "Multi-Sensor RAM Contention",
        "node_condition": "Radar/EO/IR fusion competing for shared 4 GB edge node RAM",
        "deadline_ms": 1.5,
        "memory_budget_kb": 22.0,
        "energy_budget_mj": 10.0,
        "request_queue_length": 3,
        "provenance": "simulated",
    },
    "strict_deadline": {
        "profile_id": "strict_deadline",
        "label": "Threat Burst / Strict Deadline",
        "node_condition": "High-rate target classification surge demanding sub-millisecond p95 latency",
        "deadline_ms": 0.40,
        "memory_budget_kb": 60.0,
        "energy_budget_mj": 10.0,
        "request_queue_length": 8,
        "provenance": "simulated",
    },
    "low_energy": {
        "profile_id": "low_energy",
        "label": "Stealth / Battery Reserve",
        "node_condition": "Remote forward node operating on depleted battery / solar reserve",
        "deadline_ms": 1.0,
        "memory_budget_kb": 40.0,
        "energy_budget_mj": 4.5,
        "request_queue_length": 2,
        "provenance": "simulated",
    },
    "extreme_infeasible": {
        "profile_id": "extreme_infeasible",
        "label": "Degraded Link / Critical Infeasible",
        "node_condition": "Extreme jam/fault envelope — tests honest infeasible detection & safe fallback",
        "deadline_ms": 0.05,
        "memory_budget_kb": 1.0,
        "energy_budget_mj": 0.1,
        "request_queue_length": 16,
        "provenance": "simulated",
    },
    "recovery_normal": {
        "profile_id": "recovery_normal",
        "label": "Patrol Recovery (Nominal)",
        "node_condition": "Post-surge recovery — verifies cooldown, hysteresis & oscillation-free return",
        "deadline_ms": 1.5,
        "memory_budget_kb": 100.0,
        "energy_budget_mj": 12.0,
        "request_queue_length": 1,
        "provenance": "simulated",
    },
}


class AdaptiveController:
    """Selects optimal feasible candidate, verifies load/inference, and handles fallback."""

    def __init__(
        self,
        project_root: Path,
        telemetry: TelemetryCollector,
        engine: InferenceEngine | None = None,
        registry: CandidateRegistry | None = None,
        cooldown_steps: int = 1,
        min_score_delta: float = 0.02,
    ) -> None:
        self.project_root = project_root
        self.split_path = project_root / "artifacts" / "digits_eval_split.npz"
        self.events_path = project_root / "results" / "runtime_events.jsonl"
        self.evidence_path = project_root / "results" / "evidence_log.jsonl"
        self.evidence_csv_path = project_root / "results" / "evidence_log.csv"
        self.telemetry = telemetry
        self.registry = registry or CandidateRegistry(project_root)
        self.engine = engine or InferenceEngine(
            project_root, device_id=telemetry.host_profile["target_label"]
        )
        self.cooldown_steps = max(0, int(cooldown_steps))
        self.min_score_delta = float(min_score_delta)

        self.active_candidate_id: str | None = None
        self.last_working_candidate_id: str | None = None
        self.active_policy_id: str = "balanced"
        self.active_profile_id: str = "normal"
        self._steps_since_switch: int = 999

        self._x_val: np.ndarray | None = None
        self._y_val: np.ndarray | None = None
        self.reload_manifest()

    def reload_manifest(self) -> None:
        """Refresh candidate registry and frozen eval split."""
        self.registry.refresh()
        if self.split_path.exists():
            split = np.load(self.split_path)
            self._x_val = split["x_val"]
            self._y_val = split["y_val"]

    @property
    def candidates(self) -> list[dict[str, Any]]:
        return self.registry.verified_candidates()

    @staticmethod
    def is_feasible(candidate: dict[str, Any], profile: dict[str, Any]) -> tuple[bool, list[str]]:
        violations: list[str] = []
        if float(candidate["p95_latency_ms"]) > float(profile["deadline_ms"]):
            violations.append(
                f"p95_latency_ms({candidate['p95_latency_ms']})>{profile['deadline_ms']}"
            )
        if float(candidate["tensor_memory_kb"]) > float(profile["memory_budget_kb"]):
            violations.append(
                f"tensor_memory_kb({candidate['tensor_memory_kb']})>{profile['memory_budget_kb']}"
            )
        if float(candidate["energy_per_inference_mj"]) > float(profile["energy_budget_mj"]):
            violations.append(
                f"energy_mj({candidate['energy_per_inference_mj']})>{profile['energy_budget_mj']}"
            )
        return len(violations) == 0, violations

    @staticmethod
    def _score_components(
        candidate: dict[str, Any],
        pool: list[dict[str, Any]],
        policy_id: str,
        custom_weights: dict[str, float] | None = None,
    ) -> dict[str, float]:
        def _norm(val: float, key: str) -> float:
            vals = [float(c[key]) for c in pool]
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return 0.5
            return (val - lo) / (hi - lo)

        acc = _norm(float(candidate["validation_accuracy_pct"]), "validation_accuracy_pct")
        lat = _norm(float(candidate["median_latency_ms"]), "median_latency_ms")
        mem = _norm(float(candidate["tensor_memory_kb"]), "tensor_memory_kb")
        eng = _norm(float(candidate["energy_per_inference_mj"]), "energy_per_inference_mj")

        if custom_weights:
            w_acc = float(custom_weights.get("accuracy", 0.5))
            w_lat = float(custom_weights.get("latency", 0.25))
            w_mem = float(custom_weights.get("memory", 0.15))
            w_eng = float(custom_weights.get("energy", 0.10))
            w_sum = max(w_acc + w_lat + w_mem + w_eng, 1e-6)
            w_acc, w_lat, w_mem, w_eng = w_acc / w_sum, w_lat / w_sum, w_mem / w_sum, w_eng / w_sum
        else:
            w_acc, w_lat, w_mem, w_eng = {
                "balanced": (0.50, 0.25, 0.15, 0.10),
                "accuracy_first": (0.80, 0.10, 0.05, 0.05),
                "latency_first": (0.20, 0.65, 0.10, 0.05),
                "low_energy": (0.20, 0.15, 0.15, 0.50),
            }.get(policy_id, (0.50, 0.25, 0.15, 0.10))

        total = w_acc * acc - w_lat * lat - w_mem * mem - w_eng * eng
        return {
            "acc_norm": round(acc, 3),
            "lat_norm": round(lat, 3),
            "mem_norm": round(mem, 3),
            "eng_norm": round(eng, 3),
            "total_score": round(total, 4),
            "weights": {
                "accuracy": round(w_acc, 3),
                "latency": round(w_lat, 3),
                "memory": round(w_mem, 3),
                "energy": round(w_eng, 3),
            },
        }

    @staticmethod
    def _score_candidate(
        candidate: dict[str, Any],
        pool: list[dict[str, Any]],
        policy_id: str,
        custom_weights: dict[str, float] | None = None,
    ) -> float:
        return AdaptiveController._score_components(
            candidate, pool, policy_id, custom_weights
        )["total_score"]

    def build_feasibility_matrix(
        self,
        profile: dict[str, Any],
        policy_id: str | None = None,
        custom_weights: dict[str, float] | None = None,
        min_val_acc_pct: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Evaluate every registered candidate with exact headroom margins and score breakdown."""
        pol = policy_id if policy_id in POLICIES else self.active_policy_id
        pool = self.candidates
        deadline = float(profile["deadline_ms"])
        mem_budget = float(profile["memory_budget_kb"])
        eng_budget = float(profile["energy_budget_mj"])
        rows: list[dict[str, Any]] = []

        for c in pool:
            p95 = float(c["p95_latency_ms"])
            mem = float(c["tensor_memory_kb"])
            eng = float(c["energy_per_inference_mj"])
            val_acc = float(c["validation_accuracy_pct"])

            ok, violations = self.is_feasible(c, profile)
            if val_acc < min_val_acc_pct:
                ok = False
                violations = [*violations, f"val_acc({val_acc})<{min_val_acc_pct}%"]

            sc = self._score_components(c, pool, pol, custom_weights)
            rows.append(
                {
                    "candidate_id": c["candidate_id"],
                    "precision": c["precision"],
                    "quant_granularity": c["quant_granularity"],
                    "compression_method": c["compression_method"],
                    "layers_meta": c.get("layers_meta", []),
                    "validation_accuracy_pct": val_acc,
                    "p95_latency_ms": p95,
                    "median_latency_ms": float(c["median_latency_ms"]),
                    "tensor_memory_kb": mem,
                    "artifact_size_kb": float(c["artifact_size_kb"]),
                    "mac_count": int(c["mac_count"]),
                    "energy_per_inference_mj": eng,
                    "feasible": ok,
                    "violations": violations,
                    "lat_margin_ms": round(deadline - p95, 4),
                    "mem_margin_kb": round(mem_budget - mem, 3),
                    "eng_margin_mj": round(eng_budget - eng, 4),
                    "score": sc["total_score"],
                    "score_components": sc,
                    "is_active": c["candidate_id"] == self.active_candidate_id,
                }
            )

        rows.sort(key=lambda r: (r["feasible"], r["score"]), reverse=True)
        return rows

    def _apply_and_verify(
        self, candidate: dict[str, Any], queue_length: int
    ) -> tuple[bool, float, float, str | None]:
        """Load candidate into InferenceEngine and run verification inference."""
        try:
            if (
                self.engine.active_candidate is None
                or self.engine.active_candidate["candidate_id"] != candidate["candidate_id"]
            ):
                self.engine.load_candidate(candidate)

            if self._x_val is None or self._y_val is None:
                return True, float(candidate["median_latency_ms"]), float(candidate["validation_accuracy_pct"]), None

            x_check = self._x_val[:64]
            y_check = self._y_val[:64]
            rec = self.engine.predict(x_check, input_reference="val_split_verify", standardize=False)
            if rec.status != "ok" or rec.latency_ms is None:
                raise RuntimeError(rec.error_message or "Verification inference failed")

            preds = np.asarray(rec.prediction, dtype=np.int64)
            batch_acc = round(float(np.mean(preds == y_check) * 100.0), 2)
            tput = x_check.shape[0] / max(rec.latency_ms / 1000.0, 1e-6)
            self.telemetry.update_inference_metrics(
                inference_ms=rec.latency_ms,
                queue_length=queue_length,
                throughput_samples_s=tput,
                active_candidate_id=candidate["candidate_id"],
            )
            return True, rec.latency_ms, batch_acc, None
        except Exception as exc:
            self.telemetry.update_inference_metrics(error_msg=str(exc))
            return False, 0.0, 0.0, str(exc)

    def step(
        self,
        profile: dict[str, Any],
        policy_id: str | None = None,
        log_event: bool = True,
        custom_weights: dict[str, float] | None = None,
        min_val_acc_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate profile, select candidate, verify via InferenceEngine, and log."""
        if not self.candidates:
            raise RuntimeError("No verified candidates in registry. Run train_and_build.py first.")

        policy = policy_id if policy_id in POLICIES else self.active_policy_id
        self.active_policy_id = policy
        self.active_profile_id = str(profile["profile_id"])
        queue_len = int(profile.get("request_queue_length", 1))

        feasible: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for c in self.candidates:
            ok, violations = self.is_feasible(c, profile)
            if float(c["validation_accuracy_pct"]) < min_val_acc_pct:
                ok = False
                violations = [*violations, f"val_acc({c['validation_accuracy_pct']})<{min_val_acc_pct}%"]
            if ok:
                feasible.append(c)
            else:
                rejected.append(
                    {
                        "candidate_id": c["candidate_id"],
                        "precision": c["precision"],
                        "reasons": violations,
                    }
                )

        prev_id = self.active_candidate_id
        prev_candidate = next((c for c in self.candidates if c["candidate_id"] == prev_id), None)

        switch_success = True
        error_message: str | None = None
        selected: dict[str, Any]
        switch_reason: str

        if feasible:
            ranked = sorted(
                feasible,
                key=lambda c: self._score_candidate(c, self.candidates, policy, custom_weights),
                reverse=True,
            )
            best = ranked[0]
            prev_feasible = (
                prev_candidate is not None
                and self.is_feasible(prev_candidate, profile)[0]
                and float(prev_candidate["validation_accuracy_pct"]) >= min_val_acc_pct
            )

            if prev_candidate is None:
                selected = best
                self._steps_since_switch = 0
                switch_reason = (
                    f"Initial selection under {profile['profile_id']} ({policy}): "
                    f"chose {best['candidate_id']}."
                )
            elif best["candidate_id"] == prev_candidate["candidate_id"]:
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"Retained {selected['candidate_id']}; optimal for {profile['profile_id']} ({policy})."
                )
            elif prev_feasible and self._steps_since_switch < self.cooldown_steps:
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"COOLDOWN HOLD on {selected['candidate_id']} "
                    f"(step {self._steps_since_switch}/{self.cooldown_steps}); "
                    f"still feasible under {profile['profile_id']}."
                )
            elif prev_feasible and (
                self._score_candidate(best, self.candidates, policy, custom_weights)
                - self._score_candidate(prev_candidate, self.candidates, policy, custom_weights)
                < self.min_score_delta
            ):
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"HYSTERESIS HOLD on {selected['candidate_id']}; "
                    f"score gain < {self.min_score_delta:.2f}."
                )
            else:
                selected = best
                self._steps_since_switch = 0
                reason_tag = "constraint override" if not prev_feasible else f"policy={policy}"
                switch_reason = (
                    f"Switched {prev_candidate['candidate_id']} -> {best['candidate_id']} "
                    f"({reason_tag} under {profile['profile_id']})."
                )
        else:
            def _violation_score(c: dict[str, Any]) -> float:
                v_lat = max(0.0, (float(c["p95_latency_ms"]) - float(profile["deadline_ms"])) / max(float(profile["deadline_ms"]), 1e-6))
                v_mem = max(0.0, (float(c["tensor_memory_kb"]) - float(profile["memory_budget_kb"])) / max(float(profile["memory_budget_kb"]), 1e-6))
                v_eng = max(0.0, (float(c["energy_per_inference_mj"]) - float(profile["energy_budget_mj"])) / max(float(profile["energy_budget_mj"]), 1e-6))
                return v_lat + v_mem + v_eng

            selected = min(self.candidates, key=_violation_score)
            _, violations = self.is_feasible(selected, profile)
            switch_success = False
            error_message = (
                f"INFEASIBLE: no candidate satisfies {profile['profile_id']} "
                f"(fallback={selected['candidate_id']}; violations={', '.join(violations)})"
            )
            switch_reason = error_message
            self._steps_since_switch = 0

        # Apply and verify via InferenceEngine; roll back if load/verify fails
        verified_ok, live_ms, live_acc, verify_err = self._apply_and_verify(selected, queue_len)
        if not verified_ok:
            switch_success = False
            error_message = f"Switch verification failed for {selected['candidate_id']}: {verify_err}"
            switch_reason = error_message
            if self.last_working_candidate_id:
                fallback = self.registry.get(self.last_working_candidate_id)
                if fallback:
                    selected = fallback
                    _, live_ms, live_acc, _ = self._apply_and_verify(fallback, queue_len)
                    switch_reason += f" | Rolled back to {fallback['candidate_id']}."
        else:
            self.last_working_candidate_id = selected["candidate_id"]

        self.active_candidate_id = selected["candidate_id"]
        tel = self.telemetry.latest()

        event = RuntimeEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            profile_id=str(profile["profile_id"]),
            policy_id=policy,
            cpu_percent=float(tel["cpu_percent"]),
            memory_used_mb=float(tel["ram_used_mb"]),
            memory_available_mb=float(tel["ram_available_mb"]),
            process_rss_mb=float(tel["process_rss_mb"]),
            request_queue_length=queue_len,
            deadline_ms=float(profile["deadline_ms"]),
            memory_budget_kb=float(profile["memory_budget_kb"]),
            energy_budget_mj=float(profile["energy_budget_mj"]),
            previous_candidate_id=prev_id,
            selected_candidate_id=selected["candidate_id"],
            architecture_id=selected["architecture_id"],
            precision=selected["precision"],
            compression_method=selected["compression_method"],
            switch_reason=switch_reason,
            switch_success=switch_success,
            error_message=error_message,
            live_inference_ms=live_ms,
            live_sample_batch_acc_pct=live_acc,
            energy_source=str(selected["energy_source"]),
        )
        event_dict = event.to_dict()
        validate_runtime_event(event_dict)

        if log_event:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.events_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event_dict) + "\n")

        matrix = self.build_feasibility_matrix(
            profile, policy_id=policy, custom_weights=custom_weights, min_val_acc_pct=min_val_acc_pct
        )
        return {
            "event": event_dict,
            "selected_candidate": selected,
            "previous_candidate_id": prev_id,
            "feasible_count": len(feasible),
            "rejected_candidates": rejected,
            "feasibility_matrix": matrix,
            "cooldown_state": {
                "steps_since_switch": self._steps_since_switch,
                "cooldown_steps": self.cooldown_steps,
                "min_score_delta": self.min_score_delta,
            },
            "profile": profile,
        }

    def append_evidence_record(
        self,
        snapshot: dict[str, Any],
        decision: dict[str, Any],
        workload: str = "inference",
        profile_source: str = "live-derived",
        notes: str = "",
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Append one unified evidence record (Page 15 schema) to JSONL and sync CSV."""
        ev = decision["event"]
        rid = run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        inf_ok = bool(ev.get("switch_success"))
        row: dict[str, Any] = {
            "run_id": rid,
            "timestamp_utc": ev["timestamp"],
            "host": snapshot.get("host"),
            "platform": snapshot.get("platform"),
            "workload": workload,
            "profile_source": profile_source,
            "profile_id": ev.get("profile_id"),
            "cpu_percent": snapshot.get("cpu_percent"),
            "memory_percent": snapshot.get("memory_percent"),
            "available_memory_bytes": snapshot.get("available_memory_bytes"),
            "process_rss_bytes": snapshot.get("process_rss_bytes"),
            "cpu_frequency_mhz": snapshot.get("cpu_frequency_mhz"),
            "temperature_c": snapshot.get("temperature_c"),
            "throttle_flag": snapshot.get("throttle_flag"),
            "worker_pid": snapshot.get("worker_pid"),
            "worker_rss_bytes": snapshot.get("worker_rss_bytes"),
            "candidate_before": ev.get("previous_candidate_id"),
            "candidate_after": ev.get("selected_candidate_id"),
            "decision_reason": ev.get("switch_reason"),
            "inference_status": "success" if inf_ok else "failed",
            "latency_ms": ev.get("live_inference_ms"),
            "energy_status": ev.get("energy_source", "estimated"),
            "notes": notes or (ev.get("error_message") or ""),
        }
        self.evidence_path.parent.mkdir(parents=True, exist_ok=True)
        with self.evidence_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.sync_evidence_csv()
        return row

    def sync_evidence_csv(self) -> Path:
        """Regenerate CSV export directly from append-only evidence_log.jsonl for guaranteed parity."""
        self.evidence_csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        if self.evidence_path.exists():
            for line in self.evidence_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        with self.evidence_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(EVIDENCE_FIELDS))
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in EVIDENCE_FIELDS})
        return self.evidence_csv_path

    def recent_evidence(self, limit: int = 40) -> list[dict[str, Any]]:
        if not self.evidence_path.exists():
            return []
        lines = self.evidence_path.read_text(encoding="utf-8").splitlines()
        out: list[dict[str, Any]] = []
        for line in lines[-max(1, min(limit, 500)) :]:
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return list(reversed(out))

    def step_from_live_snapshot(
        self,
        policy_id: str | None = None,
        workload: str = "inference",
        log_event: bool = True,
        snapshot_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one closed-loop decision from a real ResourceSnapshot (live-derived profile)."""
        snapshot = (
            snapshot_override
            if snapshot_override is not None
            else self.telemetry.resource_snapshot(collect_fresh=True)
        )
        live_profile = derive_live_profile(snapshot)
        decision = self.step(live_profile, policy_id=policy_id, log_event=log_event)
        evidence = self.append_evidence_record(
            snapshot=snapshot,
            decision=decision,
            workload=workload,
            profile_source="live-derived",
            notes="; ".join(live_profile.get("trigger_reasons", [])),
        ) if log_event else None
        decision["snapshot"] = snapshot
        decision["profile_source"] = "live-derived"
        decision["evidence"] = evidence
        return decision

    def evaluate_baselines(
        self, profile_sequence: list[dict[str, Any]], policy_id: str = "balanced"
    ) -> list[dict[str, Any]]:
        """Compare Static FP32, Fixed Pruned FP32, Fixed INT8, and SAGE-EDGE Adaptive."""
        if not self.candidates:
            return []

        def _find(cid: str) -> dict[str, Any]:
            return next((c for c in self.candidates if c["candidate_id"] == cid), self.candidates[0])

        static_strategies = [
            ("Static (Full FP32)", _find("mlp_full_fp32")),
            ("Fixed Compression (Pruned FP32)", _find("mlp_prune35_fp32")),
            ("Fixed Precision (Full INT8)", _find("mlp_full_int8_channel")),
        ]

        rows: list[dict[str, Any]] = []
        for name, cand in static_strategies:
            lat_sum = 0.0
            eng_sum = 0.0
            acc_sum = 0.0
            deadline_misses = 0
            mem_violations = 0
            for prof in profile_sequence:
                lat_sum += float(cand["median_latency_ms"])
                eng_sum += float(cand["energy_per_inference_mj"])
                acc_sum += float(cand["test_accuracy_pct"])
                if float(cand["p95_latency_ms"]) > float(prof["deadline_ms"]):
                    deadline_misses += 1
                if float(cand["tensor_memory_kb"]) > float(prof["memory_budget_kb"]):
                    mem_violations += 1
            n = max(1, len(profile_sequence))
            rows.append(
                {
                    "strategy": name,
                    "avg_test_accuracy_pct": round(acc_sum / n, 2),
                    "total_median_latency_ms": round(lat_sum, 4),
                    "total_est_energy_mj": round(eng_sum, 4),
                    "deadline_misses": deadline_misses,
                    "memory_violations": mem_violations,
                    "auto_switches": 0,
                    "energy_source": cand["energy_source"],
                }
            )

        sim = AdaptiveController(
            self.project_root,
            self.telemetry,
            cooldown_steps=self.cooldown_steps,
            min_score_delta=self.min_score_delta,
        )
        lat_sum = 0.0
        eng_sum = 0.0
        acc_sum = 0.0
        deadline_misses = 0
        mem_violations = 0
        switches = 0
        prev_cid: str | None = None
        for prof in profile_sequence:
            res = sim.step(prof, policy_id=policy_id, log_event=False)
            cand = res["selected_candidate"]
            if prev_cid is not None and cand["candidate_id"] != prev_cid:
                switches += 1
            prev_cid = cand["candidate_id"]
            lat_sum += float(cand["median_latency_ms"])
            eng_sum += float(cand["energy_per_inference_mj"])
            acc_sum += float(cand["test_accuracy_pct"])
            if float(cand["p95_latency_ms"]) > float(prof["deadline_ms"]):
                deadline_misses += 1
            if float(cand["tensor_memory_kb"]) > float(prof["memory_budget_kb"]):
                mem_violations += 1
        n = max(1, len(profile_sequence))
        rows.append(
            {
                "strategy": f"SAGE-EDGE Adaptive ({policy_id})",
                "avg_test_accuracy_pct": round(acc_sum / n, 2),
                "total_median_latency_ms": round(lat_sum, 4),
                "total_est_energy_mj": round(eng_sum, 4),
                "deadline_misses": deadline_misses,
                "memory_violations": mem_violations,
                "auto_switches": switches,
                "energy_source": "estimated",
            }
        )
        return rows
