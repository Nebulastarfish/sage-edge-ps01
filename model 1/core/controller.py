"""Self-adaptive, energy-aware runtime controller with verification, cooldown & fallback."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from core.data_contract import RuntimeEvent, validate_runtime_event
from core.inference_engine import InferenceEngine
from core.models import forward_artifact, load_artifact
from core.registry import CandidateRegistry
from core.telemetry import TelemetryCollector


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
        # Tight enough to force a real, manifest-backed switch to the
        # separately benchmarked compact custom candidate in this dataset.
        "deadline_ms": 0.25,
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
        self._last_step_infeasible: bool = False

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

    def measure_candidate_latencies(self, warmup_runs: int = 3, measured_runs: int = 11) -> list[dict[str, Any]]:
        """Measure single-sample latency for each verified artifact on this live host.

        Values are held in the in-memory registry only and never overwrite the
        checked-in manifest's historical benchmark record.
        """
        if self._x_val is None or len(self._x_val) < 1:
            raise RuntimeError("Frozen validation input is unavailable")
        if warmup_runs < 0 or measured_runs < 5:
            raise ValueError("warmup_runs must be >= 0 and measured_runs >= 5")
        sample = self._x_val[:1]
        measured: list[dict[str, Any]] = []
        for candidate in self.candidates:
            artifact = load_artifact(self.project_root / candidate["artifact_path"])
            for _ in range(warmup_runs):
                forward_artifact(artifact, sample)
            values_ms: list[float] = []
            for _ in range(measured_runs):
                started = time.perf_counter()
                forward_artifact(artifact, sample)
                values_ms.append((time.perf_counter() - started) * 1000.0)
            candidate["median_latency_ms"] = round(float(np.median(values_ms)), 5)
            candidate["p95_latency_ms"] = round(float(np.percentile(values_ms, 95)), 5)
            measured.append({
                "candidate_id": candidate["candidate_id"],
                "median_latency_ms": candidate["median_latency_ms"],
                "p95_latency_ms": candidate["p95_latency_ms"],
                "latency_provenance": "measured",
                "batch_size": 1,
                "warmup_runs": warmup_runs,
                "measured_runs": measured_runs,
                "raw_latency_ms": [round(value, 5) for value in values_ms],
            })
        return measured

    def step(
        self,
        profile: dict[str, Any],
        policy_id: str | None = None,
        log_event: bool = True,
        custom_weights: dict[str, float] | None = None,
        min_val_acc_pct: float = 0.0,
        decision_trigger: str = "profile_button",
        latency_provenance: str = "manifest",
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
            # An infeasible profile is an emergency fallback state. On the first
            # feasible profile after it, recover immediately instead of letting
            # the ordinary switch cooldown pin the fallback candidate.
            recovery_override = self._last_step_infeasible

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
                if recovery_override:
                    switch_reason = (
                        "recovery override after infeasible profile: cleared the emergency "
                        f"cooldown; retained {selected['candidate_id']} as optimal for "
                        f"{profile['profile_id']} ({policy})."
                    )
                else:
                    switch_reason = (
                        f"Retained {selected['candidate_id']}; optimal for {profile['profile_id']} ({policy})."
                    )
            elif prev_feasible and not recovery_override and self._steps_since_switch < self.cooldown_steps:
                selected = prev_candidate
                self._steps_since_switch += 1
                switch_reason = (
                    f"COOLDOWN HOLD on {selected['candidate_id']} "
                    f"(step {self._steps_since_switch}/{self.cooldown_steps}); "
                    f"still feasible under {profile['profile_id']}."
                )
            elif prev_feasible and not recovery_override and (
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
                if recovery_override:
                    reason_tag = "recovery override after infeasible profile"
                else:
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

        self._last_step_infeasible = not bool(feasible)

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

        previous_accuracy = float(prev_candidate["test_accuracy_pct"]) if prev_candidate else None
        selected_accuracy = float(selected["test_accuracy_pct"])
        accuracy_delta = round(selected_accuracy - previous_accuracy, 2) if previous_accuracy is not None else None
        if prev_candidate is not None and prev_candidate["candidate_id"] != selected["candidate_id"]:
            previous_p95 = float(prev_candidate["p95_latency_ms"])
            selected_p95 = float(selected["p95_latency_ms"])
            if previous_p95 > float(profile["deadline_ms"]) and selected_p95 <= float(profile["deadline_ms"]):
                switch_reason += (
                    f" Deadline gate: prior p95 {previous_p95:.4f} ms exceeded "
                    f"{float(profile['deadline_ms']):.4f} ms; selected p95 {selected_p95:.4f} ms "
                    f"({latency_provenance} on this host). Held-out test accuracy metadata "
                    f"{previous_accuracy:.2f}% -> {selected_accuracy:.2f}% "
                    f"({accuracy_delta:+.2f} percentage points); this is a dataset score, "
                    "not the live sample's accuracy."
                )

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
            decision_trigger=decision_trigger,
            profile_provenance=str(profile.get("provenance", "simulated")),
            latency_provenance=latency_provenance,
            previous_test_accuracy_pct=previous_accuracy,
            selected_test_accuracy_pct=selected_accuracy,
            accuracy_delta_pp=accuracy_delta,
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
