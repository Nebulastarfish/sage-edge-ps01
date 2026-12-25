"""Unattended 6-step profile transition test & baseline comparison."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.controller import AdaptiveController, PROFILES
from core.telemetry import TelemetryCollector


def main() -> None:
    telemetry = TelemetryCollector(refresh_ms=500)
    telemetry.start()
    try:
        ctrl = AdaptiveController(PROJECT_ROOT, telemetry)
        seq_keys = [
            "normal",
            "memory_constrained",
            "strict_deadline",
            "low_energy",
            "extreme_infeasible",
            "recovery_normal",
        ]
        print("=== SAGE-EDGE 6-STEP ADAPTATION TEST ===")
        for idx, key in enumerate(seq_keys, start=1):
            res = ctrl.step(
                PROFILES[key], policy_id="balanced", log_event=True,
                decision_trigger="scripted_scenario",
            )
            ev = res["event"]
            print(
                f"[{idx}/6] profile={key:20s} -> selected={ev['selected_candidate_id']:24s} "
                f"({ev['precision']}) | live_ms={ev['live_inference_ms']} | "
                f"ok={ev['switch_success']} | {ev['switch_reason']}"
            )

        print("\n=== BASELINE VS ADAPTIVE COMPARISON ===")
        seq = [PROFILES[k] for k in seq_keys]
        rows = ctrl.evaluate_baselines(seq, policy_id="balanced")
        for r in rows:
            print(
                f"  {r['strategy']:34s} | avg_test={r['avg_test_accuracy_pct']:5.2f}% | "
                f"lat_sum={r['total_median_latency_ms']:7.4f}ms | "
                f"eng_sum={r['total_est_energy_mj']:7.3f}mJ | "
                f"miss={r['deadline_misses']} | mem_viol={r['memory_violations']} | "
                f"switches={r['auto_switches']}"
            )
    finally:
        telemetry.stop()


if __name__ == "__main__":
    main()
