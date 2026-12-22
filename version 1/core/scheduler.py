"""Priority + Earliest-Deadline-First (EDF) workload scheduler with starvation aging."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import time
from typing import Any
import uuid

from core.inference_engine import InferenceEngine
from core.telemetry import TelemetryCollector


@dataclass
class ScheduledTask:
    """Single inference task in the bounded workload queue."""

    task_id: str
    submitted_at: str
    submitted_mono: float
    input_ref: str
    payload: Any
    priority: int  # 1 = high (alert), 2 = normal (telemetry), 3 = low (batch)
    deadline_ms: float
    status: str = "queued"  # queued | completed | error
    selected_candidate: str | None = None
    completed_at: str | None = None
    latency_ms: float | None = None
    deadline_met: bool | None = None
    error: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("payload", None)
        d.pop("submitted_mono", None)
        return d


class WorkloadScheduler:
    """Bounded priority + EDF scheduler with starvation-aging protection."""

    def __init__(
        self,
        engine: InferenceEngine,
        telemetry: TelemetryCollector | None = None,
        max_queue_size: int = 64,
        aging_boost_ms: float = 15.0,
    ) -> None:
        self.engine = engine
        self.telemetry = telemetry
        self.max_queue_size = max_queue_size
        self.aging_boost_ms = aging_boost_ms
        self._queue: list[ScheduledTask] = []
        self._completed: deque[dict[str, Any]] = deque(maxlen=100)

    @property
    def queue_length(self) -> int:
        return len(self._queue)

    def recent_completed(self, limit: int = 30) -> list[dict[str, Any]]:
        items = list(self._completed)
        return list(reversed(items[-limit:]))

    def submit(
        self,
        payload: Any,
        input_ref: str = "sample",
        priority: int = 2,
        deadline_ms: float = 10.0,
    ) -> ScheduledTask:
        """Enqueue an inference task, enforcing bounded queue capacity."""
        if len(self._queue) >= self.max_queue_size:
            raise RuntimeError(f"Workload queue full (max={self.max_queue_size})")
        task = ScheduledTask(
            task_id=uuid.uuid4().hex[:8],
            submitted_at=datetime.now(timezone.utc).isoformat(),
            submitted_mono=time.perf_counter(),
            input_ref=input_ref,
            payload=payload,
            priority=max(1, min(3, int(priority))),
            deadline_ms=float(deadline_ms),
        )
        self._queue.append(task)
        if self.telemetry:
            self.telemetry.update_inference_metrics(queue_length=len(self._queue))
        return task

    def _pick_next_index(self, now_mono: float) -> int:
        """Select next task using effective priority (with starvation aging) then EDF."""
        def _sort_key(idx: int) -> tuple[int, float]:
            t = self._queue[idx]
            wait_ms = (now_mono - t.submitted_mono) * 1000.0
            # Starvation aging: every aging_boost_ms waiting lowers effective priority by 1
            aging_steps = int(wait_ms // self.aging_boost_ms) if self.aging_boost_ms > 0 else 0
            eff_prio = max(0, t.priority - aging_steps)
            return (eff_prio, t.deadline_ms)

        return min(range(len(self._queue)), key=_sort_key)

    def drain(self, standardize: bool = False) -> dict[str, Any]:
        """Execute all queued tasks in Priority + EDF order and return summary stats."""
        t_start = time.perf_counter()
        executed: list[dict[str, Any]] = []
        misses = 0

        while self._queue:
            now_mono = time.perf_counter()
            idx = self._pick_next_index(now_mono)
            task = self._queue.pop(idx)

            rec = self.engine.predict(
                task.payload, input_reference=task.input_ref, standardize=standardize
            )
            elapsed_since_submit_ms = round((time.perf_counter() - task.submitted_mono) * 1000.0, 4)
            task.completed_at = datetime.now(timezone.utc).isoformat()
            task.selected_candidate = rec.candidate_id
            task.latency_ms = rec.latency_ms
            if rec.status == "ok" and rec.latency_ms is not None:
                task.status = "completed"
                task.deadline_met = elapsed_since_submit_ms <= task.deadline_ms
                if not task.deadline_met:
                    misses += 1
            else:
                task.status = "error"
                task.deadline_met = False
                task.error = rec.error_message
                misses += 1

            pub = task.to_public_dict()
            self._completed.append(pub)
            executed.append(pub)

        total_s = max(time.perf_counter() - t_start, 1e-6)
        tput = round(len(executed) / total_s, 2) if executed else 0.0
        if self.telemetry:
            self.telemetry.update_inference_metrics(
                queue_length=0,
                deadline_misses_delta=misses,
                request_arrival_rate=tput,
            )

        return {
            "tasks_executed": len(executed),
            "deadline_miss_count": misses,
            "throughput_tasks_s": tput,
            "tasks": executed,
        }
