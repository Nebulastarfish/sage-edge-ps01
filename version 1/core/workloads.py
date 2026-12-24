"""Bounded, allow-listed, stoppable demonstration workloads for SAGE-EDGE.

Safety guarantees:
- Only fixed allow-listed workloads: ``prime``, ``pi_approx``, ``matrix``, ``game``.
- No arbitrary user-supplied Python, shell commands, ``eval``, or dynamic imports.
- Hard upper bounds on input size, wall-clock timeout, and saved output size.
- Compute workloads execute in a child process (``subprocess.Popen`` without shell)
  so ``stop()`` terminates the actual worker PID cleanly and prevents orphans.
- ``game`` is an interactive number-guessing demo, explicitly not a CPU benchmark.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import numpy as np

# Hard safety caps (safe for both laptops and Raspberry Pi 4 4 GB)
PRIME_MAX_LIMIT = 500_000
PI_MAX_ITERATIONS = 10_000_000
MATRIX_MAX_SIZE = 512
MATRIX_MAX_REPEATS = 50
MAX_TIMEOUT_S = 60.0

ALLOWED_WORKLOADS: dict[str, dict[str, Any]] = {
    "prime": {
        "name": "prime",
        "label": "Bounded Prime Generation",
        "kind": "compute_worker",
        "param_name": "limit",
        "default_input": 100_000,
        "min_input": 10,
        "max_input": PRIME_MAX_LIMIT,
        "description": "Counts and returns sample primes up to a bounded integer limit.",
    },
    "pi_approx": {
        "name": "pi_approx",
        "label": "Pi Approximation (Nilakantha series)",
        "kind": "compute_worker",
        "param_name": "iterations",
        "default_input": 1_000_000,
        "min_input": 100,
        "max_input": PI_MAX_ITERATIONS,
        "description": "Bounded series approximation of pi (approximation, not exact decimal digits).",
    },
    "matrix": {
        "name": "matrix",
        "label": "Bounded Matrix Multiplication",
        "kind": "compute_worker",
        "param_name": "size",
        "default_input": 256,
        "min_input": 16,
        "max_input": MATRIX_MAX_SIZE,
        "description": "Deterministic fixed-seed float32 matrix multiplication benchmark workload.",
    },
    "game": {
        "name": "game",
        "label": "Number-Guessing Mini-Game (Interaction Demo)",
        "kind": "interaction_demo",
        "param_name": "max_number",
        "default_input": 100,
        "min_input": 10,
        "max_input": 1000,
        "description": "Interactive demo only — not a CPU stress or throttling benchmark.",
    },
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_workload_request(
    workload: str, input_size: int | None = None, repeats: int = 10, timeout_s: float = 30.0
) -> tuple[str, int, int, float]:
    """Validate workload name and enforce strict upper/lower bounds."""
    name = str(workload).strip().lower()
    if name not in ALLOWED_WORKLOADS:
        raise ValueError(
            f"Unsupported workload {workload!r}. Allowed: {sorted(ALLOWED_WORKLOADS)}"
        )
    spec = ALLOWED_WORKLOADS[name]
    raw_size = spec["default_input"] if input_size is None else int(input_size)
    if raw_size < spec["min_input"] or raw_size > spec["max_input"]:
        raise ValueError(
            f"{name} input_size={raw_size} out of safe bounds "
            f"[{spec['min_input']}, {spec['max_input']}]"
        )
    safe_repeats = max(1, min(MATRIX_MAX_REPEATS, int(repeats))) if name == "matrix" else 1
    if name == "matrix" and (repeats < 1 or repeats > MATRIX_MAX_REPEATS):
        raise ValueError(
            f"matrix repeats={repeats} out of safe bounds [1, {MATRIX_MAX_REPEATS}]"
        )
    safe_timeout = float(timeout_s)
    if safe_timeout <= 0.1 or safe_timeout > MAX_TIMEOUT_S:
        raise ValueError(f"timeout_s={timeout_s} out of safe bounds (0.1, {MAX_TIMEOUT_S}]")
    return name, raw_size, safe_repeats, safe_timeout


def _run_prime_worker(limit: int) -> dict[str, Any]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    bound = int(math.isqrt(limit))
    for p in range(2, bound + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * (((limit - p * p) // p) + 1)
    count = int(sum(sieve))
    first_10 = [i for i in range(2, min(limit + 1, 200)) if sieve[i]][:10]
    last_5: list[int] = []
    for i in range(limit, 1, -1):
        if sieve[i]:
            last_5.append(i)
            if len(last_5) == 5:
                break
    return {
        "method": "sieve_of_eratosthenes",
        "limit": limit,
        "prime_count": count,
        "first_10_primes": first_10,
        "largest_5_primes": list(reversed(last_5)),
    }


def _run_pi_approx_worker(iterations: int) -> dict[str, Any]:
    # Nilakantha series approximation: 3 + 4/(2*3*4) - 4/(4*5*6) + ...
    acc = 3.0
    sign = 1.0
    for k in range(1, iterations + 1):
        n = 2.0 * k
        acc += sign * (4.0 / (n * (n + 1.0) * (n + 2.0)))
        sign = -sign
    return {
        "method": "nilakantha_series_approximation",
        "note": "Approximation via bounded series (not exact decimal-digit generation).",
        "iterations": iterations,
        "pi_approx": round(acc, 12),
        "abs_error_vs_math_pi": round(abs(acc - math.pi), 14),
    }


def _run_matrix_worker(size: int, repeats: int, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((size, size), dtype=np.float32)
    b = rng.standard_normal((size, size), dtype=np.float32)
    checksum = 0.0
    for _ in range(repeats):
        c = a @ b
        checksum += float(c[0, 0])
    return {
        "method": "deterministic_float32_matmul",
        "seed": seed,
        "matrix_size": size,
        "repeats": repeats,
        "approx_flops": int(2 * (size ** 3) * repeats),
        "checksum": round(checksum, 6),
    }


def _worker_main(args: argparse.Namespace) -> int:
    name, size, repeats, _ = validate_workload_request(
        args.workload, args.input_size, args.repeats, args.timeout_s
    )
    t0 = time.perf_counter()
    if name == "prime":
        summary = _run_prime_worker(size)
    elif name == "pi_approx":
        summary = _run_pi_approx_worker(size)
    elif name == "matrix":
        summary = _run_matrix_worker(size, repeats, seed=42)
    else:
        raise ValueError(f"Workload {name!r} does not run in compute worker mode")
    elapsed = round(time.perf_counter() - t0, 4)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "compute_elapsed_s": elapsed}, indent=2),
        encoding="utf-8",
    )
    return 0


class BoundedWorkloadManager:
    """Manages one active bounded child-process workload plus the interactive game demo."""

    def __init__(self, project_root: Path, telemetry: Any = None) -> None:
        self.project_root = project_root
        self.output_dir = project_root / "results" / "workloads"
        self.telemetry = telemetry
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._active: dict[str, Any] | None = None
        self._last_result: dict[str, Any] | None = None
        self._game: dict[str, Any] | None = None
        self._stop_requested = False

    def _set_telemetry_pid(self, pid: int | None) -> None:
        if self.telemetry is not None and hasattr(self.telemetry, "set_worker_pid"):
            self.telemetry.set_worker_pid(pid)

    def _save_run_record(self, record: dict[str, Any]) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"workload_{record['run_id']}.json"
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return path

    def _finalize_locked(
        self, status: str, summary: dict[str, Any] | None = None, error: str | None = None
    ) -> dict[str, Any]:
        assert self._active is not None
        end_iso = _utc_now_iso()
        elapsed_s = round(max(0.0, time.perf_counter() - self._active["_start_mono"]), 4)
        record = {
            "run_id": self._active["run_id"],
            "workload": self._active["workload"],
            "input_size": self._active["input_size"],
            "repeats": self._active["repeats"],
            "pid": self._active["pid"],
            "start_time": self._active["start_time"],
            "end_time": end_iso,
            "elapsed_seconds": elapsed_s,
            "status": status,
            "output_summary": summary,
            "error_message": error,
            "provenance": "measured" if self._active["workload"] != "game" else "demo_only",
        }
        out_path = self._save_run_record(record)
        try:
            rel_out = str(out_path.resolve().relative_to(self.project_root.resolve())).replace("\\", "/")
        except ValueError:
            rel_out = out_path.name
        record["output_file"] = rel_out
        self._last_result = record
        self._active = None
        self._proc = None
        self._set_telemetry_pid(None)
        return record

    def _monitor_worker(self, run_id: str, proc: subprocess.Popen[str], raw_out: Path, timeout_s: float) -> None:
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with self._lock:
            if not self._active or self._active["run_id"] != run_id:
                return
            if self._stop_requested:
                self._finalize_locked("stopped", summary=None, error="Stopped by user request")
            elif timed_out:
                self._finalize_locked("timeout", summary=None, error=f"Exceeded timeout {timeout_s}s")
            elif proc.returncode == 0 and raw_out.exists():
                payload = json.loads(raw_out.read_text(encoding="utf-8"))
                try:
                    raw_out.unlink()
                except OSError:
                    pass
                self._finalize_locked("completed", summary=payload.get("summary"))
            else:
                stderr_txt = ""
                try:
                    if proc.stderr:
                        stderr_txt = proc.stderr.read().strip()[:400]
                except Exception:
                    pass
                self._finalize_locked(
                    "failed",
                    summary=None,
                    error=stderr_txt or f"Worker exited with code {proc.returncode}",
                )

    def start(
        self,
        workload: str,
        input_size: int | None = None,
        repeats: int = 10,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        """Start an allow-listed bounded workload. Rejects invalid/oversized requests."""
        name, safe_size, safe_repeats, safe_timeout = validate_workload_request(
            workload, input_size, repeats, timeout_s
        )
        if name == "game":
            return self.start_game(max_number=safe_size)

        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError(
                    f"Workload {self._active['workload']!r} (pid={self._active['pid']}) is already running; stop it first."
                )
            self._stop_requested = False
            run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
            self.output_dir.mkdir(parents=True, exist_ok=True)
            raw_out = self.output_dir / f".raw_{run_id}.json"

            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                "--workload",
                name,
                "--input-size",
                str(safe_size),
                "--repeats",
                str(safe_repeats),
                "--timeout-s",
                str(safe_timeout),
                "--output",
                str(raw_out),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.project_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                shell=False,
            )
            self._proc = proc
            self._active = {
                "run_id": run_id,
                "workload": name,
                "input_size": safe_size,
                "repeats": safe_repeats,
                "pid": proc.pid,
                "start_time": _utc_now_iso(),
                "_start_mono": time.perf_counter(),
                "timeout_s": safe_timeout,
            }
            self._set_telemetry_pid(proc.pid)

            t = threading.Thread(
                target=self._monitor_worker,
                args=(run_id, proc, raw_out, safe_timeout),
                name=f"sage-workload-{run_id}",
                daemon=True,
            )
            t.start()

            return {
                "run_id": run_id,
                "workload": name,
                "input_size": safe_size,
                "repeats": safe_repeats,
                "pid": proc.pid,
                "start_time": self._active["start_time"],
                "end_time": None,
                "elapsed_seconds": 0.0,
                "status": "running",
                "output_summary": None,
                "error_message": None,
            }

    def stop(self) -> dict[str, Any]:
        """Terminate the active worker process cleanly and wait for exit (no orphans)."""
        with self._lock:
            proc = self._proc
            if proc is None:
                return {"status": "idle", "message": "No workload currently running", "last_result": self._last_result}
            self._stop_requested = True

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with self._lock:
            if self._active is not None:
                rec = self._finalize_locked("stopped", summary=None, error="Stopped by user request")
                return {"status": "stopped", "result": rec}
            return {"status": "stopped", "result": self._last_result}

    def status(self) -> dict[str, Any]:
        with self._lock:
            active_pub = None
            if self._active is not None:
                alive = self._proc is not None and self._proc.poll() is None
                active_pub = {
                    "run_id": self._active["run_id"],
                    "workload": self._active["workload"],
                    "input_size": self._active["input_size"],
                    "repeats": self._active["repeats"],
                    "pid": self._active["pid"],
                    "start_time": self._active["start_time"],
                    "elapsed_seconds": round(max(0.0, time.perf_counter() - self._active["_start_mono"]), 3),
                    "status": "running" if alive else "finishing",
                }
            game_pub = None
            if self._game is not None:
                game_pub = {
                    "run_id": self._game["run_id"],
                    "max_number": self._game["max_number"],
                    "attempts": self._game["attempts"],
                    "solved": self._game["solved"],
                    "note": "Interaction demo only — not a CPU benchmark.",
                }
            return {
                "running": active_pub is not None,
                "active": active_pub,
                "last_result": self._last_result,
                "game": game_pub,
                "allowed_workloads": ALLOWED_WORKLOADS,
            }

    def start_game(self, max_number: int = 100) -> dict[str, Any]:
        n = int(max_number)
        if n < 10 or n > 1000:
            raise ValueError("game max_number must be between 10 and 1000")
        run_id = f"game_{uuid.uuid4().hex[:8]}"
        secret = random.SystemRandom().randint(1, n)
        with self._lock:
            self._game = {
                "run_id": run_id,
                "max_number": n,
                "secret": secret,
                "attempts": 0,
                "solved": False,
                "start_time": _utc_now_iso(),
            }
        return {
            "run_id": run_id,
            "workload": "game",
            "input_size": n,
            "status": "ready",
            "message": f"Pick a number between 1 and {n}. (Interaction demo only — not a CPU benchmark.)",
        }

    def guess_game(self, guess: int) -> dict[str, Any]:
        with self._lock:
            if self._game is None:
                raise RuntimeError("No active game session. Start 'game' first.")
            g = int(guess)
            if g < 1 or g > self._game["max_number"]:
                raise ValueError(f"Guess must be between 1 and {self._game['max_number']}")
            if self._game["solved"]:
                return {
                    "run_id": self._game["run_id"],
                    "result": "already_solved",
                    "attempts": self._game["attempts"],
                    "message": f"Already solved in {self._game['attempts']} attempts. Start a new game to play again.",
                }
            self._game["attempts"] += 1
            secret = self._game["secret"]
            if g < secret:
                hint, result = "Too low — try higher.", "low"
            elif g > secret:
                hint, result = "Too high — try lower.", "high"
            else:
                self._game["solved"] = True
                hint, result = f"Correct in {self._game['attempts']} attempts!", "correct"
            return {
                "run_id": self._game["run_id"],
                "workload": "game",
                "guess": g,
                "result": result,
                "attempts": self._game["attempts"],
                "solved": self._game["solved"],
                "message": hint,
                "note": "Interaction demo only — not a CPU benchmark.",
            }

    def resolve_output_file(self, run_id: str) -> Path | None:
        safe = "".join(ch for ch in run_id if ch.isalnum() or ch in {"_", "-"})
        if not safe or safe != run_id:
            return None
        path = self.output_dir / f"workload_{safe}.json"
        if path.exists() and path.resolve().parent == self.output_dir.resolve():
            return path
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="SAGE-EDGE Bounded Workload Worker")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    return _worker_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
