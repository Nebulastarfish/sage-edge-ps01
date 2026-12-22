#!/usr/bin/env python3
"""
sage_edge_single.py
Single-file Self-Adaptive, Energy-Aware Edge AI Runtime & Precision Lab (FP32 / FP16 / INT8)
for Raspberry Pi 4 OS Desktop.

Usage:
    python3 sage_edge_single.py        # Opens live Tkinter desktop dashboard (or CLI if no display)
    python3 sage_edge_single.py --cli  # Runs full benchmark + adaptive test in terminal
"""

import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone

import numpy as np

# Optional dependencies with safe fallbacks
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

EVENTS_LOG = "sage_edge_events.jsonl"
BATCH_SIZE = 32
ESTIMATED_ACTIVE_CPU_WATTS = 2.5  # Transparent Pi 4 active CPU increment estimate (NOT metered)


# ---------------------------------------------------------------------------
# System Monitoring (measured via psutil or Linux /proc fallback)
# ---------------------------------------------------------------------------
_prev_cpu_sample = None


def get_system_stats() -> dict:
    """Returns measured CPU%, used RAM MB, and total RAM MB."""
    if HAS_PSUTIL:
        vm = psutil.virtual_memory()
        return {
            "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
            "ram_used_mb": round(vm.used / (1024 ** 2), 1),
            "ram_total_mb": round(vm.total / (1024 ** 2), 1),
            "ram_pct": round(vm.percent, 1),
            "source": "measured (psutil)",
        }

    # Linux /proc fallback
    ram_total_mb, ram_used_mb, ram_pct = 0.0, 0.0, 0.0
    if os.path.exists("/proc/meminfo"):
        mem = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    mem[parts[0].rstrip(":")] = float(parts[1])  # kB
        total_kb = mem.get("MemTotal", 1.0)
        avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0.0))
        used_kb = max(0.0, total_kb - avail_kb)
        ram_total_mb = round(total_kb / 1024.0, 1)
        ram_used_mb = round(used_kb / 1024.0, 1)
        ram_pct = round((used_kb / total_kb) * 100.0, 1)

    global _prev_cpu_sample
    cpu_pct = 0.0
    if os.path.exists("/proc/stat"):
        with open("/proc/stat", "r", encoding="utf-8") as f:
            vals = [float(x) for x in f.readline().split()[1:8]]
        idle = vals[3] + vals[4]
        total = sum(vals)
        if _prev_cpu_sample is not None:
            d_total = max(1.0, total - _prev_cpu_sample[0])
            d_idle = idle - _prev_cpu_sample[1]
            cpu_pct = round(100.0 * (1.0 - d_idle / d_total), 1)
        _prev_cpu_sample = (total, idle)

    return {
        "cpu_pct": cpu_pct,
        "ram_used_mb": ram_used_mb,
        "ram_total_mb": ram_total_mb,
        "ram_pct": ram_pct,
        "source": "measured (/proc)" if os.path.exists("/proc/meminfo") else "unavailable",
    }


# ---------------------------------------------------------------------------
# Quantization & Precision Ops Lab (FP32 / FP16 / INT8)
# ---------------------------------------------------------------------------
def quantize_int8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor quantization into signed INT8 [-127, 127]."""
    max_abs = float(np.max(np.abs(x)))
    scale = (max_abs / 127.0) if max_abs > 0.0 else 1.0
    q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return q, scale


def _measure_op(fn, repeats: int = 5):
    _ = fn()  # Warmup
    times = []
    tracemalloc.start()
    try:
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, float(np.median(times)), float(np.percentile(times, 95)), peak_bytes / 1024.0


def run_precision_ops_lab(matrix_size: int = 256, repeats: int = 5) -> list[dict]:
    """Benchmarks array allocation, type casting, and matrix multiplication."""
    rng = np.random.default_rng(42)
    a32 = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
    b32 = rng.standard_normal((matrix_size, matrix_size)).astype(np.float32)
    ref_c = a32 @ b32
    ref_bytes = a32.nbytes + b32.nbytes

    rows = []

    def add(op, prec, nbytes, med, p95, pkb, mae, max_err, note):
        rows.append({
            "operation": op,
            "precision": prec,
            "mem_kb": round(nbytes / 1024.0, 2),
            "ratio_vs_fp32": round(ref_bytes / max(nbytes, 1), 2),
            "median_ms": round(med, 3),
            "p95_ms": round(p95, 3),
            "peak_alloc_kb": round(pkb, 1),
            "mae": None if mae is None else round(mae, 5),
            "max_err": None if max_err is None else round(max_err, 5),
            "note": note,
        })

    # 1) Array Allocation
    for label, dt in [("FP32", np.float32), ("FP16", np.float16), ("INT8", np.int8)]:
        (x1, x2), med, p95, pkb = _measure_op(
            lambda d=dt: (np.ones((matrix_size, matrix_size), dtype=d), np.ones((matrix_size, matrix_size), dtype=d)),
            repeats,
        )
        add("Array Allocation", label, x1.nbytes + x2.nbytes, med, p95, pkb, None, None, f"2x {matrix_size}x{matrix_size}")

    # 2) Type Casting / Quantization
    _, med, p95, pkb = _measure_op(lambda: (a32.copy(), b32.copy()), repeats)
    add("Type Casting", "FP32", a32.nbytes + b32.nbytes, med, p95, pkb, 0.0, 0.0, "Identity copy")

    (a16, b16), med, p95, pkb = _measure_op(lambda: (a32.astype(np.float16), b32.astype(np.float16)), repeats)
    e16 = np.abs(a16.astype(np.float32) - a32)
    add("Type Casting", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, float(e16.mean()), float(e16.max()), "50% smaller tensor")

    ((a8, sa), (b8, sb)), med, p95, pkb = _measure_op(lambda: (quantize_int8(a32), quantize_int8(b32)), repeats)
    e8 = np.abs(a8.astype(np.float32) * sa - a32)
    add("Type Casting", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, float(e8.mean()), float(e8.max()), "75% smaller tensor")

    # 3) Matrix Multiplication
    _, med, p95, pkb = _measure_op(lambda: a32 @ b32, repeats)
    add("Matrix Multiply", "FP32", a32.nbytes + b32.nbytes, med, p95, pkb, 0.0, 0.0, "Native NEON SIMD")

    c16, med, p95, pkb = _measure_op(lambda: a16 @ b16, repeats)
    me16 = np.abs(c16.astype(np.float32) - ref_c)
    add("Matrix Multiply", "FP16", a16.nbytes + b16.nbytes, med, p95, pkb, float(me16.mean()), float(me16.max()), "Pi 4 lacks FP16 ALU")

    def int8_gemm():
        return (a8.astype(np.int32) @ b8.astype(np.int32)).astype(np.float32) * (sa * sb)

    c8, med, p95, pkb = _measure_op(int8_gemm, repeats)
    me8 = np.abs(c8 - ref_c)
    add("Matrix Multiply", "INT8", a8.nbytes + b8.nbytes, med, p95, pkb, float(me8.mean()), float(me8.max()), "INT32 accumulator")

    return rows


# ---------------------------------------------------------------------------
# Compact Neural Network (Pure NumPy MLP + FP32/FP16/INT8 Variants)
# ---------------------------------------------------------------------------
def load_dataset(seed: int = 42):
    if HAS_SKLEARN:
        digits = load_digits()
        X = (digits.data / 16.0).astype(np.float32)
        y = digits.target.astype(np.int32)
        X_rem, X_test, y_rem, y_test = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_rem, y_rem, test_size=0.25, random_state=seed, stratify=y_rem)
        return X_train, X_val, X_test, y_train, y_val, y_test, "sklearn load_digits (real public dataset)"

    # Explicit synthetic fallback when sklearn is not installed
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((10, 64)).astype(np.float32) * 1.4
    n_per_class = 60
    Xs, ys = [], []
    for cls in range(10):
        Xs.append(centers[cls] + rng.standard_normal((n_per_class, 64)).astype(np.float32) * 0.7)
        ys.append(np.full(n_per_class, cls, dtype=np.int32))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]
    n1, n2 = int(0.6 * len(y)), int(0.8 * len(y))
    return X[:n1], X[n1:n2], X[n2:], y[:n1], y[n1:n2], y[n2:], "synthetic_fallback (install python3-sklearn for digits)"


def train_numpy_mlp(X: np.ndarray, y: np.ndarray, hidden_sizes: tuple[int, ...], epochs: int = 120, lr: float = 0.25):
    rng = np.random.default_rng(42)
    dims = [X.shape[1], *hidden_sizes, 10]
    W = [rng.standard_normal((dims[i], dims[i + 1])).astype(np.float32) * np.sqrt(2.0 / dims[i]) for i in range(len(dims) - 1)]
    b = [np.zeros(dims[i + 1], dtype=np.float32) for i in range(len(dims) - 1)]

    n = len(y)
    y_oh = np.zeros((n, 10), dtype=np.float32)
    y_oh[np.arange(n), y] = 1.0

    for _ in range(epochs):
        acts = [X]
        zs = []
        a = X
        for i in range(len(W)):
            z = a @ W[i] + b[i]
            zs.append(z)
            a = np.maximum(0.0, z) if i < len(W) - 1 else z
            acts.append(a)

        logits = zs[-1] - np.max(zs[-1], axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        dz = (probs - y_oh) / n

        for i in reversed(range(len(W))):
            dw = acts[i].T @ dz
            db = np.sum(dz, axis=0)
            if i > 0:
                dz = (dz @ W[i].T) * (zs[i - 1] > 0.0)
            W[i] -= lr * dw
            b[i] -= lr * db

    return W, b


def build_variant(weights: list[np.ndarray], biases: list[np.ndarray], precision: str) -> dict:
    layers = []
    tensor_bytes = 0
    for w, b in zip(weights, biases):
        if precision == "fp32":
            w32, b32 = w.astype(np.float32), b.astype(np.float32)
            layers.append({"W": w32, "b": b32})
            tensor_bytes += w32.nbytes + b32.nbytes
        elif precision == "fp16":
            w16, b16 = w.astype(np.float16), b.astype(np.float16)
            layers.append({"W": w16, "b": b16})
            tensor_bytes += w16.nbytes + b16.nbytes
        elif precision == "int8":
            wq, sw = quantize_int8(w)
            b32 = b.astype(np.float32)
            layers.append({"W": wq, "sw": sw, "b": b32})
            tensor_bytes += wq.nbytes + b32.nbytes + 4
        else:
            raise ValueError(precision)
    return {"precision": precision, "layers": layers, "tensor_bytes": tensor_bytes}


def predict(model: dict, x: np.ndarray) -> np.ndarray:
    prec = model["precision"]
    layers = model["layers"]
    last = len(layers) - 1

    if prec == "fp32":
        a = x.astype(np.float32, copy=False)
        for i, lyr in enumerate(layers):
            z = a @ lyr["W"] + lyr["b"]
            a = np.maximum(0.0, z) if i < last else z
        return np.argmax(a, axis=1)

    if prec == "fp16":
        a = x.astype(np.float16)
        for i, lyr in enumerate(layers):
            z = np.clip(a @ lyr["W"] + lyr["b"], -65000.0, 65000.0)
            a = np.maximum(np.float16(0.0), z) if i < last else z
        return np.argmax(a, axis=1)

    a = x.astype(np.float32, copy=False)
    for i, lyr in enumerate(layers):
        aq, sa = quantize_int8(a)
        acc = aq.astype(np.int32) @ lyr["W"].astype(np.int32)
        z = acc.astype(np.float32) * (sa * lyr["sw"]) + lyr["b"]
        a = np.maximum(0.0, z) if i < last else z
    return np.argmax(a, axis=1)


# ---------------------------------------------------------------------------
# Self-Adaptive Edge AI Runtime Controller
# ---------------------------------------------------------------------------
class SageEdgeRuntime:
    def __init__(self, cooldown_s: float = 2.0):
        self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test, self.dataset_name = load_dataset()
        self.cooldown_s = cooldown_s
        self.active_id: str | None = None
        self.last_switch_ts = 0.0
        self.events: list[dict] = []
        self.models: dict[str, dict] = {}
        self.candidates: list[dict] = []
        self._build_and_benchmark()
        self.profiles = self._derive_profiles()

    def _build_and_benchmark(self):
        arch_specs = [
            ("mlp_full_128_64", "none", (128, 64)),
            ("mlp_compact_32", "width_pruned", (32,)),
        ]
        batch = self.X_val[:BATCH_SIZE]

        for arch_id, comp, hidden in arch_specs:
            W, b = train_numpy_mlp(self.X_train, self.y_train, hidden)
            for prec in ("fp32", "fp16", "int8"):
                cid = f"{arch_id}_{prec}"
                model = build_variant(W, b, prec)
                self.models[cid] = model

                val_acc = float(np.mean(predict(model, self.X_val) == self.y_val) * 100.0)
                test_acc = float(np.mean(predict(model, self.X_test) == self.y_test) * 100.0)

                _, med_ms, p95_ms, peak_kb = _measure_op(lambda m=model: predict(m, batch), repeats=30)
                est_energy_mj = ESTIMATED_ACTIVE_CPU_WATTS * med_ms

                self.candidates.append({
                    "candidate_id": cid,
                    "architecture_id": arch_id,
                    "compression_level": comp,
                    "precision": prec,
                    "tensor_memory_kb": round(model["tensor_bytes"] / 1024.0, 2),
                    "validation_accuracy_pct": round(val_acc, 2),
                    "test_accuracy_pct": round(test_acc, 2),
                    "median_latency_ms": round(med_ms, 4),
                    "p95_latency_ms": round(p95_ms, 4),
                    "peak_memory_kb": round(peak_kb, 2),
                    "energy_per_inference_mj": round(est_energy_mj, 4),
                    "energy_source": "estimated",
                })

    def _derive_profiles(self) -> dict[str, dict]:
        p95s = sorted(c["p95_latency_ms"] for c in self.candidates)
        mems = sorted(c["tensor_memory_kb"] for c in self.candidates)
        ens = sorted(c["energy_per_inference_mj"] for c in self.candidates)
        return {
            "normal": {"desc": "High headroom; maximize accuracy", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "memory_constrained": {"desc": "Tight RAM cap; forces quantization/compression", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(mems[2], 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "strict_deadline": {"desc": "Strict real-time latency budget", "deadline_ms": round(p95s[1], 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
            "low_energy": {"desc": "Low estimated energy cap", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(ens[1], 4)},
            "extreme_infeasible": {"desc": "Impossible budget -> fallback + error", "deadline_ms": 0.001, "mem_kb": 0.5, "energy_mj": 0.001},
            "recovery_normal": {"desc": "Headroom restored; recover accuracy", "deadline_ms": round(max(p95s) * 2.5, 4), "mem_kb": round(max(mems) * 2.0, 2), "energy_mj": round(max(ens) * 2.5, 4)},
        }

    def _feasible(self, c: dict, p: dict) -> bool:
        return c["p95_latency_ms"] <= p["deadline_ms"] and c["tensor_memory_kb"] <= p["mem_kb"] and c["energy_per_inference_mj"] <= p["energy_mj"]

    def apply_profile(self, profile_id: str, ignore_cooldown: bool = False) -> dict:
        p = self.profiles[profile_id]
        stats = get_system_stats()
        now = time.time()

        feasible = [c for c in self.candidates if self._feasible(c, p)]
        feasible.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"], c["energy_per_inference_mj"]))

        prev = self.active_id
        ok = True
        err = ""

        if not feasible:
            sel = min(self.candidates, key=lambda c: (c["p95_latency_ms"], c["tensor_memory_kb"]))
            ok = False
            err = "No candidate satisfies all constraints."
            reason = f"INFEASIBLE '{profile_id}' -> fallback '{sel['candidate_id']}'"
            self.active_id = sel["candidate_id"]
            self.last_switch_ts = now
        else:
            best = feasible[0]
            curr = next((c for c in self.candidates if c["candidate_id"] == prev), None)
            if curr and self._feasible(curr, p) and (now - self.last_switch_ts) < self.cooldown_s and not ignore_cooldown and best["candidate_id"] != prev:
                sel = curr
                reason = f"COOLDOWN_HOLD '{sel['candidate_id']}' ({self.cooldown_s}s)"
            else:
                sel = best
                if prev != sel["candidate_id"]:
                    self.active_id = sel["candidate_id"]
                    self.last_switch_ts = now
                    reason = f"AUTO_SWITCH {prev or 'INIT'} -> {sel['candidate_id']} ({len(feasible)}/{len(self.candidates)} feasible)"
                else:
                    reason = f"STAY '{sel['candidate_id']}' (optimal feasible)"

        # Live inference using selected candidate
        bx, by = self.X_test[:BATCH_SIZE], self.y_test[:BATCH_SIZE]
        t0 = time.perf_counter()
        preds = predict(self.models[sel["candidate_id"]], bx)
        live_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        live_acc = round(float(np.mean(preds == by) * 100.0), 2)

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "profile_id": profile_id,
            "cpu_percent": stats["cpu_pct"],
            "memory_used_mb": stats["ram_used_mb"],
            "deadline_ms": p["deadline_ms"],
            "energy_budget_mj": p["energy_mj"],
            "selected_candidate_id": sel["candidate_id"],
            "precision": sel["precision"].upper(),
            "switch_reason": reason,
            "switch_success": ok,
            "error_message": err,
            "live_ms": live_ms,
            "live_batch_acc": live_acc,
            "est_energy_mj": sel["energy_per_inference_mj"],
            "energy_source": "estimated",
        }
        self.events.append(event)
        with open(EVENTS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        return event

    def run_scripted_test(self) -> list[dict]:
        seq = ["normal", "memory_constrained", "strict_deadline", "low_energy", "extreme_infeasible", "recovery_normal"]
        return [self.apply_profile(pid, ignore_cooldown=True) for pid in seq]

    def compare_baselines(self) -> list[dict]:
        seq = ["normal", "memory_constrained", "strict_deadline", "low_energy", "recovery_normal"]
        strats = {
            "Static (full FP32)": "mlp_full_128_64_fp32",
            "Fixed Comp (compact FP32)": "mlp_compact_32_fp32",
            "Fixed Prec (full INT8)": "mlp_full_128_64_int8",
            "SAGE-EDGE Adaptive": "ADAPTIVE",
        }
        out = []
        for name, target in strats.items():
            misses, tot_lat, tot_e, accs = 0, 0.0, 0.0, []
            for pid in seq:
                p = self.profiles[pid]
                if target == "ADAPTIVE":
                    feas = [c for c in self.candidates if self._feasible(c, p)]
                    feas.sort(key=lambda c: (-c["validation_accuracy_pct"], c["median_latency_ms"]))
                    c = feas[0] if feas else min(self.candidates, key=lambda x: x["p95_latency_ms"])
                else:
                    c = next(x for x in self.candidates if x["candidate_id"] == target)
                if not self._feasible(c, p):
                    misses += 1
                tot_lat += c["median_latency_ms"]
                tot_e += c["energy_per_inference_mj"]
                accs.append(c["test_accuracy_pct"])
            out.append({
                "strategy": name,
                "avg_acc_pct": round(float(np.mean(accs)), 2),
                "total_lat_ms": round(tot_lat, 3),
                "total_est_mj": round(tot_e, 3),
                "violations": misses,
            })
        return out


# ---------------------------------------------------------------------------
# Terminal Mode (--cli or headless SSH)
# ---------------------------------------------------------------------------
def run_cli():
    print(f"=== SAGE-EDGE Single-File Runtime ({platform.system()} {platform.machine()}) ===")
    st = get_system_stats()
    print(f"RAM: {st['ram_used_mb']} / {st['ram_total_mb']} MB ({st['ram_pct']}%) | CPU: {st['cpu_pct']}% [{st['source']}]")

    print("\n--- 1. FP32 / FP16 / INT8 Precision Operations Lab (256x256) ---")
    for r in run_precision_ops_lab(256, 5):
        print(
            f"{r['operation']:16s} | {r['precision']:4s} | mem={r['mem_kb']:6.1f}KB ({r['ratio_vs_fp32']:.1f}x) | "
            f"med={r['median_ms']:7.3f}ms | peak={r['peak_alloc_kb']:7.1f}KB | mae={r['mae']} | {r['note']}"
        )

    print("\n--- 2. Neural Model Candidates (Energy source: ESTIMATED) ---")
    rt = SageEdgeRuntime()
    print(f"Dataset: {rt.dataset_name}")
    for c in rt.candidates:
        print(
            f"{c['candidate_id']:22s} | val={c['validation_accuracy_pct']:5.2f}% | test={c['test_accuracy_pct']:5.2f}% | "
            f"med={c['median_latency_ms']:.3f}ms | p95={c['p95_latency_ms']:.3f}ms | mem={c['tensor_memory_kb']:5.1f}KB | "
            f"estE={c['energy_per_inference_mj']:.3f}mJ"
        )

    print("\n--- 3. Unattended Automatic Adaptation Test ---")
    for ev in rt.run_scripted_test():
        print(f"[{ev['profile_id']:18s}] -> {ev['selected_candidate_id']:22s} | ok={str(ev['switch_success']):5s} | {ev['switch_reason']}")

    print("\n--- 4. Baseline vs Adaptive Comparison ---")
    for b in rt.compare_baselines():
        print(f"{b['strategy']:26s} | acc={b['avg_acc_pct']:5.2f}% | lat={b['total_lat_ms']:6.3f}ms | estE={b['total_est_mj']:6.3f}mJ | violations={b['violations']}")
    print(f"\nEvents saved to: {EVENTS_LOG}")


# ---------------------------------------------------------------------------
# Desktop Dashboard GUI (Built-in Tkinter — works natively on Pi Desktop!)
# ---------------------------------------------------------------------------
def run_gui():
    import tkinter as tk
    from tkinter import ttk

    rt = SageEdgeRuntime()
    root = tk.Tk()
    root.title("SAGE-EDGE — Self-Adaptive Edge AI Runtime (Raspberry Pi Desktop)")
    root.geometry("1120x690")

    # Top Header + Live CPU/RAM monitor
    hdr = ttk.Frame(root, padding=8)
    hdr.pack(fill="x")
    ttk.Label(hdr, text="SAGE-EDGE Live Edge AI Dashboard", font=("Helvetica", 15, "bold")).pack(side="left")
    sys_lbl = ttk.Label(hdr, text="", font=("Helvetica", 10))
    sys_lbl.pack(side="right")

    bar_frame = ttk.Frame(root, padding=(8, 0, 8, 6))
    bar_frame.pack(fill="x")
    ttk.Label(bar_frame, text="CPU %:").pack(side="left")
    cpu_bar = ttk.Progressbar(bar_frame, length=180, maximum=100)
    cpu_bar.pack(side="left", padx=(4, 16))
    ttk.Label(bar_frame, text="RAM %:").pack(side="left")
    ram_bar = ttk.Progressbar(bar_frame, length=180, maximum=100)
    ram_bar.pack(side="left", padx=(4, 16))
    ttk.Label(bar_frame, text=f"Dataset: {rt.dataset_name} | Energy: estimated (2.5W * latency)", foreground="#555").pack(side="left")

    nb = ttk.Notebook(root)
    nb.pack(fill="both", expand=True, padx=8, pady=6)

    # TAB 1: Live Runtime & Adaptation
    tab1 = ttk.Frame(nb, padding=8)
    nb.add(tab1, text="1. Live Adaptive Runtime")

    ctrl_f = ttk.LabelFrame(tab1, text="Trigger Resource Profile (controller chooses model automatically)", padding=8)
    ctrl_f.pack(fill="x")
    prof_var = tk.StringVar(value="normal")
    prof_cb = ttk.Combobox(ctrl_f, textvariable=prof_var, values=list(rt.profiles.keys()), state="readonly", width=24)
    prof_cb.pack(side="left", padx=4)

    status_var = tk.StringVar(value="Ready — click a button to run automatic adaptation.")
    ttk.Label(tab1, textvariable=status_var, font=("Helvetica", 10, "bold"), padding=(0, 8)).pack(anchor="w")

    ev_cols = ("time", "profile", "selected", "prec", "live_ms", "est_mj", "ok", "reason")
    ev_tree = ttk.Treeview(tab1, columns=ev_cols, show="headings", height=11)
    for col, w in zip(ev_cols, (130, 130, 165, 55, 70, 70, 50, 390)):
        ev_tree.heading(col, text=col.upper())
        ev_tree.column(col, width=w, anchor="w")
    ev_tree.pack(fill="both", expand=True, pady=4)

    def push_event(ev: dict):
        status_var.set(
            f"Active: {ev['selected_candidate_id']} ({ev['precision']}) | Live: {ev['live_ms']} ms | "
            f"Est. Energy: {ev['est_energy_mj']} mJ [estimated] | {ev['switch_reason']}"
        )
        ev_tree.insert("", 0, values=(
            ev["timestamp"][11:19], ev["profile_id"], ev["selected_candidate_id"], ev["precision"],
            ev["live_ms"], ev["est_energy_mj"], "OK" if ev["switch_success"] else "FALLBACK", ev["switch_reason"],
        ))

    ttk.Button(ctrl_f, text="Apply Profile", command=lambda: push_event(rt.apply_profile(prof_var.get()))).pack(side="left", padx=6)

    def run_all_profiles():
        for ev in rt.run_scripted_test():
            push_event(ev)

    ttk.Button(ctrl_f, text="Run Unattended 6-Step Test", command=run_all_profiles).pack(side="left", padx=6)

    # TAB 2: Precision Operations Lab
    tab2 = ttk.Frame(nb, padding=8)
    nb.add(tab2, text="2. FP32 / FP16 / INT8 Ops Lab")

    ops_top = ttk.Frame(tab2)
    ops_top.pack(fill="x", pady=(0, 6))
    ttk.Label(ops_top, text="Matrix Size:").pack(side="left")
    size_var = tk.IntVar(value=256)
    ttk.Combobox(ops_top, textvariable=size_var, values=[128, 256, 384, 512], state="readonly", width=8).pack(side="left", padx=6)

    op_cols = ("operation", "precision", "mem_kb", "ratio", "med_ms", "peak_kb", "mae", "note")
    op_tree = ttk.Treeview(tab2, columns=op_cols, show="headings", height=10)
    for col, w in zip(op_cols, (130, 75, 85, 70, 85, 85, 85, 290)):
        op_tree.heading(col, text=col.upper())
        op_tree.column(col, width=w, anchor="w")
    op_tree.pack(fill="x")

    chart_cv = tk.Canvas(tab2, height=190, bg="white", highlightthickness=1, highlightbackground="#ccc")
    chart_cv.pack(fill="both", expand=True, pady=(8, 0))

    def draw_bars(canvas, items, title, unit):
        canvas.delete("all")
        w = max(canvas.winfo_width(), 800)
        canvas.create_text(14, 16, anchor="w", text=title, font=("Helvetica", 10, "bold"), fill="#222")
        max_v = max((v for _, v, _ in items), default=1.0) or 1.0
        y = 36
        bar_h = 20
        for lbl, val, color in items:
            canvas.create_text(14, y + bar_h // 2, anchor="w", text=lbl, font=("Helvetica", 9), fill="#333")
            bw = int((val / max_v) * (w - 300))
            canvas.create_rectangle(210, y, 210 + max(bw, 2), y + bar_h - 3, fill=color, outline="")
            canvas.create_text(218 + max(bw, 2), y + bar_h // 2, anchor="w", text=f"{val:.2f} {unit}", font=("Helvetica", 9), fill="#111")
            y += bar_h + 4

    def refresh_ops():
        for i in op_tree.get_children():
            op_tree.delete(i)
        rows = run_precision_ops_lab(int(size_var.get()), repeats=5)
        for r in rows:
            op_tree.insert("", "end", values=(
                r["operation"], r["precision"], r["mem_kb"], f"{r['ratio_vs_fp32']}x",
                r["median_ms"], r["peak_alloc_kb"], "-" if r["mae"] is None else r["mae"], r["note"],
            ))
        mm_rows = [r for r in rows if r["operation"] == "Matrix Multiply"]
        colors = {"FP32": "#1d6fa5", "FP16": "#e07a5f", "INT8": "#2a9d8f"}
        items = []
        for r in mm_rows:
            items.append((f"GEMM {r['precision']} (RAM)", r["mem_kb"], colors[r["precision"]]))
            items.append((f"GEMM {r['precision']} (ms)", r["median_ms"], colors[r["precision"]]))
        root.after(50, lambda: draw_bars(chart_cv, items, f"Matrix Multiply ({size_var.get()}x{size_var.get()}) — Memory (KB) & Latency (ms)", ""))

    ttk.Button(ops_top, text="Run Precision Benchmark", command=refresh_ops).pack(side="left", padx=8)

    # TAB 3: Model Manifest & Baseline Comparison
    tab3 = ttk.Frame(nb, padding=8)
    nb.add(tab3, text="3. Candidates & Baselines")

    ttk.Label(tab3, text="Measured Neural Model Candidates (FP32 / FP16 / INT8 x Full / Compact)", font=("Helvetica", 10, "bold")).pack(anchor="w")
    c_cols = ("id", "comp", "prec", "val_acc", "test_acc", "med_ms", "p95_ms", "mem_kb", "est_mj")
    c_tree = ttk.Treeview(tab3, columns=c_cols, show="headings", height=7)
    for col, w in zip(c_cols, (180, 105, 55, 75, 75, 80, 80, 85, 80)):
        c_tree.heading(col, text=col.upper())
        c_tree.column(col, width=w, anchor="w")
    c_tree.pack(fill="x", pady=(4, 12))
    for c in rt.candidates:
        c_tree.insert("", "end", values=(
            c["candidate_id"], c["compression_level"], c["precision"].upper(),
            f"{c['validation_accuracy_pct']}%", f"{c['test_accuracy_pct']}%",
            c["median_latency_ms"], c["p95_latency_ms"], c["tensor_memory_kb"], c["energy_per_inference_mj"],
        ))

    ttk.Label(tab3, text="Strategy Comparison (Identical 5-Step Profile Sequence | Energy: estimated)", font=("Helvetica", 10, "bold")).pack(anchor="w")
    b_cols = ("strategy", "avg_acc", "tot_lat_ms", "tot_est_mj", "violations")
    b_tree = ttk.Treeview(tab3, columns=b_cols, show="headings", height=5)
    for col, w in zip(b_cols, (250, 110, 130, 130, 110)):
        b_tree.heading(col, text=col.upper())
        b_tree.column(col, width=w, anchor="w")
    b_tree.pack(fill="x", pady=4)
    for b in rt.compare_baselines():
        b_tree.insert("", "end", values=(b["strategy"], f"{b['avg_acc_pct']}%", b["total_lat_ms"], b["total_est_mj"], b["violations"]))

    # Live background CPU/RAM update every 1 second
    def tick():
        st = get_system_stats()
        cpu_bar["value"] = st["cpu_pct"]
        ram_bar["value"] = st["ram_pct"]
        sys_lbl.config(text=f"CPU: {st['cpu_pct']:4.1f}% | RAM: {st['ram_used_mb']:.0f}/{st['ram_total_mb']:.0f} MB [{st['source']}]")
        root.after(1000, tick)

    # Auto-populate initial views
    run_all_profiles()
    refresh_ops()
    tick()
    root.mainloop()


if __name__ == "__main__":
    force_cli = "--cli" in sys.argv
    has_display = bool(os.environ.get("DISPLAY")) or platform.system() in ("Windows", "Darwin")
    if force_cli or not has_display:
        run_cli()
    else:
        try:
            run_gui()
        except Exception as exc:
            print(f"[GUI unavailable: {exc}] Falling back to CLI mode...\n")
            run_cli()