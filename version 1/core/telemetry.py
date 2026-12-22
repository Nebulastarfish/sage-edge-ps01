"""Real-time host runtime telemetry collector for PC and Raspberry Pi 4."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import threading
import time
from typing import Any

import psutil


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_host_profile() -> dict[str, Any]:
    """Detect OS, CPU architecture, Raspberry Pi model (if any), RAM, and Python."""
    system = platform.system()
    machine = platform.machine()
    processor = platform.processor() or machine
    pi_model: str | None = None

    for candidate in (
        Path("/proc/device-tree/model"),
        Path("/sys/firmware/devicetree/base/model"),
    ):
        if candidate.exists():
            try:
                pi_model = candidate.read_text(encoding="utf-8", errors="ignore").strip("\x00 \n\r")
                break
            except OSError:
                pass

    is_raspberry_pi = bool(pi_model and "raspberry pi" in pi_model.lower())
    is_arm64 = machine.lower() in {"aarch64", "arm64"}
    vm = psutil.virtual_memory()
    freq = psutil.cpu_freq()

    target_label = (
        pi_model
        if is_raspberry_pi
        else f"{system} {platform.release()} ({machine})"
    )

    return {
        "os": system,
        "os_release": platform.release(),
        "machine": machine,
        "processor": processor,
        "python_version": platform.python_version(),
        "logical_cores": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "physical_cores": psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        "total_ram_mb": round(vm.total / (1024 * 1024), 2),
        "cpu_max_freq_mhz": round(freq.max, 1) if freq and freq.max else None,
        "is_raspberry_pi": is_raspberry_pi,
        "is_arm64": is_arm64,
        "fp16_native_alu_warning": is_raspberry_pi or is_arm64,
        "target_label": target_label,
        "provenance": "measured",
    }


def _read_cpu_temperature_c() -> tuple[float | str, str]:
    """Read CPU/SoC temperature when exposed by OS, otherwise return 'unavailable'."""
    if hasattr(psutil, "sensors_temperatures"):
        try:
            temps = psutil.sensors_temperatures()
            if temps:
                for key in ("cpu_thermal", "coretemp", "k10temp", "acpitz"):
                    if key in temps and temps[key]:
                        return round(float(temps[key][0].current), 1), "measured"
                for entries in temps.values():
                    if entries:
                        return round(float(entries[0].current), 1), "measured"
        except Exception:
            pass

    thermal_sysfs = Path("/sys/class/thermal/thermal_zone0/temp")
    if thermal_sysfs.exists():
        try:
            raw = thermal_sysfs.read_text(encoding="utf-8").strip()
            return round(float(raw) / 1000.0, 1), "measured"
        except Exception:
            pass

    return "unavailable", "unavailable"


@dataclass
class TelemetrySample:
    """Single timestamped telemetry reading with explicit provenance."""

    timestamp: str
    device_id: str
    cpu_percent: float
    per_core_percent: list[float]
    cpu_freq_mhz: float | str
    ram_used_mb: float
    ram_available_mb: float
    ram_total_mb: float
    ram_percent: float
    swap_used_mb: float | str
    swap_total_mb: float | str
    swap_percent: float | str
    disk_read_mb_s: float
    disk_write_mb_s: float
    net_sent_kb_s: float
    net_recv_kb_s: float
    cpu_temp_c: float | str
    cpu_temp_provenance: str
    process_rss_mb: float
    thread_count: int
    uptime_s: float
    active_candidate_id: str | None
    active_inference_ms: float | None
    request_queue_length: int
    request_arrival_rate: float
    deadline_misses: int
    throughput_samples_s: float | None
    recent_errors: list[str]
    provenance: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TelemetryCollector:
    """Thread-safe host telemetry collector with a 60-sample rolling ring buffer."""

    def __init__(self, refresh_ms: int = 1000, buffer_size: int = 60) -> None:
        self.refresh_ms = max(250, int(refresh_ms))
        self._buffer: deque[TelemetrySample] = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process(os.getpid())
        self._host_profile = detect_host_profile()

        # Prime cpu_percent counters so first real sample is non-zero accurate.
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)

        self._last_io_ts = time.monotonic()
        try:
            self._last_disk = psutil.disk_io_counters()
        except Exception:
            self._last_disk = None
        try:
            self._last_net = psutil.net_io_counters()
        except Exception:
            self._last_net = None

        self._active_candidate_id: str | None = None
        self._active_inference_ms: float | None = None
        self._request_queue_length: int = 0
        self._request_arrival_rate: float = 0.0
        self._deadline_misses: int = 0
        self._throughput_samples_s: float | None = None
        self._recent_errors: deque[str] = deque(maxlen=15)

    @property
    def host_profile(self) -> dict[str, Any]:
        return dict(self._host_profile)

    def update_inference_metrics(
        self,
        inference_ms: float | None = None,
        queue_length: int | None = None,
        throughput_samples_s: float | None = None,
        active_candidate_id: str | None = None,
        deadline_misses_delta: int = 0,
        request_arrival_rate: float | None = None,
        error_msg: str | None = None,
    ) -> None:
        """Update live inference metrics reported alongside host OS telemetry."""
        with self._lock:
            if active_candidate_id is not None:
                self._active_candidate_id = active_candidate_id
            if inference_ms is not None:
                self._active_inference_ms = round(float(inference_ms), 4)
            if queue_length is not None:
                self._request_queue_length = max(0, int(queue_length))
            if request_arrival_rate is not None:
                self._request_arrival_rate = round(max(0.0, float(request_arrival_rate)), 2)
            if deadline_misses_delta > 0:
                self._deadline_misses += int(deadline_misses_delta)
            if throughput_samples_s is not None:
                self._throughput_samples_s = round(float(throughput_samples_s), 2)
            if error_msg:
                self._recent_errors.append(error_msg)

    def collect_once(self) -> TelemetrySample:
        """Collect one immediate host telemetry sample and append to ring buffer."""
        now_mono = time.monotonic()
        dt = max(now_mono - self._last_io_ts, 1e-3)

        cpu_total = float(psutil.cpu_percent(interval=None))
        per_core = [float(v) for v in psutil.cpu_percent(interval=None, percpu=True)]
        try:
            freq = psutil.cpu_freq()
            cpu_freq_mhz: float | str = (
                round(float(freq.current), 1) if freq and freq.current else "unavailable"
            )
        except Exception:
            cpu_freq_mhz = "unavailable"

        vm = psutil.virtual_memory()
        try:
            sm = psutil.swap_memory()
            swap_used_mb: float | str = round(sm.used / (1024 * 1024), 1)
            swap_total_mb: float | str = round(sm.total / (1024 * 1024), 1)
            swap_percent: float | str = round(float(sm.percent), 1)
            swap_prov = "measured"
        except Exception:
            swap_used_mb = "unavailable"
            swap_total_mb = "unavailable"
            swap_percent = "unavailable"
            swap_prov = "unavailable"

        try:
            disk_now = psutil.disk_io_counters()
        except Exception:
            disk_now = None
        try:
            net_now = psutil.net_io_counters()
        except Exception:
            net_now = None

        disk_read_mb_s = 0.0
        disk_write_mb_s = 0.0
        if disk_now and self._last_disk:
            disk_read_mb_s = max(
                0.0, (disk_now.read_bytes - self._last_disk.read_bytes) / (1024 * 1024 * dt)
            )
            disk_write_mb_s = max(
                0.0, (disk_now.write_bytes - self._last_disk.write_bytes) / (1024 * 1024 * dt)
            )

        net_sent_kb_s = 0.0
        net_recv_kb_s = 0.0
        if net_now and self._last_net:
            net_sent_kb_s = max(
                0.0, (net_now.bytes_sent - self._last_net.bytes_sent) / (1024 * dt)
            )
            net_recv_kb_s = max(
                0.0, (net_now.bytes_recv - self._last_net.bytes_recv) / (1024 * dt)
            )

        self._last_io_ts = now_mono
        self._last_disk = disk_now
        self._last_net = net_now

        cpu_temp, temp_prov = _read_cpu_temperature_c()
        mem_info = self._process.memory_info()
        thread_count = int(self._process.num_threads())
        uptime_s = max(0.0, time.time() - psutil.boot_time())

        with self._lock:
            active_cid = self._active_candidate_id
            inf_ms = self._active_inference_ms
            q_len = self._request_queue_length
            arr_rate = self._request_arrival_rate
            d_misses = self._deadline_misses
            tput = self._throughput_samples_s
            errs = list(self._recent_errors)

        provenance = {
            "cpu_percent": "measured",
            "per_core_percent": "measured",
            "cpu_freq_mhz": "measured" if cpu_freq_mhz != "unavailable" else "unavailable",
            "ram": "measured",
            "swap": swap_prov,
            "disk_io": "measured" if disk_now else "unavailable",
            "network_io": "measured" if net_now else "unavailable",
            "cpu_temp_c": temp_prov,
            "process_rss_mb": "measured",
            "thread_count": "measured",
            "active_inference_ms": "measured" if inf_ms is not None else "unavailable",
            "throughput_samples_s": "measured" if tput is not None else "unavailable",
        }

        sample = TelemetrySample(
            timestamp=_utc_now_iso(),
            device_id=self._host_profile["target_label"],
            cpu_percent=round(cpu_total, 1),
            per_core_percent=[round(v, 1) for v in per_core],
            cpu_freq_mhz=cpu_freq_mhz,
            ram_used_mb=round(vm.used / (1024 * 1024), 1),
            ram_available_mb=round(vm.available / (1024 * 1024), 1),
            ram_total_mb=round(vm.total / (1024 * 1024), 1),
            ram_percent=round(float(vm.percent), 1),
            swap_used_mb=swap_used_mb,
            swap_total_mb=swap_total_mb,
            swap_percent=swap_percent,
            disk_read_mb_s=round(disk_read_mb_s, 3),
            disk_write_mb_s=round(disk_write_mb_s, 3),
            net_sent_kb_s=round(net_sent_kb_s, 2),
            net_recv_kb_s=round(net_recv_kb_s, 2),
            cpu_temp_c=cpu_temp,
            cpu_temp_provenance=temp_prov,
            process_rss_mb=round(mem_info.rss / (1024 * 1024), 2),
            thread_count=thread_count,
            uptime_s=round(uptime_s, 1),
            active_candidate_id=active_cid,
            active_inference_ms=inf_ms,
            request_queue_length=q_len,
            request_arrival_rate=arr_rate,
            deadline_misses=d_misses,
            throughput_samples_s=tput,
            recent_errors=errs,
            provenance=provenance,
        )
        with self._lock:
            self._buffer.append(sample)
        return sample

    def start(self) -> None:
        """Start background telemetry sampling thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.collect_once()

        def _loop() -> None:
            interval_s = self.refresh_ms / 1000.0
            while not self._stop_event.wait(interval_s):
                try:
                    self.collect_once()
                except Exception:
                    # Keep collector resilient; next tick will retry.
                    pass

        self._thread = threading.Thread(
            target=_loop, name="sage-edge-telemetry", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop background telemetry sampling thread."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def latest(self) -> dict[str, Any]:
        """Return latest sample or collect one immediately if empty."""
        with self._lock:
            if self._buffer:
                return self._buffer[-1].to_dict()
        return self.collect_once().to_dict()

    def history(self) -> list[dict[str, Any]]:
        """Return up to 60 rolling samples in chronological order."""
        with self._lock:
            return [s.to_dict() for s in self._buffer]
