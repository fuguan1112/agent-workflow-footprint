"""Trace writing and lightweight resource sampling."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:
        return None


PSUTIL = _try_import("psutil")
PYNVML = _try_import("pynvml")
if PYNVML is not None:
    try:
        PYNVML.nvmlInit()
    except Exception:
        PYNVML = None


def env_hash() -> str:
    parts = [sys.version, platform.platform(), platform.machine()]
    if PSUTIL is not None:
        parts.append(f"psutil={PSUTIL.__version__}")
    if PYNVML is not None:
        try:
            parts.append(f"nvml={PYNVML.nvmlSystemGetDriverVersion()}")
        except Exception:
            pass
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


class ResourceSampler:
    """Process-level resource samples.

    ``cpu_pct`` is the CPU-time delta over wall time for this process, expressed
    as percent of one core (so a busy multi-threaded process can exceed 100).
    ``gpu_mem_mb`` is process-level when NVML exposes it; otherwise it is the
    device-wide value and ``resource_scope['gpu_mem']`` says ``device``.
    """

    def __init__(self) -> None:
        self.pid = os.getpid()
        self.proc = None
        self.last_cpu_s: float | None = None
        self.last_wall: float | None = None
        if PSUTIL is not None:
            try:
                self.proc = PSUTIL.Process(self.pid)
                self.last_cpu_s = self._cpu_seconds()
                self.last_wall = time.perf_counter()
            except Exception:
                self.proc = None

    def _cpu_seconds(self) -> float | None:
        if self.proc is None:
            return None
        try:
            times = self.proc.cpu_times()
            return float(times.user + times.system)
        except Exception:
            return None

    def _gpu_mem(self) -> tuple[float | None, str]:
        if PYNVML is None:
            return None, "unavailable"
        try:
            handle = PYNVML.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return None, "unavailable"
        for fn_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            fn = getattr(PYNVML, fn_name, None)
            if fn is None:
                continue
            try:
                for proc in fn(handle):
                    if int(getattr(proc, "pid", -1)) == self.pid:
                        used = getattr(proc, "usedGpuMemory", None)
                        if used:
                            return round(used / 1024 / 1024, 2), "process"
            except Exception:
                pass
        try:
            info = PYNVML.nvmlDeviceGetMemoryInfo(handle)
            return round(info.used / 1024 / 1024, 2), "device"
        except Exception:
            return None, "unavailable"

    def sample(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "cpu_pct": None,
            "rss_mb": None,
            "gpu_mem_mb": None,
            "resource_scope": {
                "cpu": "process",
                "rss": "process",
                "gpu_mem": "unavailable",
            },
            "measurement": {
                "cpu": "cpu_time_delta_over_wall",
                "rss": "process_rss",
                "gpu_mem": "process_or_device",
            },
        }
        now = time.perf_counter()
        cpu_s = self._cpu_seconds()
        if cpu_s is not None and self.last_cpu_s is not None and self.last_wall is not None:
            dt = now - self.last_wall
            if dt > 0:
                data["cpu_pct"] = round((cpu_s - self.last_cpu_s) / dt * 100, 2)
        if cpu_s is not None:
            self.last_cpu_s = cpu_s
            self.last_wall = now
        if self.proc is not None:
            try:
                data["rss_mb"] = round(self.proc.memory_info().rss / 1024 / 1024, 2)
            except Exception:
                pass
        gpu_mb, gpu_scope = self._gpu_mem()
        data["gpu_mem_mb"] = gpu_mb
        data["resource_scope"]["gpu_mem"] = gpu_scope
        return data


class FootprintSampler:
    """Background per-call footprint sampler.

    One instance wraps one tool call: start() takes the baseline, a daemon
    thread samples at 20-50 ms, and stop() returns the per-call footprint.
    CPU is process-tree CPU time over wall time; RSS is the process-tree peak.
    GPU is process-level when NVML exposes it, otherwise device-wide.
    """

    def __init__(self, *, hz: float = 25.0, scope: str = "process_tree", root_pid: int | None = None) -> None:
        self.hz = max(20.0, min(50.0, float(hz or 25.0)))
        self.interval_s = 1.0 / self.hz
        self.scope = str(scope or "process_tree")
        self.pid = int(root_pid or os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._samples = 0
        self._cpu_start_s: float | None = None
        self._cpu_last_s: float | None = None
        self._rss_start_mb: float | None = None
        self._rss_peak_mb: float | None = None
        self._system_peak_mb: float | None = None
        self._gpu_peak_mb: float | None = None
        self._gpu_scope = "unavailable"
        self._sampler_ns = 0
        self._t0 = 0.0
        self._observed = False

    def _procs(self) -> list[Any]:
        if PSUTIL is None:
            return []
        try:
            root = PSUTIL.Process(self.pid)
            return [root, *root.children(recursive=True)]
        except Exception:
            return []

    def _gpu(self) -> tuple[float | None, str]:
        if PYNVML is None:
            return None, "unavailable"
        try:
            handle = PYNVML.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return None, "unavailable"
        for fn_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            fn = getattr(PYNVML, fn_name, None)
            if fn is None:
                continue
            try:
                for proc in fn(handle):
                    if int(getattr(proc, "pid", -1)) == self.pid:
                        used = getattr(proc, "usedGpuMemory", None)
                        if used:
                            return round(used / 1024 / 1024, 2), "process"
            except Exception:
                pass
        try:
            info = PYNVML.nvmlDeviceGetMemoryInfo(handle)
            return round(info.used / 1024 / 1024, 2), "device"
        except Exception:
            return None, "unavailable"

    def _snapshot(self) -> None:
        t0 = time.perf_counter_ns()
        procs = self._procs()
        cpu_s = 0.0
        rss_bytes = 0
        seen = False
        for proc in procs:
            try:
                times = proc.cpu_times()
                cpu_s += float(times.user + times.system)
                rss_bytes += int(proc.memory_info().rss)
                seen = True
            except Exception:
                continue
        system_mb = None
        if PSUTIL is not None:
            try:
                system_mb = round(PSUTIL.virtual_memory().used / 1024 / 1024, 2)
            except Exception:
                system_mb = None
        gpu_mb, gpu_scope = self._gpu()
        rss_mb = round(rss_bytes / 1024 / 1024, 2) if seen else None
        with self._lock:
            if self._cpu_start_s is None:
                self._cpu_start_s = cpu_s
            self._cpu_last_s = cpu_s
            if rss_mb is not None:
                if self._rss_start_mb is None:
                    self._rss_start_mb = rss_mb
                self._rss_peak_mb = rss_mb if self._rss_peak_mb is None else max(self._rss_peak_mb, rss_mb)
            if system_mb is not None:
                self._system_peak_mb = system_mb if self._system_peak_mb is None else max(self._system_peak_mb, system_mb)
            if gpu_mb is not None:
                self._gpu_peak_mb = gpu_mb if self._gpu_peak_mb is None else max(self._gpu_peak_mb, gpu_mb)
                self._gpu_scope = gpu_scope
            self._samples += 1
            self._observed = True
            self._sampler_ns += time.perf_counter_ns() - t0

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._snapshot()

    def start(self) -> "FootprintSampler":
        self._t0 = time.perf_counter()
        self._snapshot()
        self._thread = threading.Thread(target=self._run, name="footprint-sampler", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        duration_ms = round((time.perf_counter() - self._t0) * 1000, 3)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s * 2 + 0.05)
        self._snapshot()
        with self._lock:
            cpu_ms = None
            cpu_pct = None
            if self._cpu_start_s is not None and self._cpu_last_s is not None:
                cpu_ms = round(max(0.0, (self._cpu_last_s - self._cpu_start_s) * 1000), 3)
                if duration_ms > 0:
                    cpu_pct = round(cpu_ms / duration_ms * 100, 2)
            below = duration_ms < (2 * self.interval_s * 1000)
            if PSUTIL is None:
                reason = "psutil_unavailable"
            elif self._samples == 0:
                reason = "no_samples"
            else:
                reason = None
            return {
                "cpu_ms": cpu_ms,
                "cpu_pct": cpu_pct,
                "rss_start_mb": self._rss_start_mb,
                "rss_peak_mb": self._rss_peak_mb,
                "system_mem_used_mb": self._system_peak_mb,
                "gpu_mem_peak_mb": self._gpu_peak_mb,
                "gpu_util_pct": None,
                "sampling_hz": self.hz,
                "samples": self._samples,
                "below_sampling_resolution": below,
                "measurement_method": "psutil_process_tree_20_50ms",
                "resource_scope": {
                    "cpu": "process_tree",
                    "rss": "process_tree",
                    "system_mem": "system",
                    "gpu_mem": self._gpu_scope,
                },
                "duration_ms": duration_ms,
                "sampler_overhead_ms": round(self._sampler_ns / 1e6, 3),
                "reason": reason,
            }


def snapshot_resources() -> dict[str, Any]:
    """Compatibility wrapper; prefer a persistent ``ResourceSampler``."""
    return ResourceSampler().sample()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class TraceWriter:
    """Append-only JSONL writer; one record per event."""

    def __init__(self, run_dir: Path, episode_id: str):
        self.run_dir = Path(run_dir)
        self.episode_id = episode_id
        self.path = self.run_dir / "trace.jsonl"
        self.seq = 0

    def write(self, event: dict[str, Any]) -> dict[str, Any]:
        self.seq += 1
        record = {
            "ts": now_iso(),
            "episode_id": self.episode_id,
            "seq": self.seq,
            **event,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
