"""Trace writing and lightweight resource sampling."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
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
