"""Trace writing and lightweight resource sampling."""

from __future__ import annotations

import hashlib
import json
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


def snapshot_resources() -> dict[str, Any]:
    """Return a best-effort sample; missing values stay None, never 0."""
    data: dict[str, Any] = {"cpu_pct": None, "rss_mb": None, "gpu_mem_mb": None}
    if PSUTIL is not None:
        try:
            proc = PSUTIL.Process()
            data["cpu_pct"] = proc.cpu_percent(interval=None)
            data["rss_mb"] = round(proc.memory_info().rss / 1024 / 1024, 2)
        except Exception:
            pass
    if PYNVML is not None:
        try:
            handle = PYNVML.nvmlDeviceGetHandleByIndex(0)
            info = PYNVML.nvmlDeviceGetMemoryInfo(handle)
            data["gpu_mem_mb"] = round(info.used / 1024 / 1024, 2)
        except Exception:
            pass
    return data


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
