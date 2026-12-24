"""Background Prometheus /metrics sidecar and request-window alignment for vLLM."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_METRIC_LINE_RE = re.compile(
    r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)\b"
)

_METRIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage_perc": (
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm_kv_cache_usage_perc",
        "vllm_gpu_cache_usage_perc",
    ),
    "num_requests_running": (
        "vllm:num_requests_running",
        "vllm_num_requests_running",
    ),
    "num_requests_waiting": (
        "vllm:num_requests_waiting",
        "vllm_num_requests_waiting",
    ),
    "prefix_cache_queries_total": (
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_queries",
        "vllm:gpu_prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_queries",
        "vllm_prefix_cache_queries_total",
        "vllm_gpu_prefix_cache_queries_total",
    ),
    "prefix_cache_hits_total": (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_hits",
        "vllm:gpu_prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits",
        "vllm_prefix_cache_hits_total",
        "vllm_gpu_prefix_cache_hits_total",
    ),
    "prompt_tokens_total": (
        "vllm:prompt_tokens_total",
        "vllm_prompt_tokens_total",
    ),
    "generation_tokens_total": (
        "vllm:generation_tokens_total",
        "vllm_generation_tokens_total",
    ),
    "num_preemptions_total": (
        "vllm:num_preemptions_total",
        "vllm_num_preemptions_total",
    ),
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out:  # NaN
        return None
    return out


def parse_vllm_metrics(text: str) -> dict[str, Any]:
    """Parse Prometheus text exposition from vLLM /metrics."""
    samples: dict[str, list[float]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(stripped)
        if match is None:
            continue
        name = match.group(1)
        val = _num(match.group(2))
        if val is None:
            continue
        samples.setdefault(name, []).append(val)
    parsed: dict[str, Any] = {}
    for field, candidates in _METRIC_CANDIDATES.items():
        chosen: str | None = None
        values: list[float] | None = None
        for candidate in candidates:
            if candidate in samples:
                chosen = candidate
                values = samples[candidate]
                break
        if values is None:
            parsed[field] = None
        elif field == "kv_cache_usage_perc":
            parsed[field] = max(values)
        else:
            parsed[field] = sum(values)
        if field == "kv_cache_usage_perc":
            parsed["kv_cache_metric_name"] = chosen
    return parsed


def derive_metrics_url(cfg: dict[str, Any], agent_base_url: str | None = None) -> str:
    """Resolve the vLLM /metrics URL from engine_metrics config or agent base_url."""
    explicit = cfg.get("url")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    base = str(cfg.get("base_url") or agent_base_url or "http://127.0.0.1:8000").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return f"{base}/metrics"


class EngineMetricsSidecar:
    """Background sampler that polls vLLM /metrics into engine_metrics.jsonl."""

    def __init__(
        self,
        out_path: str | Path,
        metrics_url: str,
        interval_ms: float = 150.0,
        timeout_s: float = 3.0,
        api_key: str | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.metrics_url = str(metrics_url)
        self.interval_ms = max(20.0, float(interval_ms))
        self.interval_s = self.interval_ms / 1000.0
        self.timeout_s = max(0.5, float(timeout_s))
        self.api_key = api_key
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._file: Any = None
        self._started = False
        self._t0_mono = 0.0
        self.samples = 0
        self.ok_samples = 0
        self.error_samples = 0
        self._kv_peak: float | None = None
        self._waiting_max: float | None = None
        self._running_max: float | None = None
        self._first_ok: dict[str, Any] | None = None
        self._last_ok: dict[str, Any] | None = None

    def _poll_once(self) -> None:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.metrics_url, headers=headers, method="GET")
        row: dict[str, Any] = {
            "ts": _utc_now(),
            "ts_unix": round(time.time(), 6),
            "elapsed_s": round(time.perf_counter() - self._t0_mono, 4),
            "ok": False,
            "error": None,
        }
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", None) or resp.getcode()
                raw = resp.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            if status != 200:
                row["error"] = f"HTTP {status}"
            else:
                parsed = parse_vllm_metrics(text)
                row.update(parsed)
                row["ok"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"

        with self._lock:
            self.samples += 1
            if row["ok"]:
                self.ok_samples += 1
                kv = _num(row.get("kv_cache_usage_perc"))
                if kv is not None:
                    self._kv_peak = kv if self._kv_peak is None else max(self._kv_peak, kv)
                wait = _num(row.get("num_requests_waiting"))
                if wait is not None:
                    self._waiting_max = wait if self._waiting_max is None else max(self._waiting_max, wait)
                run = _num(row.get("num_requests_running"))
                if run is not None:
                    self._running_max = run if self._running_max is None else max(self._running_max, run)
                if self._first_ok is None:
                    self._first_ok = dict(row)
                self._last_ok = dict(row)
            else:
                self.error_samples += 1
            if self._file is not None:
                self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._file.flush()

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            self._poll_once()

    def start(self) -> None:
        if self._started:
            return
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.out_path.open("w", encoding="utf-8", newline="\n")
        self._t0_mono = time.perf_counter()
        self._started = True
        self._poll_once()
        self._thread = threading.Thread(target=self._loop, name="engine-metrics-sidecar", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if self._started:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=max(1.0, self.timeout_s + 0.5))
            self._poll_once()
            with self._lock:
                if self._file is not None:
                    self._file.close()
                    self._file = None
            self._started = False

        preemptions_delta: int | None = None
        prefix_hit_rate_delta: float | None = None
        if self._first_ok is not None and self._last_ok is not None:
            p0 = _num(self._first_ok.get("num_preemptions_total"))
            p1 = _num(self._last_ok.get("num_preemptions_total"))
            if p0 is not None and p1 is not None:
                preemptions_delta = max(0, int(round(p1 - p0)))
            q0 = _num(self._first_ok.get("prefix_cache_queries_total"))
            q1 = _num(self._last_ok.get("prefix_cache_queries_total"))
            h0 = _num(self._first_ok.get("prefix_cache_hits_total"))
            h1 = _num(self._last_ok.get("prefix_cache_hits_total"))
            if q0 is not None and q1 is not None and h0 is not None and h1 is not None:
                dq = q1 - q0
                dh = h1 - h0
                if dq > 0:
                    prefix_hit_rate_delta = round(max(0.0, min(1.0, dh / dq)), 4)

        return {
            "enabled": True,
            "file": self.out_path.name,
            "metrics_url": self.metrics_url,
            "interval_ms": self.interval_ms,
            "samples": self.samples,
            "ok_samples": self.ok_samples,
            "error_samples": self.error_samples,
            "kv_cache_usage_peak": round(self._kv_peak, 6) if self._kv_peak is not None else None,
            "waiting_max": int(round(self._waiting_max)) if self._waiting_max is not None else None,
            "running_max": int(round(self._running_max)) if self._running_max is not None else None,
            "preemptions_delta": preemptions_delta,
            "prefix_hit_rate_delta": prefix_hit_rate_delta,
        }


def read_engine_metrics(path: str | Path) -> list[dict[str, Any]]:
    """Read valid JSON dict lines from engine_metrics.jsonl."""
    target = Path(path)
    if not target.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def align_request_engine_metrics(
    samples: list[dict[str, Any]],
    started_at_unix: float | None,
    ended_at_unix: float | None,
    *,
    latency_ms: float | None = None,
    ttft_ms: float | None = None,
    completion_tokens: int | None = None,
) -> dict[str, Any]:
    """Align one llm_call request window against engine_metrics.jsonl samples."""
    lat = _num(latency_ms)
    ttft = _num(ttft_ms)
    decode_ms: float | None = round(max(0.0, lat - ttft), 3) if (lat is not None and ttft is not None) else None
    tpot_ms: float | None = None
    if decode_ms is not None and completion_tokens is not None and int(completion_tokens) > 1:
        tpot_ms = round(decode_ms / max(1, int(completion_tokens) - 1), 3)

    ok_samples = [
        s for s in samples
        if s.get("ok") is True and _num(s.get("ts_unix")) is not None
    ]
    matched: list[dict[str, Any]] = []
    if ok_samples and started_at_unix is not None and ended_at_unix is not None:
        lo = float(started_at_unix)
        hi = max(lo, float(ended_at_unix))
        matched = [
            s for s in ok_samples
            if lo <= float(s["ts_unix"]) <= hi
        ]
        if not matched:
            mid = 0.5 * (lo + hi)
            best_dist: float | None = None
            best_sample: dict[str, Any] | None = None
            for s in ok_samples:
                ts = float(s["ts_unix"])
                dist = 0.0 if lo <= ts <= hi else min(abs(ts - lo), abs(ts - hi))
                if dist <= 0.35 and (
                    best_dist is None
                    or dist < best_dist
                    or (dist == best_dist and abs(ts - mid) < abs(float(best_sample["ts_unix"]) - mid))  # type: ignore[index]
                ):
                    best_dist = dist
                    best_sample = s
            if best_sample is not None:
                matched = [best_sample]

    kvs = [v for v in (_num(s.get("kv_cache_usage_perc")) for s in matched) if v is not None]
    waits = [v for v in (_num(s.get("num_requests_waiting")) for s in matched) if v is not None]
    runs = [v for v in (_num(s.get("num_requests_running")) for s in matched) if v is not None]

    return {
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "engine_samples": len(matched),
        "engine_kv_peak_perc": round(max(kvs), 6) if kvs else None,
        "engine_waiting_max": int(round(max(waits))) if waits else None,
        "engine_running_max": int(round(max(runs))) if runs else None,
    }
