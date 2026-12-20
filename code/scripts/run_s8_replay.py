"""S8 engine replay client (standard library only).

Upload this file together with the replay_bundle directory to the remote GPU
host and run it from there. Stages:
  preflight  validate /health, /v1/models, tool request, warm prefix hit, reset
  trace      24 fixed S6 trajectories, compressed time, 465 logical requests
  groups     12 S5 schema groups, 1 cold + 3 warm requests each
  pace       4 fixed trajectories replayed at original request offsets
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeGuard

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_MODEL = "Qwen2.5-7B-Instruct"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_METRICS_INTERVAL_MS = 150
STAGES = ("preflight", "trace", "groups", "pace")
WARM_PROMPT_REPEATS = 128
RESULT_STATUSES = ("ok", "skipped_context_overflow", "error")
SSE_DATA_PREFIX = "data:"

_OVERFLOW_MARKERS = (
    "maximum context length",
    "context length",
    "context_length_exceeded",
    "max_model_len",
    "maximum model length",
    "longer than the maximum model length",
    "prompt length",
    "the input length",
    "too many tokens",
)

_METRIC_LINE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{.*\})?\s+(\S+)(?:\s+.*)?$")
_METRIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage_perc": (
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:kv_cache_usage",
    ),
    "num_requests_waiting": ("vllm:num_requests_waiting",),
    "num_requests_running": ("vllm:num_requests_running",),
    "prefix_cache_queries_total": (
        "vllm:prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_queries_total",
    ),
    "prefix_cache_hits_total": (
        "vllm:prefix_cache_hits_total",
        "vllm:gpu_prefix_cache_hits_total",
    ),
}


class ReplayError(RuntimeError):
    """Fatal replay/bundle error (reported and exits nonzero)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_trace_ts(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z")


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"{path}: line {line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ReplayError(f"{path}: line {line_no}: expected a JSON object")
        rows.append(row)
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    root = Path(bundle_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ReplayError(f"bundle manifest missing: {manifest_path}")
    try:
        manifest = _read_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        raise ReplayError(f"cannot read bundle manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ReplayError("bundle manifest must be a JSON object")
    if manifest.get("complete") is False or manifest.get("errors"):
        raise ReplayError(
            "bundle manifest is incomplete; rerun prepare_s8_replay.py and require complete=true / errors=[]"
        )
    traces_path = root / "traces.jsonl"
    groups_path = root / "groups.jsonl"
    if not traces_path.is_file() or not groups_path.is_file():
        raise ReplayError("bundle must contain traces.jsonl and groups.jsonl")
    traces = _read_jsonl(traces_path)
    groups = _read_jsonl(groups_path)
    expected_runs = manifest.get("selected_runs")
    expected_calls = manifest.get("llm_calls")
    expected_groups = manifest.get("groups")
    if not _is_int(expected_runs) or not _is_int(expected_calls) or not _is_int(expected_groups):
        raise ReplayError("bundle manifest must define selected_runs, llm_calls and groups as integers")
    if len(traces) != expected_runs:
        raise ReplayError(
            f"bundle trace count mismatch: manifest={expected_runs}, file={len(traces)}"
        )
    total_calls = 0
    for trace in traces:
        run_id = trace.get("run_id")
        calls = trace.get("calls")
        if not isinstance(run_id, str) or not run_id:
            raise ReplayError("bundle trace missing run_id")
        if not isinstance(calls, list):
            raise ReplayError(f"bundle trace {run_id}: calls must be a list")
        total_calls += len(calls)
        for call in calls:
            if not isinstance(call, dict):
                raise ReplayError(f"bundle trace {run_id}: call must be an object")
            messages = call.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ReplayError(f"bundle trace {run_id}: call has no messages")
            tools_count = call.get("tools_count")
            tools = call.get("tools")
            if _is_int(tools_count) and tools_count > 0:
                if not isinstance(tools, list) or len(tools) != tools_count:
                    raise ReplayError(
                        f"bundle trace {run_id}: tools_count={tools_count} but tools list is missing/mismatched"
                    )
    if total_calls != expected_calls:
        raise ReplayError(
            f"bundle llm_call count mismatch: manifest={expected_calls}, traces={total_calls}"
        )
    if len(groups) != expected_groups:
        raise ReplayError(
            f"bundle group count mismatch: manifest={expected_groups}, file={len(groups)}"
        )
    for group in groups:
        group_id = group.get("group_id")
        if not isinstance(group_id, str) or not group_id:
            raise ReplayError("bundle group missing group_id")
        messages = group.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ReplayError(f"bundle group {group_id}: messages missing")
        tools_count = group.get("tools_count")
        if _is_int(tools_count) and tools_count > 0:
            tools = group.get("tools")
            if not isinstance(tools, list) or len(tools) != tools_count:
                raise ReplayError(f"bundle group {group_id}: tools missing/mismatched")
    return {"manifest": manifest, "traces": traces, "groups": groups}


def _is_context_overflow(status_code: int | None, text: str) -> bool:
    if status_code is not None and status_code not in (400, 413, 422, 200):
        return False
    lower = text.lower()
    return any(marker in lower for marker in _OVERFLOW_MARKERS)


def _iter_sse_data(response: Any):
    data_lines: list[str] = []
    while True:
        raw = response.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        line = line.rstrip("\r\n")
        if line == "":
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if not line.startswith(SSE_DATA_PREFIX):
            continue
        value = line[len(SSE_DATA_PREFIX):]
        if value.startswith(" "):
            value = value[1:]
        data_lines.append(value)
    if data_lines:
        yield "\n".join(data_lines)


def _extract_usage(usage: dict[str, Any]) -> dict[str, int | None]:
    cached: int | None = None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        cached = _int_or_none(details.get("cached_tokens"))
    if cached is None:
        cached = _int_or_none(usage.get("cached_tokens"))
    return {
        "prompt_tokens": _int_or_none(usage.get("prompt_tokens")),
        "completion_tokens": _int_or_none(usage.get("completion_tokens")),
        "total_tokens": _int_or_none(usage.get("total_tokens")),
        "cached_tokens": cached,
    }


class ReplayClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        api_key: str | None = None,
        opener: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.api_key = api_key if api_key is not None else os.environ.get("VLLM_API_KEY")
        self._opener = opener if opener is not None else urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

    def clone(self) -> "ReplayClient":
        return ReplayClient(
            self.base_url, model=self.model, timeout_s=self.timeout_s, api_key=self.api_key
        )

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request_text(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        timeout: float = 30.0,
    ) -> tuple[int | None, str, str | None]:
        url = self.base_url + path
        headers = self._headers(json_body=body is not None)
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout) as response:
                status = _int_or_none(getattr(response, "status", None))
                if status is None:
                    status = _int_or_none(response.getcode())
                raw = response.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                return status, text, None
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            except Exception:
                text = ""
            return exc.code, text, None
        except Exception as exc:
            return None, "", f"{type(exc).__name__}: {exc}"

    def reset_prefix_cache(self) -> str:
        status, text, error = self.request_text("POST", "/reset_prefix_cache", body=b"", timeout=30.0)
        if error is not None:
            raise ReplayError(f"reset_prefix_cache request failed: {error}")
        if status != 200:
            raise ReplayError(
                f"reset_prefix_cache returned HTTP {status}: {text.strip()[:500]}"
            )
        return text.strip()

    def chat_stream(
        self,
        messages: list[Any],
        tools: list[Any] | None = None,
        max_tokens: int = 1,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = self._headers(json_body=True)
        headers["Accept"] = "text/event-stream"
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=data, headers=headers, method="POST"
        )
        result: dict[str, Any] = {
            "status": "error",
            "http_status": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
            "prefix_hit_ratio": None,
            "ttft_ms": None,
            "first_token_ttft_ms": None,
            "latency_ms": None,
            "response_id": None,
            "error": None,
            "first_chunk_role_only": None,
            "first_chunk_has_content": None,
            "ttft_scope": None,
            "usage_received": False,
            "usage_only_chunks_ignored": 0,
            "malformed_sse_chunks": 0,
        }
        response: Any = None
        start = time.perf_counter()
        try:
            response = self._opener.open(req, timeout=self.timeout_s)
            status = _int_or_none(getattr(response, "status", None))
            if status is None:
                status = _int_or_none(response.getcode())
            result["http_status"] = status
            if status is not None and status != 200:
                raw = response.read()
                text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                result["error"] = text
                result["status"] = (
                    "skipped_context_overflow" if _is_context_overflow(status, text) else "error"
                )
            else:
                first_choice_seen = False
                first_token_seen = False
                stream_error = False
                for payload in _iter_sse_data(response):
                    if payload.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        result["malformed_sse_chunks"] += 1
                        continue
                    if not isinstance(chunk, dict):
                        result["malformed_sse_chunks"] += 1
                        continue
                    now = time.perf_counter()
                    chunk_id = chunk.get("id")
                    if isinstance(chunk_id, str) and chunk_id:
                        result["response_id"] = chunk_id
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        result.update(_extract_usage(usage))
                        result["usage_received"] = True
                    error_value = chunk.get("error")
                    if error_value is not None:
                        if isinstance(error_value, dict):
                            message = error_value.get("message")
                            error_text = str(message) if message else json.dumps(
                                error_value, ensure_ascii=False
                            )
                        else:
                            error_text = str(error_value)
                        result["error"] = error_text
                        result["status"] = (
                            "skipped_context_overflow"
                            if _is_context_overflow(200, error_text)
                            else "error"
                        )
                        stream_error = True
                        break
                    choices = chunk.get("choices")
                    if not isinstance(choices, list) or not choices:
                        if isinstance(usage, dict):
                            result["usage_only_chunks_ignored"] += 1
                        continue
                    choice0 = choices[0] if isinstance(choices[0], dict) else {}
                    delta = choice0.get("delta")
                    delta_dict = delta if isinstance(delta, dict) else {}
                    has_content = any(
                        delta_dict.get(key) not in (None, "")
                        for key in ("content", "tool_calls", "reasoning_content", "reasoning")
                    )
                    if not first_choice_seen:
                        first_choice_seen = True
                        result["ttft_ms"] = round((now - start) * 1000.0, 3)
                        result["first_chunk_role_only"] = not has_content
                        result["first_chunk_has_content"] = has_content
                        result["ttft_scope"] = (
                            "first_choice_chunk_role_only" if not has_content else "first_choice_chunk"
                        )
                    if has_content and not first_token_seen:
                        first_token_seen = True
                        result["first_token_ttft_ms"] = round((now - start) * 1000.0, 3)
                if stream_error:
                    pass
                elif not first_choice_seen:
                    result["status"] = "error"
                    result["error"] = (
                        f"stream ended without a choice chunk (malformed_sse_chunks="
                        f"{result['malformed_sse_chunks']})"
                    )
                else:
                    result["status"] = "ok"
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read()
                error_text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            except Exception:
                error_text = ""
            result["http_status"] = exc.code
            result["error"] = error_text or str(exc)
            result["status"] = (
                "skipped_context_overflow"
                if _is_context_overflow(exc.code, error_text)
                else "error"
            )
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["status"] = "error"
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
            result["latency_ms"] = round((time.perf_counter() - start) * 1000.0, 3)
            prompt_tokens = result.get("prompt_tokens")
            cached_tokens = result.get("cached_tokens")
            if (
                isinstance(prompt_tokens, (int, float))
                and prompt_tokens > 0
                and isinstance(cached_tokens, (int, float))
            ):
                result["prefix_hit_ratio"] = cached_tokens / prompt_tokens
        return result


def parse_vllm_metrics(text: str) -> dict[str, Any]:
    samples: dict[str, list[float]] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(stripped)
        if match is None:
            continue
        name = match.group(1)
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        samples.setdefault(name, []).append(value)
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
        if field == "prefix_cache_queries_total":
            parsed["prefix_cache_queries_metric_name"] = chosen
        if field == "prefix_cache_hits_total":
            parsed["prefix_cache_hits_metric_name"] = chosen
    return parsed


class MetricsSampler:
    def __init__(
        self,
        client: ReplayClient,
        path: Path,
        interval_s: float,
        stage: str,
        poll_timeout_s: float = 5.0,
    ) -> None:
        self.client = client
        self.path = path
        self.interval_s = max(0.005, float(interval_s))
        self.stage = stage
        self.poll_timeout_s = poll_timeout_s
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._file: Any = None
        self._lock = threading.Lock()
        self._started = False
        self._stage_started_mono = 0.0
        self.samples = 0
        self.ok_samples = 0
        self.errors = 0

    def start(self) -> None:
        if self._started:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", newline="\n")
        self._started = True
        self._stage_started_mono = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, name="s8-metrics", daemon=True)
        self._thread.start()

    def _poll(self) -> None:
        status, text, error = self.client.request_text(
            "GET", "/metrics", timeout=self.poll_timeout_s
        )
        row: dict[str, Any] = {
            "ts": utc_now(),
            "ts_unix": time.time(),
            "stage": self.stage,
            "elapsed_s": round(time.perf_counter() - self._stage_started_mono, 4),
            "ok": False,
            "error": None,
        }
        if error is not None or status != 200:
            row["error"] = error or f"HTTP {status}"
            self.errors += 1
        else:
            row.update(parse_vllm_metrics(text))
            row["ok"] = True
            self.ok_samples += 1
        self.samples += 1
        with self._lock:
            if self._file is not None:
                self._file.write(json.dumps(row, ensure_ascii=False) + "\n")
                self._file.flush()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._poll()
            self._stop_event.wait(self.interval_s)

    def stop(self) -> None:
        if not self._started:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._poll()
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
        self._started = False

    def summary(self) -> dict[str, Any]:
        return {
            "file": str(self.path),
            "interval_ms": round(self.interval_s * 1000.0, 3),
            "samples": self.samples,
            "ok_samples": self.ok_samples,
            "errors": self.errors,
        }


def _safe_chat(
    client: ReplayClient,
    messages: list[Any],
    tools: list[Any] | None,
 ) -> dict[str, Any]:
    try:
        return client.chat_stream(messages, tools=tools, max_tokens=1, temperature=0.0)
    except Exception as exc:
        return {
            "status": "error",
            "http_status": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "cached_tokens": None,
            "prefix_hit_ratio": None,
            "ttft_ms": None,
            "first_token_ttft_ms": None,
            "latency_ms": None,
            "response_id": None,
            "error": f"{type(exc).__name__}: {exc}",
            "first_chunk_role_only": None,
            "first_chunk_has_content": None,
            "ttft_scope": None,
            "usage_received": False,
            "usage_only_chunks_ignored": 0,
            "malformed_sse_chunks": 0,
        }


def _base_result_fields(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "prompt_tokens": result.get("prompt_tokens"),
        "cached_tokens": result.get("cached_tokens"),
        "prefix_hit_ratio": result.get("prefix_hit_ratio"),
        "ttft_ms": result.get("ttft_ms"),
        "latency_ms": result.get("latency_ms"),
        "response_id": result.get("response_id"),
        "error": result.get("error"),
        "http_status": result.get("http_status"),
        "first_chunk_role_only": result.get("first_chunk_role_only"),
        "first_chunk_has_content": result.get("first_chunk_has_content"),
        "ttft_scope": result.get("ttft_scope"),
        "first_token_ttft_ms": result.get("first_token_ttft_ms"),
    }


def _empty_counts() -> dict[str, int]:
    return {status: 0 for status in RESULT_STATUSES}


def _count_status(counts: dict[str, Any], result: dict[str, Any]) -> None:
    status = result.get("status")
    if isinstance(status, str) and status in counts:
        counts[status] = int(counts[status]) + 1
    else:
        counts["error"] = int(counts["error"]) + 1


def _metric_summary(sampler: MetricsSampler | None, interval_ms: float) -> dict[str, Any]:
    if sampler is None:
        return {
            "file": None,
            "interval_ms": interval_ms,
            "samples": 0,
            "ok_samples": 0,
            "errors": 0,
            "note": "no --metrics-file provided; no /metrics sampling performed",
        }
    return sampler.summary()


def _client_env() -> dict[str, Any]:
    return {"python": sys.version, "platform": platform.platform()}


def _detect_model_revision(
    model_revision: str | None, model_path: str | None
 ) -> tuple[str | None, str]:
    if model_revision:
        return model_revision, "cli --model-revision"
    if not model_path:
        return None, "not provided; pass --model-revision or --model-path"
    root = Path(model_path)
    try:
        config_path = root / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if isinstance(config, dict) and isinstance(config.get("_commit_hash"), str):
                return config["_commit_hash"], f"config.json _commit_hash ({config_path})"
    except (OSError, json.JSONDecodeError):
        pass
    metadata_dir = root / ".cache" / "huggingface" / "download"
    if metadata_dir.is_dir():
        for metadata in sorted(metadata_dir.glob("*.metadata")):
            try:
                for line in metadata.read_text(encoding="utf-8-sig").splitlines():
                    candidate = line.strip()
                    if re.match(r"^[0-9a-f]{40}$", candidate):
                        return candidate, f"huggingface metadata ({metadata})"
            except OSError:
                continue
    return None, f"no revision found under {root}; pass --model-revision explicitly"


def _collect_nvidia_smi() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "output": None, "error": "nvidia-smi not found in PATH"}
    try:
        completed = subprocess.run(
            [executable],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except Exception as exc:
        return {"available": False, "output": None, "error": f"{type(exc).__name__}: {exc}"}
    output = (completed.stdout or "") + (("\n" + completed.stderr) if completed.stderr else "")
    if completed.returncode != 0:
        return {
            "available": False,
            "output": output,
            "error": f"nvidia-smi exit code {completed.returncode}",
        }
    return {"available": True, "output": output, "error": None}


def _collect_environment(
    client: ReplayClient,
    served_models: list[str],
    max_model_len: int | None,
    max_model_len_source: str | None,
    model_revision: str | None,
    model_path: str | None,
    include_system_env: bool,
 ) -> dict[str, Any]:
    revision, revision_source = _detect_model_revision(model_revision, model_path)
    version_status, version_text, version_error = client.request_text(
        "GET", "/version", timeout=10.0
    )
    vllm_version: str | None = None
    if version_status == 200 and version_error is None:
        raw_version = version_text.strip()
        try:
            decoded = json.loads(raw_version)
        except json.JSONDecodeError:
            vllm_version = raw_version or None
        else:
            if isinstance(decoded, str):
                vllm_version = decoded
            elif isinstance(decoded, dict) and isinstance(decoded.get("version"), str):
                vllm_version = decoded["version"]
            else:
                vllm_version = raw_version or None
    if include_system_env:
        nvidia_smi = _collect_nvidia_smi()
    else:
        nvidia_smi = {"available": False, "output": None, "error": "disabled for this test run"}
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "nvidia_smi": nvidia_smi,
        "vllm_version": vllm_version,
        "vllm_version_status": version_status,
        "vllm_version_error": version_error,
        "served_models": served_models,
        "model_revision": revision,
        "model_revision_source": revision_source,
        "model_path": model_path,
        "max_model_len": max_model_len,
        "max_model_len_source": max_model_len_source,
    }


def _slim_chat(result: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "status",
        "http_status",
        "prompt_tokens",
        "cached_tokens",
        "prefix_hit_ratio",
        "ttft_ms",
        "latency_ms",
        "response_id",
        "error",
        "first_chunk_role_only",
        "ttft_scope",
    )
    return {key: result.get(key) for key in keys}


def run_preflight(
    client: ReplayClient,
    bundle: dict[str, Any],
    out_path: str | Path,
    model_revision: str | None = None,
    model_path: str | None = None,
    max_model_len_override: int | None = None,
    include_system_env: bool = True,
 ) -> dict[str, Any]:
    started_at = utc_now()
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    required = (
        "health",
        "models",
        "reset_prefix_cache",
        "tools_request",
        "warm_cache",
    )
    served_models: list[str] = []
    max_model_len: int | None = max_model_len_override
    max_model_len_source: str | None = (
        "cli --max-model-len" if max_model_len_override is not None else None
    )
    expected_model = client.model

    health_status, health_text, health_error = client.request_text("GET", "/health", timeout=30.0)
    health_ok = health_error is None and health_status == 200
    checks["health"] = {
        "ok": health_ok,
        "status_code": health_status,
        "response_text": health_text.strip()[:500],
        "error": health_error if health_error else (None if health_ok else f"HTTP {health_status}"),
    }
    if not health_ok:
        errors.append(f"health check failed: {checks['health']['error']}")
        for name in required[1:]:
            checks[name] = {"ok": False, "skipped": True, "reason": "health check failed"}
    else:
        models_status, models_text, models_error = client.request_text(
            "GET", "/v1/models", timeout=30.0
        )
        models_ok = False
        models_detail: Any = None
        if models_error is None and models_status == 200:
            try:
                models_detail = json.loads(models_text)
            except json.JSONDecodeError as exc:
                models_error = f"invalid JSON: {exc.msg}"
        elif models_error is None:
            models_error = f"HTTP {models_status}: {models_text.strip()[:300]}"
        if models_detail is not None:
            data = models_detail.get("data") if isinstance(models_detail, dict) else None
            if isinstance(data, list):
                for entry in data:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                        served_models.append(entry["id"])
                        if entry["id"] == expected_model:
                            entry_max = _int_or_none(entry.get("max_model_len"))
                            if entry_max is not None and max_model_len_override is None:
                                max_model_len = entry_max
                                max_model_len_source = "/v1/models"
            if max_model_len_override is None and max_model_len is None:
                root_max = (
                    _int_or_none(models_detail.get("max_model_len"))
                    if isinstance(models_detail, dict)
                    else None
                )
                if root_max is not None:
                    max_model_len = root_max
                    max_model_len_source = "/v1/models"
            if expected_model not in served_models:
                models_error = (
                    f"expected model {expected_model!r} not found in /v1/models served={served_models}"
                )
            else:
                models_ok = True
        checks["models"] = {
            "ok": models_ok,
            "status_code": models_status,
            "served_models": served_models,
            "expected_model": expected_model,
            "max_model_len": max_model_len,
            "max_model_len_source": max_model_len_source,
            "error": None if models_ok else models_error,
        }
        if not models_ok:
            errors.append(f"models check failed: {models_error}")
            for name in required[2:]:
                checks[name] = {"ok": False, "skipped": True, "reason": "models check failed"}
        else:
            reset_ok = False
            reset_response: str | None = None
            reset_error: str | None = None
            try:
                reset_response = client.reset_prefix_cache()
                reset_ok = True
            except Exception as exc:
                reset_error = str(exc)
            checks["reset_prefix_cache"] = {
                "ok": reset_ok,
                "response": reset_response,
                "error": reset_error,
            }
            if not reset_ok:
                errors.append(f"reset_prefix_cache check failed: {reset_error}")
                for name in required[3:]:
                    checks[name] = {
                        "ok": False,
                        "skipped": True,
                        "reason": "reset_prefix_cache check failed",
                    }
            else:
                tools_source: dict[str, Any] | None = None
                tools_payload: list[Any] | None = None
                for trace in bundle["traces"]:
                    if tools_payload is not None:
                        break
                    for call in trace.get("calls", []):
                        tools = call.get("tools")
                        tools_count = call.get("tools_count")
                        if (
                            isinstance(tools, list)
                            and tools
                            and isinstance(tools_count, int)
                            and tools_count > 0
                        ):
                            tools_source = {
                                "run_id": trace.get("run_id"),
                                "seq": call.get("seq"),
                                "tools_count": tools_count,
                            }
                            tools_payload = tools
                            break
                if tools_payload is None:
                    checks["tools_request"] = {
                        "ok": False,
                        "error": "bundle contains no request with tools",
                    }
                    errors.append("tools_request check failed: bundle contains no request with tools")
                else:
                    tools_result = _safe_chat(
                        client,
                        [{"role": "user", "content": "Reply with the single word: ok."}],
                        tools_payload,
                    )
                    tools_ok = tools_result.get("status") == "ok"
                    checks["tools_request"] = {
                        "ok": tools_ok,
                        "source": tools_source,
                        **_slim_chat(tools_result),
                    }
                    if not tools_ok:
                        errors.append(
                            f"tools_request check failed: {tools_result.get('error') or tools_result.get('status')}"
                        )

                reset_ok_2 = True
                reset_error_2: str | None = None
                try:
                    client.reset_prefix_cache()
                except Exception as exc:
                    reset_ok_2 = False
                    reset_error_2 = str(exc)
                warm_prompt = " ".join(
                    ["The quick brown fox jumps over the lazy dog."] * WARM_PROMPT_REPEATS
                )
                warm_messages = [{"role": "user", "content": warm_prompt}]
                if not reset_ok_2:
                    checks["warm_cache"] = {
                        "ok": False,
                        "error": f"reset before warm-cache check failed: {reset_error_2}",
                    }
                    errors.append(
                        f"warm_cache check failed: reset before warm-cache check failed: {reset_error_2}"
                    )
                else:
                    cold = _safe_chat(client, warm_messages, None)
                    warm = _safe_chat(client, warm_messages, None)
                    cold_cached = cold.get("cached_tokens")
                    warm_cached = warm.get("cached_tokens")
                    warm_ok = (
                        cold.get("status") == "ok"
                        and warm.get("status") == "ok"
                        and isinstance(warm_cached, (int, float))
                        and not isinstance(warm_cached, bool)
                        and warm_cached > 0
                    )
                    warm_error: str | None = None
                    if not warm_ok:
                        if cold.get("status") != "ok":
                            warm_error = f"cold request failed: {cold.get('error') or cold.get('status')}"
                        elif warm.get("status") != "ok":
                            warm_error = f"warm request failed: {warm.get('error') or warm.get('status')}"
                        else:
                            warm_error = (
                                f"warm cached_tokens={warm_cached!r} (expected > 0); "
                                f"cold cached_tokens={cold_cached!r}"
                            )
                        errors.append(f"warm_cache check failed: {warm_error}")
                    checks["warm_cache"] = {
                        "ok": warm_ok,
                        "cold": _slim_chat(cold),
                        "warm": _slim_chat(warm),
                        "cold_cached_tokens": cold_cached,
                        "warm_cached_tokens": warm_cached,
                        "error": warm_error,
                    }
                if max_model_len is None:
                    warnings.append("max_model_len was not reported by /v1/models or --max-model-len")

    for name in required:
        if name not in checks:
            checks[name] = {"ok": False, "error": "check did not run"}
            errors.append(f"{name} check did not run")
    ok = all(bool(checks[name].get("ok")) for name in required) and not errors
    environment = _collect_environment(
        client, served_models, max_model_len, max_model_len_source,
        model_revision, model_path, include_system_env,
    )
    result: dict[str, Any] = {
        "stage": "preflight",
        "ok": ok,
        "started_at": started_at,
        "ended_at": utc_now(),
        "base_url": client.base_url,
        "expected_model": expected_model,
        "max_model_len": max_model_len,
        "max_model_len_source": max_model_len_source,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "environment": environment,
    }
    _write_json(Path(out_path), result)
    return result


def run_trace_stage(
    client: ReplayClient,
    bundle: dict[str, Any],
    out_path: str | Path,
    metrics_file: str | Path | None = None,
    run_info_path: str | Path | None = None,
    interval_s: float = DEFAULT_METRICS_INTERVAL_MS / 1000.0,
 ) -> tuple[int, dict[str, Any]]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = bundle["manifest"]
    traces = bundle["traces"]
    started_at = utc_now()
    counts = _empty_counts()
    run_summaries: list[dict[str, Any]] = []
    fatal_errors: list[str] = []
    reset_calls = 0
    sent = 0
    runs_completed = 0
    expected_calls = sum(len(trace.get("calls", [])) for trace in traces)
    sampler: MetricsSampler | None = None
    if metrics_file is not None:
        sampler = MetricsSampler(client, Path(metrics_file), interval_s, "trace")
        sampler.start()
    try:
        with out.open("w", encoding="utf-8", newline="\n") as handle:
            for trace in traces:
                run_id = trace["run_id"]
                calls = sorted(trace.get("calls", []), key=lambda call: call.get("seq", 0))
                summary: dict[str, Any] = {
                    "run_id": run_id,
                    "expected_llm_calls": len(calls),
                    "sent_requests": 0,
                    **_empty_counts(),
                    "reset_ok": False,
                }
                try:
                    client.reset_prefix_cache()
                    reset_calls += 1
                    summary["reset_ok"] = True
                except Exception as exc:
                    message = f"{run_id}: reset_prefix_cache failed: {exc}"
                    fatal_errors.append(message)
                    summary["fatal_error"] = message
                    run_summaries.append(summary)
                    break
                for request_index, call in enumerate(calls, 1):
                    tools = call.get("tools") if call.get("tools_count", 0) > 0 else None
                    started_unix = time.time()
                    result = _safe_chat(client, call["messages"], tools)
                    ended_unix = time.time()
                    row = {
                        "run_id": run_id,
                        "phase": call.get("phase"),
                        "seq": call.get("seq"),
                        "request_index": request_index,
                        "tools_count": call.get("tools_count"),
                        "schema_chars": call.get("schema_chars"),
                        "started_at_unix": round(started_unix, 6),
                        "ended_at_unix": round(ended_unix, 6),
                        **_base_result_fields(result),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    sent += 1
                    summary["sent_requests"] += 1
                    _count_status(counts, result)
                    _count_status(summary, result)
                if summary["sent_requests"] == summary["expected_llm_calls"]:
                    runs_completed += 1
                run_summaries.append(summary)
    finally:
        if sampler is not None:
            sampler.stop()
    accounting_ok = sent == expected_calls and runs_completed == len(traces)
    if not accounting_ok and not fatal_errors:
        fatal_errors.append(
            f"incomplete trace replay: sent={sent}, expected={expected_calls}, "
            f"runs_completed={runs_completed}/{len(traces)}"
        )
    run_info: dict[str, Any] = {
        "stage": "trace",
        "started_at": started_at,
        "ended_at": utc_now(),
        "base_url": client.base_url,
        "model": client.model,
        "max_tokens": 1,
        "temperature": 0.0,
        "expected_llm_calls": expected_calls,
        "manifest_expected_llm_calls": manifest.get("llm_calls"),
        "sent_requests": sent,
        "ok": counts["ok"],
        "skipped_context_overflow": counts["skipped_context_overflow"],
        "error": counts["error"],
        "accounted_requests": sum(counts.values()),
        "accounting_ok": accounting_ok,
        "runs_expected": len(traces),
        "runs_completed": runs_completed,
        "runs": run_summaries,
        "reset_calls": reset_calls,
        "fatal_errors": fatal_errors,
        "metrics": _metric_summary(sampler, interval_s * 1000.0),
        "client": _client_env(),
    }
    if run_info_path is not None:
        _write_json(Path(run_info_path), run_info)
    exit_code = 0 if accounting_ok and not fatal_errors else 1
    return exit_code, run_info


def run_groups_stage(
    client: ReplayClient,
    bundle: dict[str, Any],
    out_path: str | Path,
    metrics_file: str | Path | None = None,
    run_info_path: str | Path | None = None,
    interval_s: float = DEFAULT_METRICS_INTERVAL_MS / 1000.0,
 ) -> tuple[int, dict[str, Any]]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = bundle["manifest"]
    groups = bundle["groups"]
    started_at = utc_now()
    counts = _empty_counts()
    group_summaries: list[dict[str, Any]] = []
    fatal_errors: list[str] = []
    reset_calls = 0
    sent = 0
    groups_completed = 0
    expected_requests = sum(1 + int(group.get("warm_repeats", 3)) for group in groups)
    sampler: MetricsSampler | None = None
    if metrics_file is not None:
        sampler = MetricsSampler(client, Path(metrics_file), interval_s, "groups")
        sampler.start()
    try:
        with out.open("w", encoding="utf-8", newline="\n") as handle:
            for group in groups:
                group_id = group["group_id"]
                request_count = 1 + int(group.get("warm_repeats", 3))
                summary: dict[str, Any] = {
                    "group_id": group_id,
                    "task_id": group.get("task_id"),
                    "profile": group.get("profile"),
                    "expected_requests": request_count,
                    "sent_requests": 0,
                    **_empty_counts(),
                    "reset_ok": False,
                }
                try:
                    client.reset_prefix_cache()
                    reset_calls += 1
                    summary["reset_ok"] = True
                except Exception as exc:
                    message = f"{group_id}: reset_prefix_cache failed: {exc}"
                    fatal_errors.append(message)
                    summary["fatal_error"] = message
                    group_summaries.append(summary)
                    break
                tools = group.get("tools") if group.get("tools_count", 0) > 0 else None
                for request_index in range(request_count):
                    kind = "cold" if request_index == 0 else "warm"
                    started_unix = time.time()
                    result = _safe_chat(client, group["messages"], tools)
                    ended_unix = time.time()
                    row = {
                        "group_id": group_id,
                        "task_id": group.get("task_id"),
                        "profile": group.get("profile"),
                        "tools_count": group.get("tools_count"),
                        "schema_chars": group.get("schema_chars"),
                        "schema_tokens_est": group.get("schema_tokens_est"),
                        "request_kind": kind,
                        "warm_index": None if request_index == 0 else request_index,
                        "request_index": request_index,
                        "started_at_unix": round(started_unix, 6),
                        "ended_at_unix": round(ended_unix, 6),
                        **_base_result_fields(result),
                    }
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    sent += 1
                    summary["sent_requests"] += 1
                    _count_status(counts, result)
                    _count_status(summary, result)
                if summary["sent_requests"] == summary["expected_requests"]:
                    groups_completed += 1
                group_summaries.append(summary)
    finally:
        if sampler is not None:
            sampler.stop()
    accounting_ok = sent == expected_requests and groups_completed == len(groups)
    if not accounting_ok and not fatal_errors:
        fatal_errors.append(
            f"incomplete group replay: sent={sent}, expected={expected_requests}, "
            f"groups_completed={groups_completed}/{len(groups)}"
        )
    run_info: dict[str, Any] = {
        "stage": "groups",
        "started_at": started_at,
        "ended_at": utc_now(),
        "base_url": client.base_url,
        "model": client.model,
        "max_tokens": 1,
        "temperature": 0.0,
        "expected_requests": expected_requests,
        "sent_requests": sent,
        "ok": counts["ok"],
        "skipped_context_overflow": counts["skipped_context_overflow"],
        "error": counts["error"],
        "accounted_requests": sum(counts.values()),
        "accounting_ok": accounting_ok,
        "groups_expected": len(groups),
        "groups_completed": groups_completed,
        "groups": group_summaries,
        "reset_calls": reset_calls,
        "fatal_errors": fatal_errors,
        "metrics": _metric_summary(sampler, interval_s * 1000.0),
        "client": _client_env(),
    }
    if run_info_path is not None:
        _write_json(Path(run_info_path), run_info)
    exit_code = 0 if accounting_ok and not fatal_errors else 1
    return exit_code, run_info


def run_pace_stage(
    client: ReplayClient,
    bundle: dict[str, Any],
    out_path: str | Path,
    metrics_file: str | Path | None = None,
    run_info_path: str | Path | None = None,
    interval_s: float = DEFAULT_METRICS_INTERVAL_MS / 1000.0,
    max_num_seqs: int | None = 8,
    client_factory: Callable[[], ReplayClient] | None = None,
 ) -> tuple[int, dict[str, Any]]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = bundle["manifest"]
    trace_by_id = {trace["run_id"]: trace for trace in bundle["traces"]}
    pace_ids = manifest.get("real_pace_run_ids")
    if not isinstance(pace_ids, list) or len(pace_ids) != 4:
        raise ReplayError("bundle manifest real_pace_run_ids must list 4 run ids")
    stream_ids: list[str] = []
    for run_id in pace_ids:
        if not isinstance(run_id, str) or run_id not in trace_by_id:
            raise ReplayError(f"real-pace run missing from traces: {run_id!r}")
        stream_ids.append(run_id)
    stream_calls: list[list[dict[str, Any]]] = []
    stream_offsets: list[list[float]] = []
    for run_id in stream_ids:
        calls = sorted(
            trace_by_id[run_id].get("calls", []), key=lambda call: call.get("seq", 0)
        )
        if not calls:
            raise ReplayError(f"real-pace run has no calls: {run_id}")
        first_dt: datetime | None = None
        offsets: list[float] = []
        for call in calls:
            ts = call.get("ts")
            if not isinstance(ts, str) or not ts:
                raise ReplayError(f"real-pace run {run_id}: call missing ts")
            try:
                dt = parse_trace_ts(ts)
            except ValueError as exc:
                raise ReplayError(f"real-pace run {run_id}: invalid ts {ts!r}") from exc
            if first_dt is None:
                first_dt = dt
            offset = (dt - first_dt).total_seconds()
            if offset < 0:
                raise ReplayError(f"real-pace run {run_id}: negative offset from ts order")
            offsets.append(offset)
        stream_calls.append(calls)
        stream_offsets.append(offsets)
    stream_clients: list[ReplayClient] = []
    factory = client_factory if client_factory is not None else client.clone
    for _ in stream_ids:
        stream_clients.append(factory())

    started_at = utc_now()
    sampler: MetricsSampler | None = None
    if metrics_file is not None:
        sampler = MetricsSampler(client, Path(metrics_file), interval_s, "pace")
        sampler.start()
    fatal_errors: list[str] = []
    pre_stage_reset_ok = False
    pre_stage_reset_error: str | None = None
    try:
        client.reset_prefix_cache()
        pre_stage_reset_ok = True
    except Exception as exc:
        pre_stage_reset_error = str(exc)
        fatal_errors.append(f"pre-stage reset_prefix_cache failed: {exc}")

    results_per_stream: list[list[dict[str, Any]]] = [[] for _ in stream_ids]
    errors_per_stream: list[list[str]] = [[] for _ in stream_ids]
    start_event = threading.Event()
    barrier = threading.Barrier(len(stream_ids) + 1)
    t_zero_holder: dict[str, float] = {"mono": 0.0}
    t_zero_unix = 0.0
    t_zero_utc = ""
    threads: list[threading.Thread] = []
    if pre_stage_reset_ok:
        def worker(stream_index: int) -> None:
            run_id = stream_ids[stream_index]
            calls = stream_calls[stream_index]
            offsets = stream_offsets[stream_index]
            stream_client = stream_clients[stream_index]
            rows: list[dict[str, Any]] = []
            try:
                barrier.wait(timeout=30.0)
                start_event.wait(timeout=30.0)
                t_zero_mono = t_zero_holder["mono"]
                for request_index, call in enumerate(calls, 1):
                    scheduled_offset_s = offsets[request_index - 1]
                    target_mono = t_zero_mono + scheduled_offset_s
                    now_mono = time.perf_counter()
                    if target_mono > now_mono:
                        time.sleep(target_mono - now_mono)
                    send_mono = time.perf_counter()
                    send_unix = time.time()
                    tools = call.get("tools") if call.get("tools_count", 0) > 0 else None
                    result = _safe_chat(stream_client, call["messages"], tools)
                    end_mono = time.perf_counter()
                    end_unix = time.time()
                    row = {
                        "run_id": run_id,
                        "stream_index": stream_index,
                        "phase": call.get("phase"),
                        "seq": call.get("seq"),
                        "request_index": request_index,
                        "tools_count": call.get("tools_count"),
                        "schema_chars": call.get("schema_chars"),
                        "scheduled_offset_ms": round(scheduled_offset_s * 1000.0, 3),
                        "actual_send_offset_ms": round(
                            (send_mono - t_zero_mono) * 1000.0, 3
                        ),
                        "schedule_delay_ms": round(
                            max(0.0, send_mono - target_mono) * 1000.0, 3
                        ),
                        "response_end_offset_ms": round(
                            (end_mono - t_zero_mono) * 1000.0, 3
                        ),
                        "started_at_unix": round(send_unix, 6),
                        "ended_at_unix": round(end_unix, 6),
                        **_base_result_fields(result),
                    }
                    rows.append(row)
            except Exception as exc:
                errors_per_stream[stream_index].append(f"{type(exc).__name__}: {exc}")
            finally:
                results_per_stream[stream_index] = rows

        for stream_index in range(len(stream_ids)):
            thread = threading.Thread(
                target=worker, args=(stream_index,), name=f"s8-pace-{stream_index}", daemon=True
            )
            threads.append(thread)
            thread.start()
        try:
            barrier.wait(timeout=30.0)
            t_zero_holder["mono"] = time.perf_counter()
            t_zero_unix = time.time()
            t_zero_utc = utc_now()
            start_event.set()
        except threading.BrokenBarrierError:
            fatal_errors.append("pace barrier broken before T0")
            start_event.set()
        for thread in threads:
            thread.join(timeout=3600.0)
            if thread.is_alive():
                fatal_errors.append(f"pace worker did not finish: {thread.name}")
    if sampler is not None:
        sampler.stop()

    counts = _empty_counts()
    sent = 0
    runs_completed = 0
    run_summaries: list[dict[str, Any]] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for stream_index, run_id in enumerate(stream_ids):
            rows = results_per_stream[stream_index]
            expected_calls = len(stream_calls[stream_index])
            run_counts = _empty_counts()
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                sent += 1
                status = row.get("status")
                if isinstance(status, str) and status in run_counts:
                    run_counts[status] += 1
                else:
                    run_counts["error"] += 1
                if isinstance(status, str) and status in counts:
                    counts[status] += 1
                else:
                    counts["error"] += 1
            if len(rows) == expected_calls:
                runs_completed += 1
            for message in errors_per_stream[stream_index]:
                fatal_errors.append(f"{run_id}: {message}")
            run_summaries.append({
                "run_id": run_id,
                "stream_index": stream_index,
                "expected_llm_calls": expected_calls,
                "sent_requests": len(rows),
                **run_counts,
                "scheduled_offsets_ms": [round(value * 1000.0, 3) for value in stream_offsets[stream_index]],
                "actual_send_offsets_ms": [row.get("actual_send_offset_ms") for row in rows],
            })
    expected_total = sum(len(calls) for calls in stream_calls)
    accounting_ok = sent == expected_total and runs_completed == len(stream_ids)
    if not accounting_ok and not fatal_errors:
        fatal_errors.append(
            f"incomplete pace replay: sent={sent}, expected={expected_total}, "
            f"runs_completed={runs_completed}/{len(stream_ids)}"
        )
    run_info: dict[str, Any] = {
        "stage": "pace",
        "started_at": started_at,
        "ended_at": utc_now(),
        "base_url": client.base_url,
        "model": client.model,
        "max_tokens": 1,
        "temperature": 0.0,
        "streams": len(stream_ids),
        "concurrency": len(stream_ids),
        "declared_max_num_seqs": max_num_seqs,
        "declared_max_num_seqs_source": "cli --max-num-seqs (guide stage C expects 8)",
        "t_zero_utc": t_zero_utc,
        "t_zero_unix": t_zero_unix,
        "t_zero_mono": t_zero_holder["mono"],
        "offset_definition": "offset_i = llm_call ts_i - first llm_call ts of the same trace; scheduled from t_zero; no compression or acceleration",
        "expected_llm_calls": expected_total,
        "sent_requests": sent,
        "ok": counts["ok"],
        "skipped_context_overflow": counts["skipped_context_overflow"],
        "error": counts["error"],
        "accounted_requests": sum(counts.values()),
        "accounting_ok": accounting_ok,
        "runs_expected": len(stream_ids),
        "runs_completed": runs_completed,
        "runs": run_summaries,
        "pre_stage_reset": {
            "ok": pre_stage_reset_ok,
            "error": pre_stage_reset_error,
        },
        "fatal_errors": fatal_errors,
        "metrics": _metric_summary(sampler, interval_s * 1000.0),
        "client": _client_env(),
    }
    if run_info_path is not None:
        _write_json(Path(run_info_path), run_info)
    exit_code = 0 if accounting_ok and not fatal_errors else 1
    return exit_code, run_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="replay_bundle directory")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--out", required=True, help="output JSON/JSONL path")
    parser.add_argument("--metrics-file", default=None, help="JSONL output for /metrics samples")
    parser.add_argument("--run-info", default=None, help="run_info JSON output path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="served model name expected in /v1/models")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument(
        "--metrics-interval-ms", type=float, default=DEFAULT_METRICS_INTERVAL_MS,
        help="metrics polling interval (guide suggests 100-200 ms)",
    )
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.timeout_s <= 0:
        parser.error("--timeout-s must be positive")
    if args.metrics_interval_ms <= 0:
        parser.error("--metrics-interval-ms must be positive")
    try:
        bundle = _load_bundle(args.bundle)
    except ReplayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    client = ReplayClient(args.base_url, model=args.model, timeout_s=args.timeout_s)
    interval_s = max(0.005, args.metrics_interval_ms / 1000.0)
    try:
        if args.stage == "preflight":
            result = run_preflight(
                client, bundle, args.out,
                model_revision=args.model_revision,
                model_path=args.model_path,
                max_model_len_override=args.max_model_len,
            )
            print(
                f"stage=preflight ok={result['ok']} max_model_len={result['max_model_len']} "
                f"errors={len(result['errors'])} out={args.out}"
            )
            if result["errors"]:
                for error in result["errors"]:
                    print(f"ERROR: {error}", file=sys.stderr)
            if args.run_info:
                _write_json(Path(args.run_info), {
                    "stage": "preflight",
                    "ok": result["ok"],
                    "errors": result["errors"],
                    "warnings": result["warnings"],
                    "out": str(args.out),
                })
            return 0 if result["ok"] else 1
        if args.stage == "trace":
            code, info = run_trace_stage(
                client, bundle, args.out, metrics_file=args.metrics_file,
                run_info_path=args.run_info, interval_s=interval_s,
            )
            print(
                f"stage=trace sent={info['sent_requests']}/{info['expected_llm_calls']} "
                f"ok={info['ok']} skipped_context_overflow={info['skipped_context_overflow']} "
                f"error={info['error']} runs={info['runs_completed']}/{info['runs_expected']} "
                f"exit={code}"
            )
        elif args.stage == "groups":
            code, info = run_groups_stage(
                client, bundle, args.out, metrics_file=args.metrics_file,
                run_info_path=args.run_info, interval_s=interval_s,
            )
            print(
                f"stage=groups sent={info['sent_requests']}/{info['expected_requests']} "
                f"ok={info['ok']} skipped_context_overflow={info['skipped_context_overflow']} "
                f"error={info['error']} groups={info['groups_completed']}/{info['groups_expected']} "
                f"exit={code}"
            )
        else:
            code, info = run_pace_stage(
                client, bundle, args.out, metrics_file=args.metrics_file,
                run_info_path=args.run_info, interval_s=interval_s,
                max_num_seqs=args.max_num_seqs,
            )
            print(
                f"stage=pace sent={info['sent_requests']}/{info['expected_llm_calls']} "
                f"ok={info['ok']} skipped_context_overflow={info['skipped_context_overflow']} "
                f"error={info['error']} runs={info['runs_completed']}/{info['runs_expected']} "
                f"exit={code}"
            )
        for message in info.get("fatal_errors", []):
            print(f"ERROR: {message}", file=sys.stderr)
        return code
    except ReplayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
