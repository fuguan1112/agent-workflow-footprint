"""Collect the S8 engine-replay report from bundle, remote results and logs.

Reads local bundle/results/log files only. Does not read .env, does not use
the network, and never interpolates or invents missing measurements: absent
values are reported as null with an explicit reason.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "s8_replay_report.v1"
EXPECTED_SELECTED = 24
EXPECTED_SWE = 12
EXPECTED_SCIENCE = 12
EXPECTED_STATUS_COUNTS = {"pass": 20, "fail": 2, "error": 2}
EXPECTED_LLM_CALLS = 465
EXPECTED_GROUPS = 12
EXPECTED_REAL_PACE = 4
KNOWN_STATUSES = ("ok", "skipped_context_overflow", "error")
RESULT_FILES = (
    "preflight.json",
    "trace_results.jsonl",
    "trace_metrics.jsonl",
    "trace_run_info.json",
    "group_results.jsonl",
    "group_metrics.jsonl",
    "group_run_info.json",
    "pace_results.jsonl",
    "pace_run_info.json",
    "pace_metrics.jsonl",
    "vllm_stage_a.log",
    "vllm_stage_c.log",
    "requirements.lock.txt",
)

_ARGS_LINE_RE = re.compile(
    r"args\s*=\s*Namespace|non-default args|vllm serve|Command(?: line)?:",
    re.IGNORECASE,
)
_KV_SIZE_RE = re.compile(
    r"(?:GPU\s+)?KV cache size:\s*([0-9][0-9,]*)\s*tokens",
    re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _num(value: Any) -> float | None:
    if _is_num(value):
        return float(value)
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _calls_of(trace: Any) -> list[Any]:
    if not isinstance(trace, dict):
        return []
    raw = trace.get("calls")
    return raw if isinstance(raw, list) else []


def _round3(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 3)


def _sub(left: Any, right: Any) -> float | None:
    left_num = _num(left)
    right_num = _num(right)
    if left_num is None or right_num is None:
        return None
    return _round3(left_num - right_num)


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "p50": None, "p95": None, "min": None, "max": None, "mean": None}
    ordered = sorted(values)
    return {
        "count": len(values),
        "p50": _round3(_percentile(ordered, 0.50)),
        "p95": _round3(_percentile(ordered, 0.95)),
        "min": _round3(ordered[0]),
        "max": _round3(ordered[-1]),
        "mean": _round3(sum(ordered) / len(ordered)),
    }


def _ttft_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [
        float(row["ttft_ms"])
        for row in rows
        if row.get("status") == "ok" and _is_num(row.get("ttft_ms"))
    ]
    stats = _stats(values)
    return {
        "count": stats["count"],
        "p50_ms": stats["p50"],
        "p95_ms": stats["p95"],
        "min_ms": stats["min"],
        "max_ms": stats["max"],
        "mean_ms": stats["mean"],
    }


def _prefix_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid: list[tuple[float, float]] = []
    ratios: list[float] = []
    for row in rows:
        prompt = _num(row.get("prompt_tokens"))
        cached = _num(row.get("cached_tokens"))
        if prompt is not None and cached is not None and prompt > 0:
            valid.append((prompt, cached))
            ratios.append(cached / prompt)
    prompt_total = sum(prompt for prompt, _ in valid)
    cached_total = sum(cached for _, cached in valid)
    if valid and prompt_total > 0:
        rate = cached_total / prompt_total
        reason = None
    else:
        rate = None
        reason = "no rows with numeric prompt_tokens/cached_tokens"
    ratio_stats = _stats(ratios)
    return {
        "count": len(valid),
        "prompt_tokens_total": int(prompt_total) if valid else None,
        "cached_tokens_total": int(cached_total) if valid else None,
        "prefix_hit_rate": rate,
        "request_prefix_hit_rate_mean": ratio_stats["mean"],
        "request_prefix_hit_rate_p50": ratio_stats["p50"],
        "reason": reason,
    }


def _status_of(row: dict[str, Any]) -> str:
    status = row.get("status")
    return status if status in KNOWN_STATUSES else "unknown"


def _status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"ok": 0, "skipped_context_overflow": 0, "error": 0, "unknown": 0}
    for row in rows:
        counts[_status_of(row)] += 1
    return counts


def _row_sort_key(row: dict[str, Any]) -> tuple[int, int, int]:
    request_index = _int_or_none(row.get("request_index"))
    seq = _int_or_none(row.get("seq"))
    return (
        request_index if request_index is not None else 10**9,
        seq if seq is not None else 10**9,
        _int_or_none(row.get("stream_index")) or 0,
    )


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"missing: {path}"
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{path}: {type(exc).__name__}: {exc}"
    if not isinstance(value, dict):
        return None, f"{path}: expected a JSON object"
    return value, None


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str], bool]:
    if not path.is_file():
        return [], [f"missing: {path}"], False
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return [], [f"{path}: {exc}"], True
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path}: line {line_no}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(row, dict):
            errors.append(f"{path}: line {line_no}: expected a JSON object")
            continue
        rows.append(row)
    return rows, errors, True


def _read_text(path: Path) -> tuple[str | None, str | None, bool]:
    if not path.is_file():
        return None, f"missing: {path}", False
    try:
        return path.read_text(encoding="utf-8-sig", errors="replace"), None, True
    except OSError as exc:
        return None, f"{path}: {exc}", True


def _file_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"present": False, "bytes": None, "path": str(path)}
    try:
        return {"present": True, "bytes": path.stat().st_size, "path": str(path)}
    except OSError as exc:
        return {"present": True, "bytes": None, "path": str(path), "error": str(exc)}


def _arg_raw(search_text: str, name: str) -> str | None:
    pattern = (
        r"(?<![A-Za-z0-9_])['\"]?" + re.escape(name) + r"['\"]?"
        + r"\s*(?:=|:)\s*('[^']*'|\"[^\"]*\"|\[[^\]]*\]|[^\s,\)\]\}]+)"
    )
    match = re.search(pattern, search_text)
    if match is None:
        return None
    return match.group(1)


def _arg_scalar(search_text: str, name: str) -> str | None:
    raw = _arg_raw(search_text, name)
    if raw is None:
        return None
    if raw.startswith("[") and raw.endswith("]"):
        items = [item.strip().strip("'\"") for item in raw[1:-1].split(",") if item.strip()]
        return ",".join(items)
    return raw.strip("'\"")


def _arg_int(search_text: str, name: str) -> int | None:
    raw = _arg_scalar(search_text, name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _arg_float(search_text: str, name: str) -> float | None:
    raw = _arg_scalar(search_text, name)
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _arg_bool(search_text: str, name: str) -> bool | None:
    raw = _arg_scalar(search_text, name)
    if raw is None:
        return None
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def parse_vllm_log(text: str | None, label: str, present: bool = True) -> dict[str, Any]:
    info: dict[str, Any] = {
        "label": label,
        "present": present,
        "bytes": len(text.encode("utf-8")) if text is not None else None,
        "warnings": [],
        "launch_args_lines": [],
        "params": {
            "model": None,
            "served_model_name": None,
            "max_model_len": None,
            "max_num_seqs": None,
            "gpu_memory_utilization": None,
            "enable_prefix_caching": None,
            "enable_auto_tool_choice": None,
            "tool_call_parser": None,
            "dtype": None,
            "host": None,
            "port": None,
            "max_num_batched_tokens": None,
        },
        "kv_cache_size_tokens": None,
        "kv_cache_size_lines": [],
        "kv_cache_size_values": [],
        "gpu_log_lines": [],
        "vllm_version": None,
        "vllm_version_lines": [],
    }
    if text is None:
        info["warnings"].append(f"{label}: log missing or unreadable")
        return info
    lines = text.splitlines()
    args_lines = [line.strip() for line in lines if _ARGS_LINE_RE.search(line)]
    info["launch_args_lines"] = args_lines[:100]
    if not args_lines:
        info["warnings"].append(f"{label}: no launch args line found in log")
    search_text = "\n".join(args_lines) if args_lines else text
    params = info["params"]
    params["model"] = _arg_scalar(search_text, "model")
    params["served_model_name"] = _arg_scalar(search_text, "served_model_name")
    params["max_model_len"] = _arg_int(search_text, "max_model_len")
    params["max_num_seqs"] = _arg_int(search_text, "max_num_seqs")
    params["gpu_memory_utilization"] = _arg_float(search_text, "gpu_memory_utilization")
    params["enable_prefix_caching"] = _arg_bool(search_text, "enable_prefix_caching")
    params["enable_auto_tool_choice"] = _arg_bool(search_text, "enable_auto_tool_choice")
    params["tool_call_parser"] = _arg_scalar(search_text, "tool_call_parser")
    params["dtype"] = _arg_scalar(search_text, "dtype")
    params["host"] = _arg_scalar(search_text, "host")
    params["port"] = _arg_int(search_text, "port")
    params["max_num_batched_tokens"] = _arg_int(search_text, "max_num_batched_tokens")
    version_pat = re.compile(
        r"(?:vLLM API server version|Initializing a V1 LLM engine \()\s*v?([0-9]+\.[0-9]+(?:\.[0-9]+)?)"
    )
    version_lines: list[str] = []
    version_value: str | None = None
    for line in lines:
        match = version_pat.search(line)
        if match is not None:
            version_lines.append(line.strip())
            if version_value is None:
                version_value = match.group(1)
    info["vllm_version"] = version_value
    info["vllm_version_lines"] = version_lines[:20]
    kv_values: list[int] = []
    kv_lines: list[str] = []
    for line in lines:
        for match in _KV_SIZE_RE.finditer(line):
            raw_value = match.group(1).replace(",", "")
            try:
                kv_values.append(int(raw_value))
                kv_lines.append(line.strip())
            except ValueError:
                continue
    info["kv_cache_size_values"] = kv_values
    info["kv_cache_size_lines"] = kv_lines[:20]
    if kv_values:
        info["kv_cache_size_tokens"] = kv_values[0]
    gpu_lines = [
        line.strip()
        for line in lines
        if re.search(r"GPU\s+\d+:|NVIDIA|GeForce|RTX\s+\d|Tesla|A100|H100", line, re.IGNORECASE)
    ]
    info["gpu_log_lines"] = gpu_lines[:30]
    return info


def _parse_nvidia_output(output: str | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "devices": [],
        "driver_version": None,
        "cuda_version": None,
        "memory_total_mib": None,
        "memory_total_mib_values": [],
        "raw_output": output,
    }
    if not output:
        return result
    driver = re.search(r"Driver Version:\s*([^\s]+)", output)
    if driver is not None:
        result["driver_version"] = driver.group(1)
    cuda = re.search(r"CUDA Version:\s*([^\s]+)", output)
    if cuda is not None:
        result["cuda_version"] = cuda.group(1)
    devices: list[str] = []
    for line in output.splitlines():
        match = re.match(r"\|\s*\d+\s+(.+?)\s+(?:On|Off)\s+\|", line)
        if match is not None:
            devices.append(match.group(1).strip())
    result["devices"] = devices
    memory_values: list[int] = []
    for match in re.finditer(r"\b([0-9]+)MiB\s*/\s*([0-9]+)MiB\b", output):
        try:
            memory_values.append(int(match.group(2)))
        except ValueError:
            continue
    result["memory_total_mib_values"] = memory_values
    if memory_values:
        result["memory_total_mib"] = memory_values[0]
    return result


def _compact_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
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
        "seq",
        "phase",
        "request_index",
        "tools_count",
        "request_kind",
        "warm_index",
        "ttft_scope",
        "first_chunk_role_only",
    )
    compact = {key: row.get(key) for key in keys}
    if compact["prefix_hit_ratio"] is None:
        prompt = _num(row.get("prompt_tokens"))
        cached = _num(row.get("cached_tokens"))
        if prompt is not None and cached is not None and prompt > 0:
            compact["prefix_hit_ratio"] = cached / prompt
    return compact


def _non_ok_requests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in sorted(rows, key=_row_sort_key):
        if row.get("status") != "ok":
            out.append({
                "seq": row.get("seq"),
                "phase": row.get("phase"),
                "request_index": row.get("request_index"),
                "status": row.get("status"),
                "error": row.get("error"),
            })
    return out


def _window_from_rows(rows: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    starts: list[float] = []
    ends: list[float] = []
    for row in rows:
        start = _num(row.get("started_at_unix"))
        end = _num(row.get("ended_at_unix"))
        if start is not None:
            starts.append(start)
        if end is not None:
            ends.append(end)
    if not starts or not ends:
        return None, None
    return min(starts), max(ends)


def _metrics_interval_ms(metrics_rows: list[dict[str, Any]], run_info: dict[str, Any] | None) -> float | None:
    if isinstance(run_info, dict):
        metrics = run_info.get("metrics")
        if isinstance(metrics, dict) and _is_num(metrics.get("interval_ms")):
            return float(metrics["interval_ms"])
    elapsed = sorted(
        float(row["elapsed_s"])
        for row in metrics_rows
        if _is_num(row.get("elapsed_s"))
    )
    diffs = [
        (elapsed[index] - elapsed[index - 1]) * 1000.0
        for index in range(1, len(elapsed))
        if elapsed[index] - elapsed[index - 1] > 0
    ]
    if diffs:
        diffs.sort()
        middle = len(diffs) // 2
        median = diffs[middle] if len(diffs) % 2 else (diffs[middle - 1] + diffs[middle]) / 2.0
        return _round3(median)
    return None


def _kv_peak(
    metrics_rows: list[dict[str, Any]],
    metrics_present: bool,
    metrics_read_errors: list[str],
    window_start: float | None,
    window_end: float | None,
    kv_cache_size_tokens: int | None,
    interval_ms: float | None,
    metrics_label: str,
    missing_result_reason: str | None = None,
 ) -> dict[str, Any]:
    result: dict[str, Any] = {
        "kv_peak_usage_perc": None,
        "kv_peak_ratio": None,
        "kv_peak_tokens_est": None,
        "kv_peak_estimated": None,
        "kv_peak_metric_names": [],
        "window_start_unix": window_start,
        "window_end_unix": window_end,
        "samples_in_window": 0,
        "samples_in_window_ok": 0,
        "sampling_interval_ms": interval_ms,
        "kv_cache_size_tokens_used": kv_cache_size_tokens,
        "kv_peak_reason": None,
        "metrics_read_errors": list(metrics_read_errors),
        "metrics_file": metrics_label,
    }
    if not metrics_present:
        result["kv_peak_reason"] = f"{metrics_label} missing"
        return result
    if missing_result_reason:
        result["kv_peak_reason"] = missing_result_reason
        return result
    if window_start is None or window_end is None:
        result["kv_peak_reason"] = "result rows lack started_at_unix/ended_at_unix window"
        return result
    timed_rows = [row for row in metrics_rows if _is_num(row.get("ts_unix"))]
    in_window = [
        row
        for row in timed_rows
        if window_start <= float(row["ts_unix"]) <= window_end
    ]
    result["samples_in_window"] = len(in_window)
    result["kv_peak_metric_names"] = sorted(
        {
            str(row.get("kv_cache_metric_name"))
            for row in in_window
            if row.get("kv_cache_metric_name")
        }
    )
    ok_rows = [row for row in in_window if row.get("ok") is True]
    result["samples_in_window_ok"] = len(ok_rows)
    values = [
        float(row["kv_cache_usage_perc"])
        for row in ok_rows
        if _is_num(row.get("kv_cache_usage_perc"))
    ]
    if not values:
        if not in_window:
            result["kv_peak_reason"] = "no /metrics samples inside this window"
        elif not ok_rows:
            result["kv_peak_reason"] = "no successful /metrics samples inside this window"
        else:
            result["kv_peak_reason"] = (
                "kv_cache_usage_perc metric absent from /metrics samples in this window"
            )
        return result
    peak = max(values)
    result["kv_peak_usage_perc"] = peak
    result["kv_peak_ratio"] = peak
    result["kv_peak_estimated"] = True
    if kv_cache_size_tokens is not None and kv_cache_size_tokens > 0:
        result["kv_peak_tokens_est"] = int(round(peak * float(kv_cache_size_tokens)))
    else:
        result["kv_peak_reason"] = (
            "kv_cache_size_tokens missing from vLLM startup log; ratio recorded but tokens estimate unavailable"
        )
    return result


def _metric_values(metrics_rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [
        float(row[field])
        for row in metrics_rows
        if row.get("ok") is True and _is_num(row.get(field))
    ]
    if not values:
        return {
            "available": False,
            "samples": 0,
            "max": None,
            "p50": None,
            "positive_samples": 0,
            "positive_ratio": None,
            "reason": f"{field} not present in successful /metrics samples",
        }
    ordered = sorted(values)
    positive = sum(1 for value in values if value > 0)
    return {
        "available": True,
        "samples": len(values),
        "max": max(values),
        "p50": _round3(_percentile(ordered, 0.50)),
        "positive_samples": positive,
        "positive_ratio": positive / len(values),
        "reason": None,
    }


def _metrics_file_summary(
    rows: list[dict[str, Any]],
    read_errors: list[str],
    present: bool,
    interval_ms: float | None,
    label: str,
 ) -> dict[str, Any]:
    ok_rows = [row for row in rows if row.get("ok") is True]
    kv_values = [
        float(row["kv_cache_usage_perc"])
        for row in ok_rows
        if _is_num(row.get("kv_cache_usage_perc"))
    ]
    waiting = _metric_values(rows, "num_requests_waiting")
    running = _metric_values(rows, "num_requests_running")
    return {
        "label": label,
        "present": present,
        "samples": len(rows),
        "ok_samples": len(ok_rows),
        "samples_with_timestamp": sum(1 for row in rows if _is_num(row.get("ts_unix"))),
        "parse_errors": list(read_errors),
        "interval_ms": interval_ms,
        "kv_samples": len(kv_values),
        "kv_peak_usage_perc": max(kv_values) if kv_values else None,
        "kv_metric_names": sorted(
            {
                str(row.get("kv_cache_metric_name"))
                for row in ok_rows
                if row.get("kv_cache_metric_name")
            }
        ),
        "prefix_cache_queries_metric_names": sorted(
            {
                str(row.get("prefix_cache_queries_metric_name"))
                for row in ok_rows
                if row.get("prefix_cache_queries_metric_name")
            }
        ),
        "prefix_cache_hits_metric_names": sorted(
            {
                str(row.get("prefix_cache_hits_metric_name"))
                for row in ok_rows
                if row.get("prefix_cache_hits_metric_name")
            }
        ),
        "waiting": waiting,
        "running": running,
    }


def _load_results(results_dir: Path) -> dict[str, Any]:
    files = {name: _file_info(results_dir / name) for name in RESULT_FILES}
    preflight, preflight_error = _read_json(results_dir / "preflight.json")
    trace_rows, trace_row_errors, trace_present = _read_jsonl(results_dir / "trace_results.jsonl")
    trace_metrics, trace_metrics_errors, trace_metrics_present = _read_jsonl(
        results_dir / "trace_metrics.jsonl"
    )
    trace_run_info, trace_run_info_error = _read_json(results_dir / "trace_run_info.json")
    group_rows, group_row_errors, group_present = _read_jsonl(results_dir / "group_results.jsonl")
    group_metrics, group_metrics_errors, group_metrics_present = _read_jsonl(
        results_dir / "group_metrics.jsonl"
    )
    group_run_info, group_run_info_error = _read_json(results_dir / "group_run_info.json")
    pace_rows, pace_row_errors, pace_present = _read_jsonl(results_dir / "pace_results.jsonl")
    pace_metrics, pace_metrics_errors, pace_metrics_present = _read_jsonl(
        results_dir / "pace_metrics.jsonl"
    )
    pace_run_info, pace_run_info_error = _read_json(results_dir / "pace_run_info.json")
    log_a_text, log_a_error, log_a_present = _read_text(results_dir / "vllm_stage_a.log")
    log_c_text, log_c_error, log_c_present = _read_text(results_dir / "vllm_stage_c.log")
    lock_text, lock_error, lock_present = _read_text(results_dir / "requirements.lock.txt")
    return {
        "results_dir": results_dir,
        "files": files,
        "preflight": preflight,
        "preflight_error": preflight_error,
        "trace_rows": trace_rows,
        "trace_row_errors": trace_row_errors,
        "trace_present": trace_present,
        "trace_metrics_rows": trace_metrics,
        "trace_metrics_errors": trace_metrics_errors,
        "trace_metrics_present": trace_metrics_present,
        "trace_run_info": trace_run_info,
        "trace_run_info_error": trace_run_info_error,
        "group_rows": group_rows,
        "group_row_errors": group_row_errors,
        "group_present": group_present,
        "group_metrics_rows": group_metrics,
        "group_metrics_errors": group_metrics_errors,
        "group_metrics_present": group_metrics_present,
        "group_run_info": group_run_info,
        "group_run_info_error": group_run_info_error,
        "pace_rows": pace_rows,
        "pace_row_errors": pace_row_errors,
        "pace_present": pace_present,
        "pace_metrics_rows": pace_metrics,
        "pace_metrics_errors": pace_metrics_errors,
        "pace_metrics_present": pace_metrics_present,
        "pace_run_info": pace_run_info,
        "pace_run_info_error": pace_run_info_error,
        "log_a_text": log_a_text,
        "log_a_error": log_a_error,
        "log_a_present": log_a_present,
        "log_c_text": log_c_text,
        "log_c_error": log_c_error,
        "log_c_present": log_c_present,
        "lock_text": lock_text,
        "lock_error": lock_error,
        "lock_present": lock_present,
    }


def _first_ttft_info(row: dict[str, Any] | None, label: str) -> dict[str, Any]:
    if row is None:
        return {
            "present": False,
            "seq": None,
            "request_index": None,
            "status": None,
            "ttft_ms": None,
            "reason": f"no {label} result row",
        }
    status = row.get("status")
    info: dict[str, Any] = {
        "present": True,
        "seq": row.get("seq"),
        "request_index": row.get("request_index"),
        "status": status,
        "ttft_ms": None,
        "reason": None,
    }
    if status == "ok" and _is_num(row.get("ttft_ms")):
        info["ttft_ms"] = float(row["ttft_ms"])
    else:
        info["reason"] = f"{label} status={status}; ttft_ms unavailable"
    return info


def _build_trace_run(
    trace: dict[str, Any],
    rows: list[dict[str, Any]],
    kv_cache_size_tokens: int | None,
    metrics_rows: list[dict[str, Any]],
    metrics_present: bool,
    metrics_errors: list[str],
    metrics_label: str,
    interval_ms: float | None,
 ) -> dict[str, Any]:
    run_id = str(trace.get("run_id"))
    calls = _calls_of(trace)
    expected_count = len(calls)
    expected_seqs = [call.get("seq") for call in calls if isinstance(call, dict) and call.get("seq") is not None]
    ordered_rows = sorted(rows, key=_row_sort_key)
    found_seqs = [row.get("seq") for row in ordered_rows if row.get("seq") is not None]
    found_counter: dict[Any, int] = {}
    for seq in found_seqs:
        found_counter[seq] = found_counter.get(seq, 0) + 1
    duplicate_seqs = sorted(str(seq) for seq, count in found_counter.items() if count > 1)
    expected_seq_set = set(expected_seqs)
    missing_seqs = sorted(str(seq) for seq in expected_seq_set if seq not in found_counter)
    extra_seqs = sorted(str(seq) for seq in found_counter if seq not in expected_seq_set)
    if expected_seqs:
        requests_complete = (
            len(ordered_rows) == expected_count
            and not missing_seqs
            and not extra_seqs
            and not duplicate_seqs
        )
    else:
        requests_complete = len(ordered_rows) == expected_count
    counts = _status_counts(ordered_rows)
    missing_requests = max(0, expected_count - len(ordered_rows))
    extra_requests = max(0, len(ordered_rows) - expected_count)
    prefix_all = _prefix_stats(ordered_rows)
    cold_rows = [row for row in ordered_rows if _num(row.get("cached_tokens")) == 0]
    warm_rows = [row for row in ordered_rows if (_num(row.get("cached_tokens")) or 0) > 0]
    cached_unknown = [row for row in ordered_rows if _num(row.get("cached_tokens")) is None]
    prefix_cold = _prefix_stats(cold_rows)
    prefix_warm = _prefix_stats(warm_rows)
    ttft_all = _ttft_stats(ordered_rows)
    ttft_cold = _ttft_stats(cold_rows)
    ttft_warm = _ttft_stats(warm_rows)
    first_row = ordered_rows[0] if ordered_rows else None
    first_tool_row = next(
        (row for row in ordered_rows if (_int_or_none(row.get("tools_count")) or 0) > 0),
        None,
    )
    first_request = _first_ttft_info(first_row, "first request")
    first_tool_call = _first_ttft_info(first_tool_row, "first tool-call request")
    if first_tool_row is not None:
        first_tool_call["tools_count"] = first_tool_row.get("tools_count")
    window_start, window_end = _window_from_rows(ordered_rows)
    missing_reason = None if ordered_rows else "no result rows for this run; cannot define a metrics window"
    kv = _kv_peak(
        metrics_rows, metrics_present, metrics_errors, window_start, window_end,
        kv_cache_size_tokens, interval_ms, metrics_label, missing_reason,
    )
    scope_counts: dict[str, int] = {}
    for row in ordered_rows:
        scope = row.get("ttft_scope")
        if isinstance(scope, str) and scope:
            scope_counts[scope] = scope_counts.get(scope, 0) + 1
    non_ok_errors_missing = [
        row.get("seq")
        for row in ordered_rows
        if row.get("status") != "ok" and not str(row.get("error") or "").strip()
    ]
    return {
        "run_id": run_id,
        "task_id": trace.get("task_id"),
        "category": trace.get("category"),
        "trial": trace.get("trial"),
        "profile": trace.get("profile"),
        "eval_status": trace.get("eval_status"),
        "bundle_llm_calls": trace.get("llm_calls"),
        "expected_llm_calls": expected_count,
        "result_requests": len(ordered_rows),
        "status_counts": counts,
        "missing_requests": missing_requests,
        "extra_requests": extra_requests,
        "missing_seqs": missing_seqs,
        "extra_seqs": extra_seqs,
        "duplicate_seqs": duplicate_seqs,
        "requests_complete": requests_complete,
        "prefix": {
            "all": prefix_all,
            "cold_cached_zero": prefix_cold,
            "warm_cached_positive": prefix_warm,
        },
        "prefix_hit_rate": prefix_all.get("prefix_hit_rate"),
        "warm_prefix_hit_rate": prefix_warm.get("prefix_hit_rate"),
        "cache_state_counts": {
            "cold_cached_zero": len(cold_rows),
            "warm_cached_positive": len(warm_rows),
            "cached_unknown": len(cached_unknown),
        },
        "ttft": {
            "all_ok": ttft_all,
            "cold_cached_zero_ok": ttft_cold,
            "warm_cached_positive_ok": ttft_warm,
            "ttft_scope_counts": scope_counts,
        },
        "first_request": first_request,
        "first_tool_call": first_tool_call,
        "first_request_ttft_ms": first_request.get("ttft_ms"),
        "first_tool_call_ttft_ms": first_tool_call.get("ttft_ms"),
        "ttft_all_p50_ms": ttft_all.get("p50_ms"),
        "ttft_all_p95_ms": ttft_all.get("p95_ms"),
        "ttft_cold_p50_ms": ttft_cold.get("p50_ms"),
        "ttft_cold_p95_ms": ttft_cold.get("p95_ms"),
        "ttft_warm_p50_ms": ttft_warm.get("p50_ms"),
        "ttft_warm_p95_ms": ttft_warm.get("p95_ms"),
        "kv": kv,
        "non_ok_requests": _non_ok_requests(ordered_rows),
        "non_ok_error_missing_seqs": non_ok_errors_missing,
    }


def _build_trace_stage(
    bundle_traces: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    row_errors: list[str],
    present: bool,
    metrics_rows: list[dict[str, Any]],
    metrics_errors: list[str],
    metrics_present: bool,
    interval_ms: float | None,
    kv_cache_size_tokens: int | None,
    run_info: dict[str, Any] | None,
    run_info_error: str | None,
 ) -> dict[str, Any]:
    rows_by_run: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        run_id = row.get("run_id")
        if isinstance(run_id, str):
            rows_by_run.setdefault(run_id, []).append(row)
    runs: list[dict[str, Any]] = []
    for trace in bundle_traces:
        run_id = str(trace.get("run_id"))
        runs.append(_build_trace_run(
            trace, rows_by_run.get(run_id, []), kv_cache_size_tokens, metrics_rows,
            metrics_present, metrics_errors, "trace_metrics.jsonl", interval_ms,
        ))
    expected_ids = {str(trace.get("run_id")) for trace in bundle_traces}
    unexpected_rows = [
        row
        for row in rows
        if not isinstance(row.get("run_id"), str) or row.get("run_id") not in expected_ids
    ]
    expected_calls = sum(
        len(_calls_of(trace))
        for trace in bundle_traces
    )
    counts = _status_counts(rows)
    accounted = counts["ok"] + counts["skipped_context_overflow"] + counts["error"]
    missing_requests = max(0, expected_calls - len(rows))
    extra_requests = max(0, len(rows) - expected_calls)
    non_ok_without_error = [
        {"run_id": row.get("run_id"), "seq": row.get("seq"), "status": row.get("status")}
        for row in rows
        if row.get("status") != "ok" and not str(row.get("error") or "").strip()
    ]
    run_info_fatal = []
    if isinstance(run_info, dict):
        fatal = run_info.get("fatal_errors")
        if isinstance(fatal, list):
            run_info_fatal = [str(item) for item in fatal]
    all_runs_complete = all(run["requests_complete"] for run in runs)
    accounting_ok = (
        present
        and not row_errors
        and expected_calls == EXPECTED_LLM_CALLS
        and len(rows) == expected_calls
        and accounted == EXPECTED_LLM_CALLS
        and counts["unknown"] == 0
        and missing_requests == 0
        and extra_requests == 0
        and not unexpected_rows
        and all_runs_complete
        and not non_ok_without_error
        and not run_info_fatal
    )
    metrics_summary = _metrics_file_summary(
        metrics_rows, metrics_errors, metrics_present, interval_ms, "trace_metrics.jsonl"
    )
    return {
        "summary": {
            "expected_llm_calls": expected_calls,
            "result_requests": len(rows),
            "status_counts": counts,
            "accounted_requests": accounted,
            "missing_requests": missing_requests,
            "extra_requests": extra_requests,
            "unexpected_run_rows": len(unexpected_rows),
            "unknown_status_count": counts["unknown"],
            "accounted_equals_expected": accounted == expected_calls == EXPECTED_LLM_CALLS,
            "all_runs_complete": all_runs_complete,
            "accounting_ok": accounting_ok,
            "runs_expected": len(bundle_traces),
            "runs_with_results": sum(1 for run in runs if run["result_requests"] > 0),
            "parse_errors": list(row_errors),
            "run_info_present": run_info is not None,
            "run_info_error": run_info_error,
            "run_info_fatal_errors": run_info_fatal,
            "non_ok_error_missing": non_ok_without_error,
            "non_ok_requests": _non_ok_requests(rows),
        },
        "metrics": metrics_summary,
        "runs": runs,
    }


def _build_group_report(
    group: dict[str, Any],
    rows: list[dict[str, Any]],
    kv_cache_size_tokens: int | None,
    metrics_rows: list[dict[str, Any]],
    metrics_present: bool,
    metrics_errors: list[str],
    metrics_label: str,
    interval_ms: float | None,
 ) -> dict[str, Any]:
    group_id = str(group.get("group_id"))
    warm_repeats = _int_or_none(group.get("warm_repeats"))
    if warm_repeats is None:
        warm_repeats = 3
    expected_requests = 1 + warm_repeats
    ordered_rows = sorted(rows, key=_row_sort_key)
    counts = _status_counts(ordered_rows)
    cold_rows = [
        row
        for row in ordered_rows
        if row.get("request_kind") == "cold"
        or (row.get("request_kind") is None and _int_or_none(row.get("request_index")) == 0)
    ]
    warm_rows = [
        row
        for row in ordered_rows
        if row.get("request_kind") == "warm"
        or (
            row.get("request_kind") is None
            and (_int_or_none(row.get("request_index")) or 0) > 0
        )
    ]
    cold_row = min(cold_rows, key=_row_sort_key) if cold_rows else None
    cold_info = {
        "present": cold_row is not None,
        "status": cold_row.get("status") if cold_row is not None else None,
        "prompt_tokens": cold_row.get("prompt_tokens") if cold_row is not None else None,
        "cached_tokens": cold_row.get("cached_tokens") if cold_row is not None else None,
        "prefix_hit_ratio": cold_row.get("prefix_hit_ratio") if cold_row is not None else None,
        "ttft_ms": None,
        "latency_ms": cold_row.get("latency_ms") if cold_row is not None else None,
        "error": cold_row.get("error") if cold_row is not None else None,
        "reason": None,
    }
    if cold_row is None:
        cold_info["reason"] = "no cold request result row for this group"
    elif cold_row.get("status") == "ok" and _is_num(cold_row.get("ttft_ms")):
        cold_info["ttft_ms"] = float(cold_row["ttft_ms"])
    else:
        cold_info["reason"] = (
            f"cold request status={cold_row.get('status')}; ttft_ms unavailable"
        )
    if cold_info["prefix_hit_ratio"] is None and cold_row is not None:
        prompt = _num(cold_row.get("prompt_tokens"))
        cached = _num(cold_row.get("cached_tokens"))
        if prompt is not None and cached is not None and prompt > 0:
            cold_info["prefix_hit_ratio"] = cached / prompt
    warm_requests = [_compact_row(row) for row in warm_rows]
    warm_ttft = _ttft_stats(warm_rows)
    prefix_all = _prefix_stats(ordered_rows)
    prefix_cold = _prefix_stats([cold_row] if cold_row is not None else [])
    prefix_warm = _prefix_stats(warm_rows)
    warm_hits = [
        row
        for row in warm_rows
        if (_num(row.get("cached_tokens")) or 0) > 0
    ]
    window_start, window_end = _window_from_rows(ordered_rows)
    missing_reason = None if ordered_rows else "no result rows for this group; cannot define a metrics window"
    kv = _kv_peak(
        metrics_rows, metrics_present, metrics_errors, window_start, window_end,
        kv_cache_size_tokens, interval_ms, metrics_label, missing_reason,
    )
    missing_requests = max(0, expected_requests - len(ordered_rows))
    extra_requests = max(0, len(ordered_rows) - expected_requests)
    complete = (
        len(ordered_rows) == expected_requests
        and len(cold_rows) == 1
        and len(warm_rows) == warm_repeats
        and counts["unknown"] == 0
    )
    return {
        "group_id": group_id,
        "task_id": group.get("task_id"),
        "profile": group.get("profile"),
        "tools_count": group.get("tools_count"),
        "schema_chars": group.get("schema_chars"),
        "schema_tokens_est": group.get("schema_tokens_est"),
        "expected_requests": expected_requests,
        "sent_requests": len(ordered_rows),
        "missing_requests": missing_requests,
        "extra_requests": extra_requests,
        "status_counts": counts,
        "complete": complete,
        "cold": cold_info,
        "warm_requests": warm_requests,
        "warm_ttft": warm_ttft,
        "cold_ttft_ms": cold_info.get("ttft_ms"),
        "warm_ttft_p50_ms": warm_ttft.get("p50_ms"),
        "warm_ttft_p95_ms": warm_ttft.get("p95_ms"),
        "prefix": {
            "all": prefix_all,
            "cold": prefix_cold,
            "warm": prefix_warm,
        },
        "prefix_hit_rate": prefix_all.get("prefix_hit_rate"),
        "cold_prefix_hit_ratio": cold_info.get("prefix_hit_ratio"),
        "warm_prefix_hit_rate": prefix_warm.get("prefix_hit_rate"),
        "warm_rows_with_cached_positive": len(warm_hits),
        "warm_rows_total": len(warm_rows),
        "kv": kv,
        "requests": [_compact_row(row) for row in ordered_rows],
    }


def _build_group_stage(
    bundle_groups: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    row_errors: list[str],
    present: bool,
    metrics_rows: list[dict[str, Any]],
    metrics_errors: list[str],
    metrics_present: bool,
    interval_ms: float | None,
    kv_cache_size_tokens: int | None,
    run_info: dict[str, Any] | None,
    run_info_error: str | None,
 ) -> dict[str, Any]:
    rows_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        group_id = row.get("group_id")
        if isinstance(group_id, str):
            rows_by_group.setdefault(group_id, []).append(row)
    group_reports: list[dict[str, Any]] = []
    for group in bundle_groups:
        group_id = str(group.get("group_id"))
        group_reports.append(_build_group_report(
            group, rows_by_group.get(group_id, []), kv_cache_size_tokens, metrics_rows,
            metrics_present, metrics_errors, "group_metrics.jsonl", interval_ms,
        ))
    expected_ids = {str(group.get("group_id")) for group in bundle_groups}
    unexpected_rows = [
        row
        for row in rows
        if not isinstance(row.get("group_id"), str) or row.get("group_id") not in expected_ids
    ]
    expected_requests = 0
    for group in bundle_groups:
        warm_repeats_raw = _int_or_none(group.get("warm_repeats"))
        expected_requests += 1 + (warm_repeats_raw if warm_repeats_raw is not None else 3)
    counts = _status_counts(rows)
    accounted = counts["ok"] + counts["skipped_context_overflow"] + counts["error"]
    missing_requests = max(0, expected_requests - len(rows))
    extra_requests = max(0, len(rows) - expected_requests)
    non_ok_without_error = [
        {"group_id": row.get("group_id"), "request_index": row.get("request_index"), "status": row.get("status")}
        for row in rows
        if row.get("status") != "ok" and not str(row.get("error") or "").strip()
    ]
    run_info_fatal = []
    if isinstance(run_info, dict):
        fatal = run_info.get("fatal_errors")
        if isinstance(fatal, list):
            run_info_fatal = [str(item) for item in fatal]
    all_groups_complete = all(report["complete"] for report in group_reports)
    all_groups_cold_warm_ttft = all(
        report["cold"].get("ttft_ms") is not None
        and report["warm_ttft"].get("count", 0) > 0
        for report in group_reports
    )
    all_groups_prefix = all(
        report["prefix"]["all"].get("count", 0) > 0
        and report["prefix"]["warm"].get("count", 0) > 0
        for report in group_reports
    )
    all_groups_warm_hit = all(
        report["warm_rows_with_cached_positive"] > 0
        for report in group_reports
    )
    accounting_ok = (
        present
        and not row_errors
        and len(bundle_groups) == EXPECTED_GROUPS
        and expected_requests == EXPECTED_GROUPS * 4
        and len(rows) == expected_requests
        and accounted == expected_requests
        and counts["unknown"] == 0
        and missing_requests == 0
        and extra_requests == 0
        and not unexpected_rows
        and all_groups_complete
        and not non_ok_without_error
        and not run_info_fatal
    )
    metrics_summary = _metrics_file_summary(
        metrics_rows, metrics_errors, metrics_present, interval_ms, "group_metrics.jsonl"
    )
    return {
        "summary": {
            "groups_expected": EXPECTED_GROUPS,
            "groups_with_results": sum(1 for report in group_reports if report["sent_requests"] > 0),
            "expected_requests": expected_requests,
            "result_requests": len(rows),
            "status_counts": counts,
            "accounted_requests": accounted,
            "missing_requests": missing_requests,
            "extra_requests": extra_requests,
            "unexpected_group_rows": len(unexpected_rows),
            "all_groups_complete": all_groups_complete,
            "all_groups_cold_warm_ttft": all_groups_cold_warm_ttft,
            "all_groups_prefix": all_groups_prefix,
            "all_groups_warm_hit": all_groups_warm_hit,
            "accounting_ok": accounting_ok,
            "parse_errors": list(row_errors),
            "run_info_present": run_info is not None,
            "run_info_error": run_info_error,
            "run_info_fatal_errors": run_info_fatal,
            "non_ok_error_missing": non_ok_without_error,
            "non_ok_requests": _non_ok_requests(rows),
        },
        "metrics": metrics_summary,
        "groups": group_reports,
        "declaration_tax": _build_declaration_tax(bundle_groups, group_reports),
    }


def _build_declaration_tax(
    bundle_groups: list[dict[str, Any]],
    group_reports: list[dict[str, Any]],
 ) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for group in bundle_groups:
        task_id = group.get("task_id")
        if isinstance(task_id, str):
            by_task.setdefault(task_id, []).append(group)
    reports = {str(report["group_id"]): report for report in group_reports}
    tax: list[dict[str, Any]] = []
    for task_id in sorted(by_task):
        profile_rows: list[dict[str, Any]] = []
        for profile in ("oracle", "pool20", "pool40"):
            group = next(
                (item for item in by_task[task_id] if item.get("profile") == profile),
                None,
            )
            if group is None:
                profile_rows.append({
                    "profile": profile,
                    "group_id": None,
                    "missing_reason": f"group for {task_id}/{profile} missing from bundle",
                })
                continue
            report = reports.get(str(group.get("group_id")))
            if report is None:
                profile_rows.append({
                    "profile": profile,
                    "group_id": group.get("group_id"),
                    "missing_reason": "group report missing",
                })
                continue
            profile_rows.append({
                "profile": profile,
                "group_id": group.get("group_id"),
                "tools_count": group.get("tools_count"),
                "schema_chars": group.get("schema_chars"),
                "schema_tokens_est": group.get("schema_tokens_est"),
                "cold_prompt_tokens": report["cold"].get("prompt_tokens"),
                "cold_cached_tokens": report["cold"].get("cached_tokens"),
                "cold_prefix_hit_ratio": report["cold"].get("prefix_hit_ratio"),
                "cold_ttft_ms": report["cold"].get("ttft_ms"),
                "warm_ttft_p50_ms": report["warm_ttft"].get("p50_ms"),
                "warm_ttft_p95_ms": report["warm_ttft"].get("p95_ms"),
                "warm_prefix_hit_rate": report.get("warm_prefix_hit_rate"),
                "kv_peak_usage_perc": report["kv"].get("kv_peak_usage_perc"),
                "missing_reason": None,
            })
        oracle = next((row for row in profile_rows if row.get("profile") == "oracle"), {})
        deltas: dict[str, Any] = {}
        for row in profile_rows:
            profile = row.get("profile")
            entry: dict[str, Any] = {}
            for metric in ("cold_prompt_tokens", "cold_ttft_ms", "warm_ttft_p50_ms"):
                left = row.get(metric)
                right = oracle.get(metric)
                delta = _sub(left, right)
                left_num = _num(left)
                right_num = _num(right)
                ratio = None
                if left_num is not None and right_num is not None and right_num != 0:
                    ratio = _round3(left_num / right_num)
                entry[metric] = {"delta_vs_oracle": delta, "ratio_vs_oracle": ratio}
            deltas[str(profile)] = entry
        tax.append({
            "task_id": task_id,
            "profiles": profile_rows,
            "deltas_vs_oracle": deltas,
            "ttft_scope_note": (
                "TTFT measured with max_tokens=1 stream: prefill-dominated; includes scheduling and first-chunk overhead"
            ),
        })
    return tax


def _intervals(values: list[Any]) -> list[float]:
    numeric = [_num(value) for value in values]
    if any(value is None for value in numeric):
        return []
    clean = [float(value) for value in numeric if value is not None]
    return [round(clean[index] - clean[index - 1], 3) for index in range(1, len(clean))]


def _build_pace_run(
    run_id: str,
    trace: dict[str, Any] | None,
    rows: list[dict[str, Any]],
    run_info_run: dict[str, Any] | None,
    trace_run: dict[str, Any] | None,
    kv_cache_size_tokens: int | None,
    metrics_rows: list[dict[str, Any]],
    metrics_present: bool,
    metrics_errors: list[str],
    metrics_label: str,
    interval_ms: float | None,
 ) -> dict[str, Any]:
    calls = _calls_of(trace)
    expected_count = len(calls)
    if trace is None:
        expected_count = _int_or_none(run_info_run.get("expected_llm_calls")) if isinstance(run_info_run, dict) else 0
        expected_count = expected_count or 0
    ordered_rows = sorted(rows, key=_row_sort_key)
    counts = _status_counts(ordered_rows)
    missing_requests = max(0, expected_count - len(ordered_rows))
    extra_requests = max(0, len(ordered_rows) - expected_count)
    if expected_count > 0:
        requests_complete = len(ordered_rows) == expected_count and counts["unknown"] == 0
    else:
        requests_complete = len(ordered_rows) > 0 and counts["unknown"] == 0
    non_ok_without_error = [
        row.get("seq")
        for row in ordered_rows
        if row.get("status") != "ok" and not str(row.get("error") or "").strip()
    ]
    prefix_all = _prefix_stats(ordered_rows)
    cold_rows = [row for row in ordered_rows if _num(row.get("cached_tokens")) == 0]
    warm_rows = [row for row in ordered_rows if (_num(row.get("cached_tokens")) or 0) > 0]
    ttft_all = _ttft_stats(ordered_rows)
    ttft_cold = _ttft_stats(cold_rows)
    ttft_warm = _ttft_stats(warm_rows)
    first_row = ordered_rows[0] if ordered_rows else None
    first_request = _first_ttft_info(first_row, "first request")
    scheduled_values: Any = None
    if isinstance(run_info_run, dict) and isinstance(run_info_run.get("scheduled_offsets_ms"), list):
        scheduled_values = run_info_run.get("scheduled_offsets_ms")
    if scheduled_values is None:
        scheduled_values = [row.get("scheduled_offset_ms") for row in ordered_rows]
    actual_values: Any = None
    if isinstance(run_info_run, dict) and isinstance(run_info_run.get("actual_send_offsets_ms"), list):
        actual_values = run_info_run.get("actual_send_offsets_ms")
    if actual_values is None:
        actual_values = [row.get("actual_send_offset_ms") for row in ordered_rows]
    requests = []
    for row in ordered_rows:
        compact = _compact_row(row) or {}
        compact.update({
            "scheduled_offset_ms": row.get("scheduled_offset_ms"),
            "actual_send_offset_ms": row.get("actual_send_offset_ms"),
            "schedule_delay_ms": row.get("schedule_delay_ms"),
            "response_end_offset_ms": row.get("response_end_offset_ms"),
            "started_at_unix": row.get("started_at_unix"),
            "ended_at_unix": row.get("ended_at_unix"),
        })
        requests.append(compact)
    window_start, window_end = _window_from_rows(ordered_rows)
    missing_reason = None if ordered_rows else "no result rows for this pace stream; cannot define a metrics window"
    kv = _kv_peak(
        metrics_rows, metrics_present, metrics_errors, window_start, window_end,
        kv_cache_size_tokens, interval_ms, metrics_label, missing_reason,
    )
    reference: dict[str, Any] = {}
    delta: dict[str, Any] = {}
    if trace_run is not None:
        reference = {
            "run_id": run_id,
            "first_request_ttft_ms": trace_run.get("first_request_ttft_ms"),
            "first_tool_call_ttft_ms": trace_run.get("first_tool_call_ttft_ms"),
            "ttft_all_p50_ms": trace_run.get("ttft_all_p50_ms"),
            "ttft_all_p95_ms": trace_run.get("ttft_all_p95_ms"),
            "ttft_cold_p50_ms": trace_run.get("ttft_cold_p50_ms"),
            "ttft_warm_p50_ms": trace_run.get("ttft_warm_p50_ms"),
            "prefix_hit_rate": trace_run.get("prefix_hit_rate"),
            "warm_prefix_hit_rate": trace_run.get("warm_prefix_hit_rate"),
        }
        delta = {
            "first_request_ttft_delta_ms": _sub(first_request.get("ttft_ms"), reference.get("first_request_ttft_ms")),
            "ttft_all_p50_delta_ms": _sub(ttft_all.get("p50_ms"), reference.get("ttft_all_p50_ms")),
            "ttft_cold_p50_delta_ms": _sub(ttft_cold.get("p50_ms"), reference.get("ttft_cold_p50_ms")),
            "ttft_warm_p50_delta_ms": _sub(ttft_warm.get("p50_ms"), reference.get("ttft_warm_p50_ms")),
        }
    return {
        "run_id": run_id,
        "expected_llm_calls": expected_count,
        "result_requests": len(ordered_rows),
        "status_counts": counts,
        "missing_requests": missing_requests,
        "extra_requests": extra_requests,
        "requests_complete": requests_complete,
        "prefix": {
            "all": prefix_all,
            "cold_cached_zero": _prefix_stats(cold_rows),
            "warm_cached_positive": _prefix_stats(warm_rows),
        },
        "prefix_hit_rate": prefix_all.get("prefix_hit_rate"),
        "warm_prefix_hit_rate": _prefix_stats(warm_rows).get("prefix_hit_rate"),
        "ttft": {
            "all_ok": ttft_all,
            "cold_cached_zero_ok": ttft_cold,
            "warm_cached_positive_ok": ttft_warm,
        },
        "first_request": first_request,
        "first_request_ttft_ms": first_request.get("ttft_ms"),
        "ttft_all_p50_ms": ttft_all.get("p50_ms"),
        "ttft_all_p95_ms": ttft_all.get("p95_ms"),
        "ttft_cold_p50_ms": ttft_cold.get("p50_ms"),
        "ttft_warm_p50_ms": ttft_warm.get("p50_ms"),
        "scheduled_offsets_ms": scheduled_values,
        "scheduled_intervals_ms": _intervals(scheduled_values),
        "actual_send_offsets_ms": actual_values,
        "actual_intervals_ms": _intervals(actual_values),
        "requests": requests,
        "kv": kv,
        "stage_a_reference": reference,
        "stage_a_delta": delta,
        "non_ok_error_missing_seqs": non_ok_without_error,
    }


def _build_pace_stage(
    bundle_traces: list[dict[str, Any]],
    pace_run_ids: list[str],
    trace_by_id: dict[str, dict[str, Any]],
    trace_stage_runs: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    row_errors: list[str],
    present: bool,
    metrics_rows: list[dict[str, Any]],
    metrics_errors: list[str],
    metrics_present: bool,
    interval_ms: float | None,
    kv_cache_size_tokens: int | None,
    run_info: dict[str, Any] | None,
    run_info_error: str | None,
 ) -> dict[str, Any]:
    rows_by_run: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        run_id = row.get("run_id")
        if isinstance(run_id, str):
            rows_by_run.setdefault(run_id, []).append(row)
    info_runs: dict[str, dict[str, Any]] = {}
    if isinstance(run_info, dict) and isinstance(run_info.get("runs"), list):
        for entry in run_info["runs"]:
            if isinstance(entry, dict) and isinstance(entry.get("run_id"), str):
                info_runs[entry["run_id"]] = entry
    runs: list[dict[str, Any]] = []
    for run_id in pace_run_ids:
        runs.append(_build_pace_run(
            run_id, trace_by_id.get(run_id), rows_by_run.get(run_id, []),
            info_runs.get(run_id), trace_stage_runs.get(run_id), kv_cache_size_tokens,
            metrics_rows, metrics_present, metrics_errors, "pace_metrics.jsonl", interval_ms,
        ))
    expected_ids = set(pace_run_ids)
    unexpected_rows = [
        row
        for row in rows
        if not isinstance(row.get("run_id"), str) or row.get("run_id") not in expected_ids
    ]
    expected_requests = sum(run["expected_llm_calls"] for run in runs)
    counts = _status_counts(rows)
    accounted = counts["ok"] + counts["skipped_context_overflow"] + counts["error"]
    missing_requests = max(0, expected_requests - len(rows))
    extra_requests = max(0, len(rows) - expected_requests)
    non_ok_without_error = [
        {"run_id": row.get("run_id"), "seq": row.get("seq"), "status": row.get("status")}
        for row in rows
        if row.get("status") != "ok" and not str(row.get("error") or "").strip()
    ]
    run_info_fatal = []
    if isinstance(run_info, dict):
        fatal = run_info.get("fatal_errors")
        if isinstance(fatal, list):
            run_info_fatal = [str(item) for item in fatal]
    all_runs_complete = all(run["requests_complete"] for run in runs)
    accounting_ok = (
        present
        and not row_errors
        and len(pace_run_ids) == EXPECTED_REAL_PACE
        and len(rows) == expected_requests
        and accounted == expected_requests
        and counts["unknown"] == 0
        and missing_requests == 0
        and extra_requests == 0
        and not unexpected_rows
        and all_runs_complete
        and not non_ok_without_error
        and not run_info_fatal
    )
    metrics_summary = _metrics_file_summary(
        metrics_rows, metrics_errors, metrics_present, interval_ms, "pace_metrics.jsonl"
    )
    waiting = _metric_values(metrics_rows, "num_requests_waiting")
    running = _metric_values(metrics_rows, "num_requests_running")
    if waiting["available"]:
        observed: bool | None = waiting["positive_samples"] > 0
        if observed:
            conclusion: str | None = (
                f"observed queueing: waiting>0 in {waiting['positive_samples']}/{waiting['samples']} "
                f"valid samples, max num_requests_waiting={waiting['max']}"
            )
        else:
            declared = run_info.get("declared_max_num_seqs") if isinstance(run_info, dict) else None
            conclusion = (
                f"no queueing observed: waiting==0 in all {waiting['samples']} valid samples "
                f"(max_num_seqs={declared}, sampling_interval_ms={interval_ms})"
            )
    else:
        observed = None
        conclusion = None
    queueing = {
        "waiting": waiting,
        "running": running,
        "observed_queueing": observed,
        "conclusion": conclusion,
        "sampling_interval_ms": interval_ms,
        "note": (
            "queueing is judged only from sampled num_requests_waiting>0 during stage C; "
            "sampling can miss short waits"
        ),
    }
    return {
        "summary": {
            "streams_expected": EXPECTED_REAL_PACE,
            "streams_with_results": sum(1 for run in runs if run["result_requests"] > 0),
            "expected_requests": expected_requests,
            "result_requests": len(rows),
            "status_counts": counts,
            "accounted_requests": accounted,
            "missing_requests": missing_requests,
            "extra_requests": extra_requests,
            "unexpected_run_rows": len(unexpected_rows),
            "all_runs_complete": all_runs_complete,
            "accounting_ok": accounting_ok,
            "parse_errors": list(row_errors),
            "run_info_present": run_info is not None,
            "run_info_error": run_info_error,
            "run_info_fatal_errors": run_info_fatal,
            "non_ok_error_missing": non_ok_without_error,
            "non_ok_requests": _non_ok_requests(rows),
        },
        "run_info": {
            "present": run_info is not None,
            "error": run_info_error,
            "started_at": run_info.get("started_at") if isinstance(run_info, dict) else None,
            "ended_at": run_info.get("ended_at") if isinstance(run_info, dict) else None,
            "streams": run_info.get("streams") if isinstance(run_info, dict) else None,
            "concurrency": run_info.get("concurrency") if isinstance(run_info, dict) else None,
            "declared_max_num_seqs": run_info.get("declared_max_num_seqs") if isinstance(run_info, dict) else None,
            "declared_max_num_seqs_source": run_info.get("declared_max_num_seqs_source") if isinstance(run_info, dict) else None,
            "t_zero_utc": run_info.get("t_zero_utc") if isinstance(run_info, dict) else None,
            "offset_definition": run_info.get("offset_definition") if isinstance(run_info, dict) else None,
            "pre_stage_reset": run_info.get("pre_stage_reset") if isinstance(run_info, dict) else None,
            "fatal_errors": run_info_fatal,
            "metrics": run_info.get("metrics") if isinstance(run_info, dict) else None,
        },
        "metrics": metrics_summary,
        "queueing": queueing,
        "runs": runs,
    }


def _preflight_summary(preflight: dict[str, Any] | None, error: str | None) -> dict[str, Any]:
    if preflight is None:
        return {"present": False, "error": error, "ok": None, "errors": [], "warnings": [], "checks": {}}
    raw_checks = preflight.get("checks")
    checks: dict[str, Any] = raw_checks if isinstance(raw_checks, dict) else {}
    slim_checks: dict[str, Any] = {}
    for name, value in checks.items():
        if not isinstance(value, dict):
            slim_checks[str(name)] = {"ok": None, "error": "invalid check record"}
            continue
        record: dict[str, Any] = {
            "ok": value.get("ok"),
            "error": value.get("error"),
            "skipped": value.get("skipped", False),
        }
        if name == "warm_cache":
            record.update({
                "cold_cached_tokens": value.get("cold_cached_tokens"),
                "warm_cached_tokens": value.get("warm_cached_tokens"),
            })
        if name == "tools_request":
            record.update({
                "status": value.get("status"),
                "http_status": value.get("http_status"),
                "prompt_tokens": value.get("prompt_tokens"),
                "cached_tokens": value.get("cached_tokens"),
            })
        slim_checks[str(name)] = record
    return {
        "present": True,
        "error": None,
        "ok": preflight.get("ok"),
        "errors": preflight.get("errors") if isinstance(preflight.get("errors"), list) else [],
        "warnings": preflight.get("warnings") if isinstance(preflight.get("warnings"), list) else [],
        "started_at": preflight.get("started_at"),
        "ended_at": preflight.get("ended_at"),
        "base_url": preflight.get("base_url"),
        "expected_model": preflight.get("expected_model"),
        "max_model_len": preflight.get("max_model_len"),
        "max_model_len_source": preflight.get("max_model_len_source"),
        "checks": slim_checks,
    }


def _git_info() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(CODE_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except Exception as exc:
        return {"commit": None, "source": f"git rev-parse HEAD in {CODE_ROOT}", "error": f"{type(exc).__name__}: {exc}"}
    if completed.returncode != 0 or not completed.stdout.strip():
        return {
            "commit": None,
            "source": f"git rev-parse HEAD in {CODE_ROOT}",
            "error": (completed.stderr or completed.stdout or "").strip() or f"exit code {completed.returncode}",
        }
    return {"commit": completed.stdout.strip(), "source": f"git rev-parse HEAD in {CODE_ROOT}", "error": None}


def _parse_requirements_lock(
    text: str | None, error: str | None, present: bool
 ) -> dict[str, Any]:
    if text is None:
        return {
            "present": present,
            "error": error,
            "sha256": None,
            "package_count": 0,
            "vllm_lines": [],
            "vllm_version": None,
        }
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    vllm_lines = [line for line in lines if line.lower().startswith("vllm==")]
    vllm_version = vllm_lines[0].split("==", 1)[1] if vllm_lines else None
    return {
        "present": True,
        "error": None,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "package_count": len(lines),
        "vllm_lines": vllm_lines,
        "vllm_version": vllm_version,
    }


def _build_environment(
    preflight_summary: dict[str, Any],
    preflight: dict[str, Any] | None,
    log_a: dict[str, Any],
    log_c: dict[str, Any],
    lock_info: dict[str, Any],
    trace_run_info: dict[str, Any] | None,
    group_run_info: dict[str, Any] | None,
    pace_run_info: dict[str, Any] | None,
    replay_counts: dict[str, Any],
    model_revision_override: str | None = None,
    model_revision_source_override: str | None = None,
) -> dict[str, Any]:
    raw_env = preflight.get("environment") if isinstance(preflight, dict) else None
    env: dict[str, Any] = raw_env if isinstance(raw_env, dict) else {}
    raw_nvidia = env.get("nvidia_smi")
    nvidia: dict[str, Any] = raw_nvidia if isinstance(raw_nvidia, dict) else {}
    nvidia_output = nvidia.get("output") if isinstance(nvidia.get("output"), str) else None
    gpu = _parse_nvidia_output(nvidia_output)
    gpu["nvidia_smi_available"] = bool(nvidia.get("available")) if nvidia else False
    gpu["nvidia_smi_error"] = nvidia.get("error") if nvidia else "preflight nvidia_smi missing"
    gpu["source"] = "preflight nvidia-smi" if nvidia_output else None
    if not gpu["devices"]:
        log_gpu_lines = list(log_a.get("gpu_log_lines") or []) + list(log_c.get("gpu_log_lines") or [])
        log_devices: list[str] = []
        for line in log_gpu_lines:
            match = re.search(r"GPU\s+\d+:\s*(.+)$", line)
            if match is not None:
                log_devices.append(match.group(1).strip())
        gpu["log_gpu_lines"] = log_gpu_lines
        if log_devices:
            gpu["devices"] = log_devices
            gpu["source"] = "vLLM startup log fallback"
    params_a = log_a.get("params", {})
    params_c = log_c.get("params", {})
    if not isinstance(params_a, dict):
        params_a = {}
    if not isinstance(params_c, dict):
        params_c = {}
    python = env.get("python")
    python_source = "preflight environment.python" if python else None
    if not python:
        for candidate in (trace_run_info, group_run_info, pace_run_info):
            if isinstance(candidate, dict) and isinstance(candidate.get("client"), dict):
                candidate_python = candidate["client"].get("python")
                if candidate_python:
                    python = candidate_python
                    python_source = "run_info client.python"
                    break
    platform_value = env.get("platform")
    vllm_version = env.get("vllm_version")
    vllm_source = "preflight environment.vllm_version" if vllm_version else None
    if not vllm_version and lock_info.get("vllm_version"):
        vllm_version = lock_info["vllm_version"]
        vllm_source = "requirements.lock.txt"
    if not vllm_version and log_a.get("vllm_version"):
        vllm_version = log_a["vllm_version"]
        vllm_source = "vllm_stage_a.log"
    if not vllm_version and log_c.get("vllm_version"):
        vllm_version = log_c["vllm_version"]
        vllm_source = "vllm_stage_c.log"
    model_revision = env.get("model_revision")
    model_revision_source = env.get("model_revision_source")
    model_revision_recorded_on_host = model_revision is not None
    if model_revision is None and model_revision_override:
        model_revision = model_revision_override
        model_revision_source = (
            model_revision_source_override or "command line --model-revision"
        )
    served_models = env.get("served_models") if isinstance(env.get("served_models"), list) else []
    model_name = (
        preflight_summary.get("expected_model")
        or params_a.get("served_model_name")
        or params_a.get("model")
    )
    max_model_len = preflight_summary.get("max_model_len") or env.get("max_model_len")
    max_model_len_source = (
        preflight_summary.get("max_model_len_source") or env.get("max_model_len_source")
    )
    if max_model_len is None and params_a.get("max_model_len") is not None:
        max_model_len = params_a["max_model_len"]
        max_model_len_source = "stage A launch args (log)"
    kv_values_a = log_a.get("kv_cache_size_values") or []
    kv_values_c = log_c.get("kv_cache_size_values") or []
    kv_size_tokens = None
    kv_size_source = None
    if kv_values_a:
        kv_size_tokens = kv_values_a[0]
        kv_size_source = "vllm_stage_a.log"
    elif kv_values_c:
        kv_size_tokens = kv_values_c[0]
        kv_size_source = "vllm_stage_c.log"
    max_num_seqs_a = params_a.get("max_num_seqs")
    max_num_seqs_c = params_c.get("max_num_seqs")
    gpu_mem_util = params_a.get("gpu_memory_utilization")
    if gpu_mem_util is None:
        gpu_mem_util = params_c.get("gpu_memory_utilization")
    gpu_mem_source = "stage launch args" if gpu_mem_util is not None else None
    if gpu_mem_util is None and vllm_version == "0.11.0":
        non_default_lines = [
            line
            for log in (log_a, log_c)
            for line in (log.get("launch_args_lines") or [])
            if "non-default args" in line
        ]
        if non_default_lines:
            gpu_mem_util = 0.9
            gpu_mem_source = (
                "vLLM 0.11.0 default 0.90 (omitted from non-default args; not passed explicitly or equal to default)"
            )
    enable_prefix_a = params_a.get("enable_prefix_caching")
    enable_prefix_c = params_c.get("enable_prefix_caching")
    raw_preflight_checks = preflight_summary.get("checks")
    preflight_checks: dict[str, Any] = raw_preflight_checks if isinstance(raw_preflight_checks, dict) else {}
    reset_preflight_ok = None
    reset_check = preflight_checks.get("reset_prefix_cache")
    if isinstance(reset_check, dict):
        reset_preflight_ok = reset_check.get("ok")
    trace_reset_calls = trace_run_info.get("reset_calls") if isinstance(trace_run_info, dict) else None
    group_reset_calls = group_run_info.get("reset_calls") if isinstance(group_run_info, dict) else None
    pace_pre_stage_reset = None
    run_info_pre_stage_reset = None
    if isinstance(pace_run_info, dict):
        pre_reset = pace_run_info.get("pre_stage_reset")
        if isinstance(pre_reset, dict):
            pace_pre_stage_reset = pre_reset.get("ok")
            run_info_pre_stage_reset = pre_reset
    git = _git_info()
    timings = {
        "preflight": {
            "started_at": preflight_summary.get("started_at"),
            "ended_at": preflight_summary.get("ended_at"),
        },
        "trace": {
            "started_at": trace_run_info.get("started_at") if isinstance(trace_run_info, dict) else None,
            "ended_at": trace_run_info.get("ended_at") if isinstance(trace_run_info, dict) else None,
        },
        "groups": {
            "started_at": group_run_info.get("started_at") if isinstance(group_run_info, dict) else None,
            "ended_at": group_run_info.get("ended_at") if isinstance(group_run_info, dict) else None,
        },
        "pace": {
            "started_at": pace_run_info.get("started_at") if isinstance(pace_run_info, dict) else None,
            "ended_at": pace_run_info.get("ended_at") if isinstance(pace_run_info, dict) else None,
        },
    }
    required = {
        "gpu_devices": bool(gpu.get("devices")),
        "gpu_memory_total_mib": gpu.get("memory_total_mib") is not None,
        "gpu_driver": gpu.get("driver_version") is not None,
        "python": python is not None,
        "vllm_version": vllm_version is not None,
        "model_revision": model_revision is not None,
        "served_model": model_name is not None,
        "max_model_len": max_model_len is not None,
        "launch_args_stage_a": bool(log_a.get("launch_args_lines")),
        "launch_args_stage_c": bool(log_c.get("launch_args_lines")),
        "max_num_seqs_stage_a": max_num_seqs_a is not None,
        "max_num_seqs_stage_c": max_num_seqs_c is not None,
        "gpu_memory_utilization": gpu_mem_util is not None,
        "enable_prefix_caching_stage_a": enable_prefix_a is True,
        "enable_prefix_caching_stage_c": enable_prefix_c is True,
        "kv_cache_size_tokens": kv_size_tokens is not None,
        "reset_prefix_cache_preflight": reset_preflight_ok is True,
        "requirements_lock": (
            lock_info.get("present") is True
            and lock_info.get("error") is None
            and lock_info.get("package_count", 0) > 0
        ),
        "git_commit": git.get("commit") is not None,
    }
    missing = [name for name, ok in required.items() if not ok]
    return {
        "gpu": gpu,
        "python": python,
        "python_source": python_source,
        "platform": platform_value,
        "vllm_version": vllm_version,
        "vllm_version_source": vllm_source,
        "model_revision": model_revision,
        "model_revision_source": model_revision_source,
        "model_revision_recorded_on_host": model_revision_recorded_on_host,
        "served_models": served_models,
        "model_name": model_name,
        "max_model_len": max_model_len,
        "max_model_len_source": max_model_len_source,
        "launch_args": {"stage_a": log_a, "stage_c": log_c},
        "max_num_seqs_stage_a": max_num_seqs_a,
        "max_num_seqs_stage_c": max_num_seqs_c,
        "gpu_memory_utilization": gpu_mem_util,
        "gpu_memory_utilization_source": gpu_mem_source,
        "enable_prefix_caching_stage_a": enable_prefix_a,
        "enable_prefix_caching_stage_c": enable_prefix_c,
        "kv_cache_size_tokens": kv_size_tokens,
        "kv_cache_size_source": kv_size_source,
        "kv_cache_size_values_stage_a": kv_values_a,
        "kv_cache_size_values_stage_c": kv_values_c,
        "reset_prefix_cache": {
            "preflight_ok": reset_preflight_ok,
            "trace_reset_calls": trace_reset_calls,
            "group_reset_calls": group_reset_calls,
            "pace_pre_stage_reset": pace_pre_stage_reset,
            "pace_pre_stage_reset_record": run_info_pre_stage_reset,
        },
        "requirements_lock": lock_info,
        "git": git,
        "timings": timings,
        "replay_counts": replay_counts,
        "preflight": preflight_summary,
        "completeness": {"required": required, "missing": missing},
    }


def _check(ok: bool, issues: list[str] | None = None, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"ok": bool(ok), "issues": list(issues or []), "details": details or {}}


def _build_acceptance(
    manifest: dict[str, Any],
    bundle_ok_issues: list[str],
    preflight_summary: dict[str, Any],
    environment: dict[str, Any],
    trace_stage: dict[str, Any],
    group_stage: dict[str, Any],
    pace_stage: dict[str, Any],
    limitations: list[str],
 ) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    checks["bundle_valid"] = _check(
        not bundle_ok_issues,
        bundle_ok_issues,
        {
            "selected_runs": manifest.get("selected_runs"),
            "swe": manifest.get("swe"),
            "science": manifest.get("science"),
            "status_counts": manifest.get("status_counts"),
            "llm_calls": manifest.get("llm_calls"),
            "groups": manifest.get("groups"),
            "real_pace_runs": manifest.get("real_pace_runs"),
            "complete": manifest.get("complete"),
            "errors": manifest.get("errors"),
        },
    )
    preflight_issues: list[str] = []
    if preflight_summary.get("error"):
        preflight_issues.append(str(preflight_summary["error"]))
    if preflight_summary.get("ok") is not True:
        preflight_issues.append("preflight ok is not true")
    if preflight_summary.get("errors"):
        preflight_issues.extend(str(item) for item in preflight_summary["errors"])
    checks["preflight_ok"] = _check(
        not preflight_issues,
        preflight_issues,
        {
            "present": preflight_summary.get("present"),
            "ok": preflight_summary.get("ok"),
            "warnings": preflight_summary.get("warnings"),
            "max_model_len": preflight_summary.get("max_model_len"),
            "checks": preflight_summary.get("checks"),
        },
    )
    env_missing = environment["completeness"]["missing"]
    checks["environment_complete"] = _check(
        not env_missing,
        [f"missing environment field: {name}" for name in env_missing],
        environment["completeness"]["required"],
    )
    launch_issues: list[str] = []
    if environment.get("max_num_seqs_stage_a") != 1:
        launch_issues.append(
            f"stage A max_num_seqs expected 1, got {environment.get('max_num_seqs_stage_a')!r}"
        )
    if environment.get("max_num_seqs_stage_c") != 8:
        launch_issues.append(
            f"stage C max_num_seqs expected 8, got {environment.get('max_num_seqs_stage_c')!r}"
        )
    if environment.get("enable_prefix_caching_stage_a") is not True:
        launch_issues.append("stage A enable_prefix_caching is not true")
    if environment.get("enable_prefix_caching_stage_c") is not True:
        launch_issues.append("stage C enable_prefix_caching is not true")
    checks["launch_config"] = _check(
        not launch_issues,
        launch_issues,
        {
            "stage_a_max_num_seqs": environment.get("max_num_seqs_stage_a"),
            "stage_c_max_num_seqs": environment.get("max_num_seqs_stage_c"),
            "gpu_memory_utilization": environment.get("gpu_memory_utilization"),
            "stage_a_enable_prefix_caching": environment.get("enable_prefix_caching_stage_a"),
            "stage_c_enable_prefix_caching": environment.get("enable_prefix_caching_stage_c"),
        },
    )
    trace_summary = trace_stage["summary"]
    trace_issues: list[str] = []
    if not trace_summary.get("accounting_ok"):
        trace_issues.append("trace accounting is not complete")
    if trace_summary.get("expected_llm_calls") != EXPECTED_LLM_CALLS:
        trace_issues.append(
            f"expected llm_calls={trace_summary.get('expected_llm_calls')}, want {EXPECTED_LLM_CALLS}"
        )
    if trace_summary.get("accounted_requests") != EXPECTED_LLM_CALLS:
        trace_issues.append(
            f"accounted requests={trace_summary.get('accounted_requests')}, want {EXPECTED_LLM_CALLS}"
        )
    if trace_summary.get("missing_requests") != 0:
        trace_issues.append(f"missing trace requests={trace_summary.get('missing_requests')}")
    if trace_summary.get("extra_requests") != 0:
        trace_issues.append(f"extra trace requests={trace_summary.get('extra_requests')}")
    if trace_summary.get("unknown_status_count") != 0:
        trace_issues.append(f"unknown trace statuses={trace_summary.get('unknown_status_count')}")
    if trace_summary.get("parse_errors"):
        trace_issues.append(f"trace results parse errors={len(trace_summary['parse_errors'])}")
    if trace_summary.get("non_ok_error_missing"):
        trace_issues.append(
            f"non-ok trace rows without error text={len(trace_summary['non_ok_error_missing'])}"
        )
    if trace_summary.get("run_info_fatal_errors"):
        trace_issues.append("trace run_info has fatal errors")
    checks["trace_accounting"] = _check(
        not trace_issues,
        trace_issues,
        {
            "expected_llm_calls": trace_summary.get("expected_llm_calls"),
            "ok": trace_summary.get("status_counts", {}).get("ok"),
            "skipped_context_overflow": trace_summary.get("status_counts", {}).get("skipped_context_overflow"),
            "error": trace_summary.get("status_counts", {}).get("error"),
            "unknown": trace_summary.get("status_counts", {}).get("unknown"),
            "accounted_requests": trace_summary.get("accounted_requests"),
            "missing_requests": trace_summary.get("missing_requests"),
            "extra_requests": trace_summary.get("extra_requests"),
            "runs_expected": trace_summary.get("runs_expected"),
            "runs_with_results": trace_summary.get("runs_with_results"),
        },
    )
    group_summary = group_stage["summary"]
    group_issues: list[str] = []
    if not group_summary.get("accounting_ok"):
        group_issues.append("group accounting is not complete")
    if group_summary.get("result_requests") != EXPECTED_GROUPS * 4:
        group_issues.append(
            f"group requests={group_summary.get('result_requests')}, want {EXPECTED_GROUPS * 4}"
        )
    if not group_summary.get("all_groups_complete"):
        group_issues.append("not all groups have 1 cold + 3 warm result rows")
    if not group_summary.get("all_groups_cold_warm_ttft"):
        group_issues.append("not every group has cold and warm TTFT")
    if not group_summary.get("all_groups_prefix"):
        group_issues.append("not every group has prefix token data")
    if group_summary.get("non_ok_error_missing"):
        group_issues.append("non-ok group rows without error text")
    if group_summary.get("parse_errors"):
        group_issues.append(f"group results parse errors={len(group_summary['parse_errors'])}")
    if group_summary.get("run_info_fatal_errors"):
        group_issues.append("group run_info has fatal errors")
    checks["group_accounting"] = _check(
        not group_issues,
        group_issues,
        {
            "groups_expected": group_summary.get("groups_expected"),
            "groups_with_results": group_summary.get("groups_with_results"),
            "expected_requests": group_summary.get("expected_requests"),
            "result_requests": group_summary.get("result_requests"),
            "status_counts": group_summary.get("status_counts"),
            "missing_requests": group_summary.get("missing_requests"),
            "extra_requests": group_summary.get("extra_requests"),
        },
    )
    checks["groups_warm_cache_hits"] = _check(
        bool(group_summary.get("all_groups_warm_hit")),
        [] if group_summary.get("all_groups_warm_hit") else ["not every group observed warm cached_tokens>0"],
        {
            "groups_with_warm_hit": sum(
                1
                for report in group_stage["groups"]
                if report.get("warm_rows_with_cached_positive", 0) > 0
            ),
            "groups_total": len(group_stage["groups"]),
        },
    )
    pace_summary = pace_stage["summary"]
    pace_issues: list[str] = []
    if not pace_summary.get("accounting_ok"):
        pace_issues.append("pace accounting is not complete")
    if pace_summary.get("result_requests") != pace_summary.get("expected_requests"):
        pace_issues.append("pace result count != expected count")
    if pace_summary.get("missing_requests") != 0:
        pace_issues.append(f"missing pace requests={pace_summary.get('missing_requests')}")
    if pace_summary.get("parse_errors"):
        pace_issues.append(f"pace results parse errors={len(pace_summary['parse_errors'])}")
    if pace_summary.get("run_info_fatal_errors"):
        pace_issues.append("pace run_info has fatal errors")
    if pace_summary.get("non_ok_error_missing"):
        pace_issues.append("non-ok pace rows without error text")
    checks["pace_accounting"] = _check(
        not pace_issues,
        pace_issues,
        {
            "streams_expected": pace_summary.get("streams_expected"),
            "streams_with_results": pace_summary.get("streams_with_results"),
            "expected_requests": pace_summary.get("expected_requests"),
            "result_requests": pace_summary.get("result_requests"),
            "status_counts": pace_summary.get("status_counts"),
            "missing_requests": pace_summary.get("missing_requests"),
        },
    )
    pace_info = pace_stage["run_info"]
    pace_config_issues: list[str] = []
    if not pace_info.get("present"):
        pace_config_issues.append("pace_run_info.json missing/unreadable")
    if pace_info.get("concurrency") != 4:
        pace_config_issues.append(
            f"pace concurrency expected 4, got {pace_info.get('concurrency')!r}"
        )
    if pace_info.get("declared_max_num_seqs") != 8:
        pace_config_issues.append(
            f"pace declared_max_num_seqs expected 8, got {pace_info.get('declared_max_num_seqs')!r}"
        )
    if environment.get("max_num_seqs_stage_c") != 8:
        pace_config_issues.append("stage C launch log max_num_seqs is not 8")
    checks["pace_config"] = _check(
        not pace_config_issues,
        pace_config_issues,
        {
            "concurrency": pace_info.get("concurrency"),
            "declared_max_num_seqs": pace_info.get("declared_max_num_seqs"),
            "stage_c_log_max_num_seqs": environment.get("max_num_seqs_stage_c"),
            "t_zero_utc": pace_info.get("t_zero_utc"),
            "offset_definition": pace_info.get("offset_definition"),
        },
    )
    pace_obs_issues: list[str] = []
    for run in pace_stage["runs"]:
        ttft_count = run["ttft"]["all_ok"].get("count", 0)
        if ttft_count <= 0:
            pace_obs_issues.append(f"{run['run_id']}: no TTFT observations")
    queueing = pace_stage["queueing"]
    if queueing["waiting"].get("available") is not True:
        pace_obs_issues.append("num_requests_waiting metric unavailable")
    if pace_stage["metrics"].get("kv_samples", 0) <= 0:
        pace_obs_issues.append("kv_cache_usage_perc unavailable in pace metrics")
    checks["pace_observations"] = _check(
        not pace_obs_issues,
        pace_obs_issues,
        {
            "observed_queueing": queueing.get("observed_queueing"),
            "conclusion": queueing.get("conclusion"),
            "waiting": queueing.get("waiting"),
            "sampling_interval_ms": queueing.get("sampling_interval_ms"),
        },
    )
    metrics_issues: list[str] = []
    for label, stage in (
        ("trace", trace_stage),
        ("groups", group_stage),
        ("pace", pace_stage),
    ):
        metric_summary = stage["metrics"]
        if not metric_summary.get("present"):
            metrics_issues.append(f"{label} metrics file missing")
        if metric_summary.get("parse_errors"):
            metrics_issues.append(
                f"{label} metrics parse errors={len(metric_summary['parse_errors'])}"
            )
        if metric_summary.get("samples_with_timestamp", 0) <= 0:
            metrics_issues.append(f"{label} metrics has no timestamped samples")
    checks["metrics_files_present"] = _check(
        not metrics_issues,
        metrics_issues,
        {
            "trace": trace_stage["metrics"],
            "groups": group_stage["metrics"],
            "pace": pace_stage["metrics"],
        },
    )
    kv_issues: list[str] = []
    for run in trace_stage["runs"]:
        if run["kv"].get("kv_peak_usage_perc") is None:
            kv_issues.append(
                f"trace:{run['run_id']}: {run['kv'].get('kv_peak_reason') or 'kv peak unavailable'}"
            )
    for group in group_stage["groups"]:
        if group["kv"].get("kv_peak_usage_perc") is None:
            kv_issues.append(
                f"group:{group['group_id']}: {group['kv'].get('kv_peak_reason') or 'kv peak unavailable'}"
            )
    for run in pace_stage["runs"]:
        if run["kv"].get("kv_peak_usage_perc") is None:
            kv_issues.append(
                f"pace:{run['run_id']}: {run['kv'].get('kv_peak_reason') or 'kv peak unavailable'}"
            )
    checks["kv_metrics_complete"] = _check(
        not kv_issues,
        kv_issues,
        {
            "trace_runs": len(trace_stage["runs"]),
            "groups": len(group_stage["groups"]),
            "pace_runs": len(pace_stage["runs"]),
            "kv_cache_size_tokens": environment.get("kv_cache_size_tokens"),
            "estimated_field": "kv_peak_tokens_est",
        },
    )
    checks["limitations_documented"] = _check(
        bool(limitations), [] if limitations else ["limitations list empty"]
    )
    failed = [name for name, check in checks.items() if not check["ok"]]
    return {
        "complete": not failed,
        "checks": checks,
        "failed": failed,
        "not_checked": [],
    }


def _limitations(environment: dict[str, Any]) -> list[str]:
    max_len = environment.get("max_model_len")
    limitations = [
        "Qwen tokenizer 与 DeepSeek token 不可直接对比：回放使用 Qwen2.5 tokenizer/引擎计数，不能把 S6 的 DeepSeek token 数直接等同。",
        "本批仅 24 条轨迹（SWE 12 + 科研 12；20 pass / 2 fail / 2 error），小样本、非随机代表性抽样。",
        "max_tokens=1 的流式请求是近似 prefill 主导的 TTFT，包含调度与首 chunk 开销，不等于完整生成延迟。",
        f"max_model_len={max_len}（可能受启动配置影响）；超长上下文请求只记 skipped_context_overflow，绝不截断 messages；覆盖以 465 去向为准。",
        "跨轮 prefix cache 行为不同于 DeepSeek API：每条轨迹/每组前调用 /reset_prefix_cache，轨迹内部多轮才允许重建前缀。",
        "TTFT 口径为从发送请求到首个含 choices 的 SSE chunk 到达；若首 chunk 仅 role/空内容，记为 first_choice_chunk_role_only 并保留 first_token_ttft_ms。",
        "KV 峰值来自每 100-200ms 轮询 /metrics 的采样最大值，可能低估瞬时峰值；kv_peak_tokens_est = 峰值比例 × 启动日志 KV cache size tokens，为估计值。",
        "阶段 C 按历史 ts 的偏移并发 4 流、服务端 max_num_seqs=8；客户端 sleep 与网络/调度抖动会影响实际发送偏移（已记录 actual_send_offsets_ms）。",
        "缺失指标写 null 并记录原因，不插值、不伪造。",
    ]
    if (
        environment.get("model_revision") is not None
        and environment.get("model_revision_recorded_on_host") is False
    ):
        limitations.append(
            "模型 revision 不是 GPU 主机采集记录，而是通过外部来源补充（"
            + str(environment.get("model_revision_source"))
            + "）；无法验证下载快照与该 commit 文件逐字节一致。"
        )
    if environment.get("gpu_memory_utilization_source"):
        limitations.append(
            "gpu_memory_utilization 来源："
            + str(environment.get("gpu_memory_utilization_source"))
        )
    return limitations


def _bundle_issues(
    manifest: dict[str, Any],
    bundle_traces: list[dict[str, Any]],
    bundle_groups: list[dict[str, Any]],
 ) -> list[str]:
    issues: list[str] = []
    if manifest.get("complete") is not True:
        issues.append(f"manifest complete={manifest.get('complete')!r}")
    if manifest.get("errors"):
        issues.append(f"manifest errors={len(manifest.get('errors', []))}")
    if manifest.get("selected_runs") != EXPECTED_SELECTED:
        issues.append(f"manifest selected_runs={manifest.get('selected_runs')!r}")
    if manifest.get("swe") != EXPECTED_SWE:
        issues.append(f"manifest swe={manifest.get('swe')!r}")
    if manifest.get("science") != EXPECTED_SCIENCE:
        issues.append(f"manifest science={manifest.get('science')!r}")
    if manifest.get("status_counts") != EXPECTED_STATUS_COUNTS:
        issues.append(f"manifest status_counts={manifest.get('status_counts')!r}")
    if manifest.get("llm_calls") != EXPECTED_LLM_CALLS:
        issues.append(f"manifest llm_calls={manifest.get('llm_calls')!r}")
    if manifest.get("groups") != EXPECTED_GROUPS:
        issues.append(f"manifest groups={manifest.get('groups')!r}")
    if manifest.get("real_pace_runs") != EXPECTED_REAL_PACE:
        issues.append(f"manifest real_pace_runs={manifest.get('real_pace_runs')!r}")
    if len(bundle_traces) != EXPECTED_SELECTED:
        issues.append(f"traces.jsonl lines={len(bundle_traces)}, want {EXPECTED_SELECTED}")
    if len(bundle_groups) != EXPECTED_GROUPS:
        issues.append(f"groups.jsonl lines={len(bundle_groups)}, want {EXPECTED_GROUPS}")
    expected_calls = sum(
        len(_calls_of(trace))
        for trace in bundle_traces
    )
    if expected_calls != EXPECTED_LLM_CALLS:
        issues.append(f"bundle calls sum={expected_calls}, want {EXPECTED_LLM_CALLS}")
    return issues


def collect_report(
    bundle_dir: str | Path,
    results_dir: str | Path,
    model_revision: str | None = None,
    model_revision_source: str | None = None,
) -> dict[str, Any]:
    bundle_path = Path(bundle_dir)
    results_path = Path(results_dir)
    manifest, manifest_error = _read_json(bundle_path / "manifest.json")
    if manifest is None:
        manifest = {"complete": False, "errors": [manifest_error or "manifest missing"]}
    bundle_traces, bundle_trace_errors, _ = _read_jsonl(bundle_path / "traces.jsonl")
    bundle_groups, bundle_group_errors, _ = _read_jsonl(bundle_path / "groups.jsonl")
    loaded = _load_results(results_path)
    log_a = parse_vllm_log(
        loaded["log_a_text"], "vllm_stage_a.log", loaded["log_a_present"]
    )
    if loaded["log_a_error"]:
        log_a["warnings"].append(loaded["log_a_error"])
    log_c = parse_vllm_log(
        loaded["log_c_text"], "vllm_stage_c.log", loaded["log_c_present"]
    )
    if loaded["log_c_error"]:
        log_c["warnings"].append(loaded["log_c_error"])
    preflight = loaded["preflight"]
    preflight_summary = _preflight_summary(preflight, loaded["preflight_error"])
    lock_info = _parse_requirements_lock(
        loaded["lock_text"], loaded["lock_error"], loaded["lock_present"]
    )
    trace_interval = _metrics_interval_ms(
        loaded["trace_metrics_rows"], loaded["trace_run_info"]
    )
    group_interval = _metrics_interval_ms(
        loaded["group_metrics_rows"], loaded["group_run_info"]
    )
    pace_interval = _metrics_interval_ms(
        loaded["pace_metrics_rows"], loaded["pace_run_info"]
    )
    kv_cache_size_tokens = None
    kv_values_a = log_a.get("kv_cache_size_values") or []
    kv_values_c = log_c.get("kv_cache_size_values") or []
    if kv_values_a:
        kv_cache_size_tokens = kv_values_a[0]
    elif kv_values_c:
        kv_cache_size_tokens = kv_values_c[0]
    trace_stage = _build_trace_stage(
        bundle_traces, loaded["trace_rows"], loaded["trace_row_errors"], loaded["trace_present"],
        loaded["trace_metrics_rows"], loaded["trace_metrics_errors"], loaded["trace_metrics_present"],
        trace_interval, kv_cache_size_tokens, loaded["trace_run_info"], loaded["trace_run_info_error"],
    )
    group_stage = _build_group_stage(
        bundle_groups, loaded["group_rows"], loaded["group_row_errors"], loaded["group_present"],
        loaded["group_metrics_rows"], loaded["group_metrics_errors"], loaded["group_metrics_present"],
        group_interval, kv_cache_size_tokens, loaded["group_run_info"], loaded["group_run_info_error"],
    )
    trace_by_id = {str(trace.get("run_id")): trace for trace in bundle_traces}
    trace_stage_runs = {str(run["run_id"]): run for run in trace_stage["runs"]}
    pace_ids_raw = manifest.get("real_pace_run_ids")
    pace_ids: list[str] = []
    if isinstance(pace_ids_raw, list):
        pace_ids = [item for item in pace_ids_raw if isinstance(item, str)]
    pace_stage = _build_pace_stage(
        bundle_traces, pace_ids, trace_by_id, trace_stage_runs,
        loaded["pace_rows"], loaded["pace_row_errors"], loaded["pace_present"],
        loaded["pace_metrics_rows"], loaded["pace_metrics_errors"], loaded["pace_metrics_present"],
        pace_interval, kv_cache_size_tokens, loaded["pace_run_info"], loaded["pace_run_info_error"],
    )
    replay_counts = {
        "selected_runs": manifest.get("selected_runs"),
        "swe": manifest.get("swe"),
        "science": manifest.get("science"),
        "llm_calls_expected": trace_stage["summary"].get("expected_llm_calls"),
        "trace_requests_sent": trace_stage["summary"].get("result_requests"),
        "trace_ok": trace_stage["summary"].get("status_counts", {}).get("ok"),
        "trace_skipped_context_overflow": trace_stage["summary"].get("status_counts", {}).get("skipped_context_overflow"),
        "trace_error": trace_stage["summary"].get("status_counts", {}).get("error"),
        "groups": manifest.get("groups"),
        "group_requests_expected": group_stage["summary"].get("expected_requests"),
        "group_requests_sent": group_stage["summary"].get("result_requests"),
        "real_pace_runs": manifest.get("real_pace_runs"),
        "pace_requests_expected": pace_stage["summary"].get("expected_requests"),
        "pace_requests_sent": pace_stage["summary"].get("result_requests"),
    }
    environment = _build_environment(
        preflight_summary, preflight, log_a, log_c, lock_info,
        loaded["trace_run_info"], loaded["group_run_info"], loaded["pace_run_info"],
        replay_counts,
        model_revision_override=model_revision,
        model_revision_source_override=model_revision_source,
    )
    bundle_issues = _bundle_issues(manifest, bundle_traces, bundle_groups)
    bundle_issues.extend(bundle_trace_errors)
    bundle_issues.extend(bundle_group_errors)
    if manifest_error and "complete" not in manifest:
        bundle_issues.append(manifest_error)
    limitations = _limitations(environment)
    acceptance = _build_acceptance(
        manifest, bundle_issues, preflight_summary, environment,
        trace_stage, group_stage, pace_stage, limitations,
    )
    issues: list[str] = []
    issues.extend(bundle_issues)
    for name, check in acceptance["checks"].items():
        for issue in check["issues"]:
            issues.append(f"{name}: {issue}")
    bundle_file_info = {
        name: _file_info(bundle_path / name)
        for name in ("manifest.json", "traces.jsonl", "groups.jsonl")
    }
    inputs = {
        "bundle_dir": str(bundle_path),
        "results_dir": str(results_path),
        "bundle_files": bundle_file_info,
        "result_files": loaded["files"],
        "missing_result_files": [
            name for name, info in loaded["files"].items() if not info["present"]
        ],
    }
    bundle_section = {
        "complete": manifest.get("complete"),
        "manifest": manifest,
        "traces_lines": len(bundle_traces),
        "groups_lines": len(bundle_groups),
        "parse_errors": bundle_trace_errors + bundle_group_errors,
        "selection_rules": manifest.get("selection_rules"),
        "selected_run_ids": manifest.get("selected_run_ids"),
        "selected_run_details": manifest.get("selected_run_details"),
        "skipped_runs": manifest.get("skipped_runs"),
        "real_pace_run_ids": manifest.get("real_pace_run_ids"),
        "probe": manifest.get("probe"),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "complete": acceptance["complete"],
        "acceptance": acceptance,
        "inputs": inputs,
        "bundle": bundle_section,
        "environment": environment,
        "trace_stage": trace_stage,
        "group_stage": group_stage,
        "pace_stage": pace_stage,
        "limitations": limitations,
        "issues": issues,
        "notes": {
            "ttft_method": (
                "TTFT = time from request dispatch to first SSE chunk containing non-empty choices; "
                "max_tokens=1, temperature=0; usage-only trailing chunks ignored; role-only first chunk "
                "recorded with ttft_scope=first_choice_chunk_role_only"
            ),
            "warm_definition": "cached_tokens > 0; cold/cached_zero = cached_tokens == 0",
            "kv_peak_method": (
                "max vllm:kv_cache_usage_perc (or compatible /metrics key) among successful samples "
                "whose ts_unix lies inside [min started_at_unix, max ended_at_unix] of the run/group; "
                "kv_peak_tokens_est = ratio * GPU KV cache size tokens from the startup log (estimated)"
            ),
            "selection": (
                "24 pre-registered S6 runs: 12 SWE + 12 science; 20 pass / 2 fail / 2 error; "
                "see bundle.selection_rules and bundle.skipped_runs"
            ),
        },
    }
    return report


def _md_cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\\\|").replace("\n", " ")


def _pct(value: Any) -> str:
    numeric = _num(value)
    if numeric is None:
        return "null"
    return f"{numeric * 100.0:.2f}%"


def _ms(value: Any) -> str:
    numeric = _num(value)
    if numeric is None:
        return "null"
    return f"{numeric:.2f} ms"


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    append = lines.append
    append("# S8 引擎侧回放报告")
    append("")
    append(f"- schema: {report['schema_version']}")
    append(f"- generated_at: {report['generated_at']}")
    append(f"- complete: {_md_cell(report['complete'])}")
    append(f"- failed_checks: {', '.join(report['acceptance']['failed']) or 'none'}")
    append("")
    append("## 1. 验收检查")
    append("")
    append("| check | ok | issues |")
    append("|---|---|---|")
    for name, check in report["acceptance"]["checks"].items():
        issues_text = "; ".join(check.get("issues") or [])
        append(f"| {_md_cell(name)} | {_md_cell(check.get('ok'))} | {_md_cell(issues_text or 'none')} |")
    append("")
    env = report["environment"]
    append("## 2. 环境与启动参数")
    append("")
    append("| 项 | 值 | 来源/说明 |")
    append("|---|---|---|")
    gpu = env.get("gpu", {})
    append(f"| GPU 设备 | {_md_cell(', '.join(gpu.get('devices') or []) or None)} | {_md_cell(gpu.get('source'))} |")
    append(f"| GPU 显存 | {_md_cell(gpu.get('memory_total_mib'))} MiB | nvidia-smi |")
    append(f"| 驱动 | {_md_cell(gpu.get('driver_version'))} | nvidia-smi |")
    append(f"| CUDA | {_md_cell(gpu.get('cuda_version'))} | nvidia-smi |")
    append(f"| Python | {_md_cell(env.get('python'))} | {_md_cell(env.get('python_source'))} |")
    append(f"| vLLM | {_md_cell(env.get('vllm_version'))} | {_md_cell(env.get('vllm_version_source'))} |")
    append(f"| 模型名 | {_md_cell(env.get('model_name'))} | served / preflight |")
    append(f"| 模型 revision | {_md_cell(env.get('model_revision'))} | {_md_cell(env.get('model_revision_source'))} |")
    append(f"| max_model_len | {_md_cell(env.get('max_model_len'))} | {_md_cell(env.get('max_model_len_source'))} |")
    append(f"| stage A max_num_seqs | {_md_cell(env.get('max_num_seqs_stage_a'))} | vllm_stage_a.log |")
    append(f"| stage C max_num_seqs | {_md_cell(env.get('max_num_seqs_stage_c'))} | vllm_stage_c.log |")
    append(f"| gpu_memory_utilization | {_md_cell(env.get('gpu_memory_utilization'))} | {_md_cell(env.get('gpu_memory_utilization_source'))} |")
    append(f"| gpu_memory_utilization 来源 | {_md_cell(env.get('gpu_memory_utilization_source'))} | environment.gpu_memory_utilization_source |")
    append(f"| enable_prefix_caching (A/C) | {_md_cell(env.get('enable_prefix_caching_stage_a'))} / {_md_cell(env.get('enable_prefix_caching_stage_c'))} | launch args |")
    append(f"| KV cache size tokens | {_md_cell(env.get('kv_cache_size_tokens'))} | {_md_cell(env.get('kv_cache_size_source'))} |")
    append(f"| git commit | {_md_cell(env.get('git', {}).get('commit'))} | local git rev-parse HEAD |")
    lock = env.get("requirements_lock", {})
    append(f"| requirements.lock.txt | present={_md_cell(lock.get('present'))}, packages={_md_cell(lock.get('package_count'))}, vllm={_md_cell(lock.get('vllm_version'))} | sha256={_md_cell(lock.get('sha256'))} |")
    append(f"| 环境缺失字段 | {_md_cell(', '.join(env.get('completeness', {}).get('missing') or []) or 'none')} | completeness check |")
    append("")
    append("### 启动参数原行 / 关键参数")
    append("")
    fence = chr(96) * 3
    for stage_name in ("stage_a", "stage_c"):
        log = env.get("launch_args", {}).get(stage_name, {})
        params = log.get("params", {}) if isinstance(log.get("params"), dict) else {}
        append(f"#### {stage_name}")
        append("")
        append(
            f"- max_model_len={_md_cell(params.get('max_model_len'))}, "
            f"max_num_seqs={_md_cell(params.get('max_num_seqs'))}, "
            f"gpu_memory_utilization={_md_cell(params.get('gpu_memory_utilization'))}, "
            f"enable_prefix_caching={_md_cell(params.get('enable_prefix_caching'))}"
        )
        raw_lines = log.get("launch_args_lines") or []
        if raw_lines:
            append("")
            append("启动参数原行：")
            append("")
            append(fence + "text")
            lines.extend(str(item) for item in raw_lines)
            append(fence)
        else:
            append("")
            append("启动参数原行：null（日志中未找到 args=Namespace / non-default args / vllm serve 行）")
        append("")
        warnings = log.get("warnings") or []
        if warnings:
            append(f"log warnings: {'; '.join(str(item) for item in warnings)}")
            append("")
    append("### 其他环境记录")
    append("")
    append(f"- reset_prefix_cache: {_md_cell(env.get('reset_prefix_cache'))}")
    append(f"- timings: {_md_cell(env.get('timings'))}")
    append(f"- replay_counts: {_md_cell(env.get('replay_counts'))}")
    append(f"- preflight: ok={_md_cell(env.get('preflight', {}).get('ok'))}, errors={_md_cell(env.get('preflight', {}).get('errors'))}")
    append("")
    append("## 3. 选样与覆盖")
    append("")
    manifest = report["bundle"]["manifest"]
    append(
        f"- selected_runs={_md_cell(manifest.get('selected_runs'))}, "
        f"swe={_md_cell(manifest.get('swe'))}, science={_md_cell(manifest.get('science'))}, "
        f"status_counts={_md_cell(manifest.get('status_counts'))}"
    )
    append(
        f"- llm_calls={_md_cell(manifest.get('llm_calls'))}, "
        f"groups={_md_cell(manifest.get('groups'))}, "
        f"real_pace_runs={_md_cell(manifest.get('real_pace_runs'))}"
    )
    append("")
    append("选样规则：")
    for rule in report["bundle"].get("selection_rules") or []:
        append(f"- {rule}")
    append("")
    append("未选 run：")
    append("")
    append("| run_id | category | trial | profile | eval_status | llm_calls | reason |")
    append("|---|---|---|---|---|---|---|")
    for item in report["bundle"].get("skipped_runs") or []:
        append(
            f"| {_md_cell(item.get('run_id'))} | {_md_cell(item.get('category'))} | "
            f"{_md_cell(item.get('trial'))} | {_md_cell(item.get('profile'))} | "
            f"{_md_cell(item.get('eval_status'))} | {_md_cell(item.get('llm_calls'))} | "
            f"{_md_cell(item.get('reason'))} |"
        )
    append("")
    trace = report["trace_stage"]
    trace_summary = trace["summary"]
    append("## 4. 阶段 A：24 条轨迹回放")
    append("")
    trace_counts = trace_summary.get("status_counts", {})
    append(
        f"- 期望 llm_call={_md_cell(trace_summary.get('expected_llm_calls'))}；去向 "
        f"ok={_md_cell(trace_counts.get('ok'))}, "
        f"skipped_context_overflow={_md_cell(trace_counts.get('skipped_context_overflow'))}, "
        f"error={_md_cell(trace_counts.get('error'))}, "
        f"unknown={_md_cell(trace_counts.get('unknown'))}；"
        f"accounted={_md_cell(trace_summary.get('accounted_requests'))}；"
        f"missing={_md_cell(trace_summary.get('missing_requests'))}；"
        f"extra={_md_cell(trace_summary.get('extra_requests'))}"
    )
    append(
        f"- accounting_ok={_md_cell(trace_summary.get('accounting_ok'))}；"
        f"runs={_md_cell(trace_summary.get('runs_with_results'))}/{_md_cell(trace_summary.get('runs_expected'))}；"
        f"metrics interval={_md_cell(trace.get('metrics', {}).get('interval_ms'))} ms；"
        f"采样={_md_cell(trace.get('metrics', {}).get('samples'))}"
    )
    append("")
    append("| run_id | category | eval_status | exp | sent | ok/skip/err/miss | prefix hit | warm prefix | first req TTFT | first tools TTFT | cold TTFT p50 | warm TTFT p50 | KV peak | KV tokens est |")
    append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in trace["runs"]:
        counts = run["status_counts"]
        append(
            f"| {_md_cell(run['run_id'])} | {_md_cell(run.get('category'))} | "
            f"{_md_cell(run.get('eval_status'))} | {_md_cell(run.get('expected_llm_calls'))} | "
            f"{_md_cell(run.get('result_requests'))} | "
            f"{counts.get('ok')}/{counts.get('skipped_context_overflow')}/{counts.get('error')}/{run.get('missing_requests')} | "
            f"{_pct(run.get('prefix_hit_rate'))} | {_pct(run.get('warm_prefix_hit_rate'))} | "
            f"{_ms(run.get('first_request_ttft_ms'))} | {_ms(run.get('first_tool_call_ttft_ms'))} | "
            f"{_ms(run.get('ttft_cold_p50_ms'))} | {_ms(run.get('ttft_warm_p50_ms'))} | "
            f"{_pct(run.get('kv', {}).get('kv_peak_usage_perc'))} | "
            f"{_md_cell(run.get('kv', {}).get('kv_peak_tokens_est'))} |"
        )
    append("")
    append("非 ok 请求（原始原因）：")
    append("")
    append("| run_id | seq | phase | status | error |")
    append("|---|---|---|---|---|")
    for run in trace["runs"]:
        for item in run.get("non_ok_requests") or []:
            append(
                f"| {_md_cell(run['run_id'])} | {_md_cell(item.get('seq'))} | "
                f"{_md_cell(item.get('phase'))} | {_md_cell(item.get('status'))} | "
                f"{_md_cell(item.get('error'))} |"
            )
    append("")
    append("阶段 A 每 run KV 窗口与缺失原因：")
    append("")
    for run in trace["runs"]:
        kv = run["kv"]
        append(
            f"- {run['run_id']}: ratio={_md_cell(kv.get('kv_peak_usage_perc'))}, "
            f"samples_in_window={_md_cell(kv.get('samples_in_window'))}, "
            f"window={_md_cell(kv.get('window_start_unix'))}..{_md_cell(kv.get('window_end_unix'))}, "
            f"reason={_md_cell(kv.get('kv_peak_reason'))}"
        )
    append("")
    group_stage = report["group_stage"]
    group_summary = group_stage["summary"]
    append("## 5. 阶段 B：12 组声明配置（cold + 3 warm）")
    append("")
    append(
        f"- groups={_md_cell(group_summary.get('groups_with_results'))}/"
        f"{_md_cell(group_summary.get('groups_expected'))}；"
        f"requests={_md_cell(group_summary.get('result_requests'))}/"
        f"{_md_cell(group_summary.get('expected_requests'))}；"
        f"status={_md_cell(group_summary.get('status_counts'))}；"
        f"accounting_ok={_md_cell(group_summary.get('accounting_ok'))}"
    )
    append(
        f"- cold/warm TTFT 全部有值={_md_cell(group_summary.get('all_groups_cold_warm_ttft'))}；"
        f"prefix 数据全部有值={_md_cell(group_summary.get('all_groups_prefix'))}；"
        f"warm 命中全部出现={_md_cell(group_summary.get('all_groups_warm_hit'))}"
    )
    append(
        f"- max_tokens=1 口径：TTFT 为 prefill 主导的近似；"
        f"采样间隔={_md_cell(group_stage.get('metrics', {}).get('interval_ms'))} ms"
    )
    append("")
    append("| group_id | task | profile | tools | schema_chars | schema_tokens_est | cold prompt | cold cached | cold TTFT | warm TTFT p50 | warm TTFT p95 | cold prefix | warm prefix | KV peak |")
    append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for group in group_stage["groups"]:
        append(
            f"| {_md_cell(group['group_id'])} | {_md_cell(group.get('task_id'))} | "
            f"{_md_cell(group.get('profile'))} | {_md_cell(group.get('tools_count'))} | "
            f"{_md_cell(group.get('schema_chars'))} | {_md_cell(group.get('schema_tokens_est'))} | "
            f"{_md_cell(group['cold'].get('prompt_tokens'))} | "
            f"{_md_cell(group['cold'].get('cached_tokens'))} | "
            f"{_ms(group.get('cold_ttft_ms'))} | {_ms(group.get('warm_ttft_p50_ms'))} | "
            f"{_ms(group.get('warm_ttft_p95_ms'))} | "
            f"{_pct(group.get('cold_prefix_hit_ratio'))} | "
            f"{_pct(group.get('warm_prefix_hit_rate'))} | "
            f"{_pct(group.get('kv', {}).get('kv_peak_usage_perc'))} |"
        )
    append("")
    append("同题三档声明税曲线（相对 oracle）：")
    append("")
    append("| task | profile | tools | schema_est | cold prompt | cold prompt delta | cold prompt ratio | cold TTFT | cold TTFT delta | warm TTFT p50 | warm TTFT delta |")
    append("|---|---|---|---|---|---|---|---|---|---|---|")
    for task in group_stage.get("declaration_tax") or []:
        deltas = task.get("deltas_vs_oracle", {})
        for profile in task.get("profiles") or []:
            profile_name = profile.get("profile")
            d = deltas.get(profile_name, {})
            append(
                f"| {_md_cell(task.get('task_id'))} | {_md_cell(profile_name)} | "
                f"{_md_cell(profile.get('tools_count'))} | "
                f"{_md_cell(profile.get('schema_tokens_est'))} | "
                f"{_md_cell(profile.get('cold_prompt_tokens'))} | "
                f"{_md_cell(d.get('cold_prompt_tokens', {}).get('delta_vs_oracle'))} | "
                f"{_md_cell(d.get('cold_prompt_tokens', {}).get('ratio_vs_oracle'))} | "
                f"{_ms(profile.get('cold_ttft_ms'))} | "
                f"{_md_cell(d.get('cold_ttft_ms', {}).get('delta_vs_oracle'))} | "
                f"{_ms(profile.get('warm_ttft_p50_ms'))} | "
                f"{_md_cell(d.get('warm_ttft_p50_ms', {}).get('delta_vs_oracle'))} |"
            )
    append("")
    append("阶段 B 每组 KV 窗口与缺失原因：")
    append("")
    for group in group_stage["groups"]:
        kv = group["kv"]
        append(
            f"- {group['group_id']}: ratio={_md_cell(kv.get('kv_peak_usage_perc'))}, "
            f"samples_in_window={_md_cell(kv.get('samples_in_window'))}, "
            f"reason={_md_cell(kv.get('kv_peak_reason'))}"
        )
    append("")
    pace_stage = report["pace_stage"]
    pace_summary = pace_stage["summary"]
    pace_info = pace_stage["run_info"]
    append("## 6. 阶段 C：4 条真实节奏")
    append("")
    append(
        f"- requests={_md_cell(pace_summary.get('result_requests'))}/"
        f"{_md_cell(pace_summary.get('expected_requests'))}；"
        f"status={_md_cell(pace_summary.get('status_counts'))}；"
        f"accounting_ok={_md_cell(pace_summary.get('accounting_ok'))}"
    )
    append(
        f"- streams={_md_cell(pace_info.get('streams'))}, "
        f"concurrency={_md_cell(pace_info.get('concurrency'))}, "
        f"declared_max_num_seqs={_md_cell(pace_info.get('declared_max_num_seqs'))}, "
        f"t_zero_utc={_md_cell(pace_info.get('t_zero_utc'))}"
    )
    append(f"- offset 定义：{_md_cell(pace_info.get('offset_definition'))}")
    append(
        f"- waiting 采样间隔={_md_cell(pace_stage.get('queueing', {}).get('sampling_interval_ms'))} ms；"
        f"是否观察到排队={_md_cell(pace_stage.get('queueing', {}).get('observed_queueing'))}；"
        f"结论={_md_cell(pace_stage.get('queueing', {}).get('conclusion'))}"
    )
    append(f"- waiting 统计：{_md_cell(pace_stage.get('queueing', {}).get('waiting'))}")
    append(
        f"- KV peak={_pct(pace_stage.get('metrics', {}).get('kv_peak_usage_perc'))}; "
        f"metrics samples={_md_cell(pace_stage.get('metrics', {}).get('samples'))}"
    )
    append("")
    append("| run_id | exp | sent | status | first req TTFT | all p50 | all p95 | cold p50 | warm p50 | prefix hit | warm prefix | 调度偏移范围(ms) | 实际发送偏移范围(ms) | TTFT 相对阶段A p50 delta | KV peak |")
    append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for run in pace_stage["runs"]:
        scheduled = [value for value in run.get("scheduled_offsets_ms") or [] if _is_num(value)]
        actual = [value for value in run.get("actual_send_offsets_ms") or [] if _is_num(value)]
        sched_text = f"{min(scheduled):.1f}..{max(scheduled):.1f}" if scheduled else "null"
        actual_text = f"{min(actual):.1f}..{max(actual):.1f}" if actual else "null"
        append(
            f"| {_md_cell(run['run_id'])} | {_md_cell(run.get('expected_llm_calls'))} | "
            f"{_md_cell(run.get('result_requests'))} | {_md_cell(run.get('status_counts'))} | "
            f"{_ms(run.get('first_request_ttft_ms'))} | {_ms(run.get('ttft_all_p50_ms'))} | "
            f"{_ms(run.get('ttft_all_p95_ms'))} | {_ms(run.get('ttft_cold_p50_ms'))} | "
            f"{_ms(run.get('ttft_warm_p50_ms'))} | {_pct(run.get('prefix_hit_rate'))} | "
            f"{_pct(run.get('warm_prefix_hit_rate'))} | {sched_text} | {actual_text} | "
            f"{_md_cell(run.get('stage_a_delta', {}).get('ttft_all_p50_delta_ms'))} ms | "
            f"{_pct(run.get('kv', {}).get('kv_peak_usage_perc'))} |"
        )
    append("")
    append("每条节奏轨迹的原始偏移（ms）与阶段 A 对照：")
    append("")
    for run in pace_stage["runs"]:
        append(
            f"- {run['run_id']}: scheduled_offsets_ms={_md_cell(run.get('scheduled_offsets_ms'))}"
        )
        append(
            f"- {run['run_id']}: scheduled_intervals_ms={_md_cell(run.get('scheduled_intervals_ms'))}"
        )
        append(
            f"- {run['run_id']}: stage_a_reference={_md_cell(run.get('stage_a_reference'))}"
        )
        append(
            f"- {run['run_id']}: stage_a_delta={_md_cell(run.get('stage_a_delta'))}"
        )
        append(f"- {run['run_id']}: kv={_md_cell(run.get('kv'))}")
    append("")
    append("## 7. 口径、缺失与输入文件")
    append("")
    for key, value in report.get("notes", {}).items():
        append(f"- {key}: {value}")
    append("")
    append("缺失文件/解析错误/失败检查：")
    append("")
    if not report.get("issues"):
        append("- none")
    for issue in report.get("issues") or []:
        append(f"- {issue}")
    append("")
    append("输入文件：")
    append("")
    append("| file | present | bytes |")
    append("|---|---|---|")
    for name, info in report["inputs"].get("bundle_files", {}).items():
        append(f"| bundle/{name} | {_md_cell(info.get('present'))} | {_md_cell(info.get('bytes'))} |")
    for name, info in report["inputs"].get("result_files", {}).items():
        append(f"| results/{name} | {_md_cell(info.get('present'))} | {_md_cell(info.get('bytes'))} |")
    append("")
    append("## 8. 局限")
    append("")
    for item in report.get("limitations") or []:
        append(f"- {item}")
    append("")
    return "\n".join(lines)


def write_report(report: dict[str, Any], report_path: str | Path, markdown_path: str | Path) -> None:
    report_file = Path(report_path)
    markdown_file = Path(markdown_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown_file.write_text(render_markdown(report), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, help="replay_bundle directory")
    parser.add_argument("--results", required=True, help="directory with remote S8 results/logs")
    parser.add_argument("--report", required=True, help="output JSON report path")
    parser.add_argument("--markdown", required=True, help="output Markdown report path")
    parser.add_argument(
        "--model-revision",
        default=None,
        help="model revision to record when preflight.environment.model_revision is missing",
    )
    parser.add_argument(
        "--model-revision-source",
        default=None,
        help="provenance text for --model-revision (recorded in environment.model_revision_source)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.model_revision_source and not args.model_revision:
        parser.error("--model-revision-source requires --model-revision")
    try:
        report = collect_report(
            args.bundle,
            args.results,
            model_revision=args.model_revision,
            model_revision_source=args.model_revision_source,
        )
        write_report(report, args.report, args.markdown)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    failed = report["acceptance"]["failed"]
    print(
        f"wrote {args.report} and {args.markdown}; complete={report['complete']} "
        f"failed_checks={len(failed)} ({', '.join(failed) or 'none'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
