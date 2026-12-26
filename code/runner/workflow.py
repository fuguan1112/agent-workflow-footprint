"""Derive workflow.json, load.csv and split JSON load files from a completed run directory.

The workflow is the primary dataset object; load is measured on its nodes.
trace.jsonl is the evidence source. plan.json, eval.json and run_meta.json
are optional enrichments so the exporter can also rebuild older runs.

Besides the compatibility wide table load.csv, write_workflow writes three
focused JSON files next to trace.jsonl: requests.json (one record per
llm_call, without the messages payload), tools.json (one record per tool_call)
and stages.json (one record per stage span).  Each JSON file is a wrapper
object with schema_version/episode_id/source/count plus its records array;
numbers, booleans and null stay native JSON values and the format is
pretty-printed for humans and directly parseable by scripts.

Usage:
    python -m runner.workflow <run_dir>
    python scripts/export_workflow.py <run_dir> [...]
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .vllm_metrics import align_request_engine_metrics, read_engine_metrics

WORKFLOW_SCHEMA_VERSION = "workflow.v1"

LOAD_COLUMNS = [
    "seq", "node_id", "kind", "step_id", "parent_id", "stage", "tool",
    "model", "phase", "status", "start_ts", "duration_ms", "active_ms",
    "wait_ms", "latency_ms", "ttft_ms", "prompt_tokens",
    "completion_tokens", "cached_tokens", "total_tokens", "schema_chars",
    "tools_count", "bytes_in", "bytes_out", "content_len", "cpu_pct",
    "rss_mb", "gpu_mem_mb", "client_cpu_ms", "client_rss_peak_mb",
    "system_mem_used_mb", "network_rtt_ms", "remote_tool", "exec_mode",
    "retry_count", "gate_id", "gate_decision", "gate_simulated",
    "gate_reject_reason",
]

REQUEST_FIELDS = [
    "request_index", "seq", "node_id", "step_id", "parent_id",
    "stage", "phase", "model", "status", "finish_reason", "truncated",
    "max_tokens", "temperature", "prompt_tokens", "completion_tokens",
    "total_tokens", "cached_tokens", "cache_miss_tokens", "cache_hit_ratio",
    "context_delta_tokens", "ttft_ms", "latency_ms", "tools_count",
    "schema_chars", "schema_tokens_est",
    "decode_ms", "tpot_ms", "engine_samples",
    "engine_kv_peak_perc", "engine_waiting_max", "engine_running_max",
]

TOOL_FIELDS = [
    "seq", "node_id", "step_id", "parent_id", "stage", "tool",
    "tool_role", "mock", "status", "latency_ms", "active_ms", "wait_ms",
    "bytes_in", "bytes_out", "content_len", "exec_mode", "network_path",
    "remote_tool", "authoritative", "network_rtt_ms", "server_processing_ms",
    "http_status", "retry_count", "attempt", "retryable", "failure_origin",
    "error", "cpu_pct", "rss_mb", "gpu_mem_mb", "client_cpu_ms",
    "client_rss_peak_mb", "system_mem_used_mb",
]

STAGE_FIELDS = [
    "stage", "status", "start_seq", "end_seq",
    "start_step_id", "end_step_id", "start_ts", "end_ts", "duration_ms",
    "note",
]

LOAD_RECORD_FILES = ("requests.json", "tools.json", "stages.json")

EXECUTION_REWORK_REASONS = (
    "tool_error",
    "repeated_validation",
    "repeated_execution",
    "repeated_read",
    "repeated_tool_call",
    "stage_reopen",
    "plan_parse_retry",
)
INTERACTION_REWORK_REASONS = ("gate_rejection", "gate_edit")
REWORK_LAYER = {
    **{reason: "execution" for reason in EXECUTION_REWORK_REASONS},
    **{reason: "interaction" for reason in INTERACTION_REWORK_REASONS},
}
REWORK_LAYERS = ("execution", "interaction")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _read_events(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    warnings: list[str] = []
    if not path.exists():
        warnings.append("trace.jsonl missing")
        return events, warnings
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            warnings.append(f"trace.jsonl line {lineno} is not valid JSON")
            continue
        if isinstance(event, dict):
            events.append(event)
    return events, warnings


def _float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def classify_rework(
    events: list[dict[str, Any]],
    run_meta: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify trace-based rework evidence into execution/interaction layers.

    Execution layer (task-internal trial and error): the model or program
    recovers from tool errors, repeated validation/execution/read/tool calls,
    stage reopen or plan-parse retries while solving the task.
    Interaction layer (external approval bounce): a gate decision is reject.
    The classifier is heuristic and uses only recorded trace evidence.
    """
    reasons: Counter[str] = Counter()
    details: list[dict[str, Any]] = []
    seen_calls: dict[tuple[str, str], int | None] = {}
    for event in events:
        if event.get("type") != "tool_call":
            continue
        tool = str(event.get("tool") or "")
        seq = _int(event.get("seq"))
        if event.get("error"):
            reasons["tool_error"] += 1
            details.append({
                "reason": "tool_error", "layer": "execution", "seq": seq,
                "tool": tool, "detail": str(event.get("error"))[:160],
            })
        args = json.dumps(event.get("args"), sort_keys=True, ensure_ascii=False)
        key = (tool, args)
        if key in seen_calls:
            if tool in {"git.local", "pytest.local", "sim.eval"}:
                reason = "repeated_validation"
            elif tool in {"python.local", "ml.train"}:
                reason = "repeated_execution"
            elif tool == "filesystem.mcp":
                reason = "repeated_read"
            else:
                reason = "repeated_tool_call"
            reasons[reason] += 1
            details.append({
                "reason": reason, "layer": "execution", "seq": seq,
                "tool": tool, "previous_seq": seen_calls[key],
            })
        else:
            seen_calls[key] = seq
    stage_starts = Counter(e.get("stage") for e in events if e.get("type") == "stage_start")
    for stage, count in sorted(stage_starts.items(), key=lambda item: str(item[0])):
        if count > 1:
            reasons["stage_reopen"] += count - 1
            details.append({
                "reason": "stage_reopen", "layer": "execution",
                "stage": stage, "count": count,
            })
    for event in events:
        if event.get("type") == "human_gate_decision":
            decision = event.get("decision")
            if decision == "reject":
                reasons["gate_rejection"] += 1
                details.append({
                    "reason": "gate_rejection", "layer": "interaction",
                    "gate_id": event.get("gate_id"),
                    "detail": event.get("gate_reject_reason"),
                })
            elif decision == "edit":
                reasons["gate_edit"] += 1
                details.append({
                    "reason": "gate_edit", "layer": "interaction",
                    "gate_id": event.get("gate_id"),
                    "detail": event.get("note") or event.get("gate_note") or event.get("gate_reject_reason"),
                })
        if event.get("type") == "plan" and (_int(event.get("parse_retries")) or 0) > 0:
            retries = _int(event.get("parse_retries")) or 0
            reasons["plan_parse_retry"] += retries
            details.append({
                "reason": "plan_parse_retry", "layer": "execution",
                "count": retries,
            })
    by_layer: dict[str, dict[str, Any]] = {}
    for layer in REWORK_LAYERS:
        layer_reasons = {
            reason: count for reason, count in reasons.items()
            if REWORK_LAYER.get(reason) == layer
        }
        by_layer[layer] = {
            "count": sum(layer_reasons.values()),
            "classes": len(layer_reasons),
            "reasons": layer_reasons,
        }
    return {
        "reasons": dict(reasons),
        "count": sum(reasons.values()),
        "by_layer": by_layer,
        "events": details,
    }


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _ts_diff_ms(start: Any, end: Any) -> float | None:
    a = _parse_ts(start)
    b = _parse_ts(end)
    if a is None or b is None:
        return None
    try:
        return round((b - a).total_seconds() * 1000.0, 3)
    except TypeError:
        return None


def _tokens_from_event(event: dict[str, Any] | None) -> dict[str, int | None]:
    result: dict[str, int | None] = {
        "prompt_tokens": None, "completion_tokens": None,
        "cached_tokens": None, "total_tokens": None,
    }
    if not isinstance(event, dict):
        return result
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "total_tokens"):
        result[key] = _int(event.get(key))
    usage = event.get("usage_raw")
    if not isinstance(usage, dict):
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else None
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if result[key] is None:
                result[key] = _int(usage.get(key))
        if result["cached_tokens"] is None:
            result["cached_tokens"] = _int(usage.get("prompt_cache_hit_tokens"))
        if result["cached_tokens"] is None:
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict):
                result["cached_tokens"] = _int(details.get("cached_tokens"))
    if result["total_tokens"] is None and (
        result["prompt_tokens"] is not None or result["completion_tokens"] is not None
    ):
        result["total_tokens"] = (
            (result["prompt_tokens"] or 0) + (result["completion_tokens"] or 0)
        )
    return result


def _stage_spans(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    open_by_stage: dict[str, dict[str, Any]] = {}
    spans: list[dict[str, Any]] = []
    for event in events:
        kind = event.get("type")
        stage = str(event.get("stage") or "")
        if kind == "stage_start" and stage:
            open_by_stage[stage] = {
                "stage": stage,
                "start_seq": _int(event.get("seq")),
                "end_seq": None,
                "start_step_id": _int(event.get("step_id")),
                "end_step_id": None,
                "start_ts": event.get("ts"),
                "end_ts": None,
                "duration_ms": None,
                "note": event.get("note"),
                "status": "open",
            }
        elif kind == "stage_end" and stage:
            start = open_by_stage.pop(stage, None)
            duration = _float(event.get("stage_duration_ms"))
            if duration is None and start is not None:
                duration = _ts_diff_ms(start.get("start_ts"), event.get("ts"))
            spans.append({
                "stage": stage,
                "start_seq": start.get("start_seq") if start else None,
                "end_seq": _int(event.get("seq")),
                "start_step_id": start.get("start_step_id") if start else None,
                "end_step_id": _int(event.get("step_id")),
                "start_ts": start.get("start_ts") if start else None,
                "end_ts": event.get("ts"),
                "duration_ms": duration,
                "note": event.get("note"),
                "status": "closed" if start else "unmatched_end",
            })
    for start in open_by_stage.values():
        start["status"] = "open"
        spans.append(start)
    spans.sort(key=lambda span: (
        span.get("start_seq") if span.get("start_seq") is not None else 10**9,
        span.get("end_seq") if span.get("end_seq") is not None else 10**9,
    ))
    return spans


def _active_stage(seq: int | None, spans: list[dict[str, Any]]) -> str | None:
    if seq is None:
        return None
    fallback: str | None = None
    for span in spans:
        start = span.get("start_seq")
        end = span.get("end_seq")
        if start is not None and seq >= start:
            if end is None:
                fallback = span.get("stage")
            elif seq <= end:
                return span.get("stage")
    return fallback


def _base_node(
    node_id: str, kind: str, event: dict[str, Any], seq: int | None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "id": node_id,
        "kind": kind,
        "seq": seq,
        "step_id": _int(event.get("step_id")),
        "parent_id": event.get("parent_id"),
        "stage": None,
        "tool": event.get("tool"),
        "model": event.get("model"),
        "phase": event.get("phase"),
        "status": event.get("status"),
        "start_ts": event.get("ts"),
        "duration_ms": None,
        "active_ms": None,
        "wait_ms": None,
        "latency_ms": None,
        "ttft_ms": _float(event.get("ttft_ms")),
        "prompt_tokens": None,
        "completion_tokens": None,
        "cached_tokens": None,
        "total_tokens": None,
        "schema_chars": _int(event.get("schema_chars")),
        "tools_count": _int(event.get("tools_count")),
        "bytes_in": _int(event.get("bytes_in")),
        "bytes_out": _int(event.get("bytes_out")),
        "content_len": _int(event.get("content_len")),
        "cpu_pct": _float(event.get("cpu_pct")),
        "rss_mb": _float(event.get("rss_mb")),
        "gpu_mem_mb": _float(event.get("gpu_mem_mb")),
        "client_cpu_ms": None,
        "client_rss_peak_mb": None,
        "system_mem_used_mb": None,
        "network_rtt_ms": _float(event.get("network_rtt_ms")),
        "remote_tool": bool(event.get("remote_tool", False)),
        "exec_mode": event.get("exec_mode"),
        "retry_count": _int(event.get("retry_count")),
        "gate_id": event.get("gate_id"),
        "gate_decision": event.get("gate_decision") or event.get("decision"),
        "gate_simulated": event.get("gate_simulated"),
        "gate_reject_reason": event.get("gate_reject_reason"),
    }
    return node


def _apply_tokens(node: dict[str, Any], event: dict[str, Any] | None) -> None:
    tokens = _tokens_from_event(event)
    for key, value in tokens.items():
        if value is not None:
            node[key] = value


def _preview(value: Any, limit: int = 200) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    text = " ".join(text.split())
    return text[:limit]


def _build_nodes(
    events: list[dict[str, Any]], plan_json: dict[str, Any] | None,
    spans: list[dict[str, Any]], warnings: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[list[Any]]]:
    nodes: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    plan_event: dict[str, Any] | None = None
    plan_llm: dict[str, Any] | None = None
    gate_opens: dict[str, dict[str, Any]] = {}
    gate_decisions: dict[str, dict[str, Any]] = {}
    gate_tool_ids: dict[str, str] = {}
    http_attempts: dict[str, list[dict[str, Any]]] = {}
    plan_edges: list[list[Any]] = []

    for event in events:
        kind = event.get("type")
        seq = _int(event.get("seq"))
        if kind == "plan" and plan_event is None:
            plan_event = event
            node = _base_node("plan-1", "plan", event, seq)
            node["parent_id"] = None
            node["phase"] = "plan"
            node["model"] = event.get("planner_model") or event.get("model")
            node["duration_ms"] = _float(event.get("latency_ms"))
            node["latency_ms"] = node["duration_ms"]
            node["active_ms"] = node["duration_ms"]
            _apply_tokens(node, event)
            node["plan_actions"] = event.get("payload") if isinstance(event.get("payload"), list) else []
            node["plan_source"] = event.get("source")
            node["plan_step_count"] = None
            node["parse_retries"] = _int(event.get("parse_retries"))
            nodes.append(node)
            by_id["plan-1"] = node
            continue
        if kind == "llm_call" and event.get("phase") == "plan":
            if plan_llm is None:
                plan_llm = event
            continue
        if kind == "llm_call":
            node_id = str(event.get("node_id") or f"l{event.get('step_id')}")
            if node_id in by_id:
                node_id = f"{node_id}-{seq}"
            node = _base_node(node_id, "llm_call", event, seq)
            tokens = _tokens_from_event(event)
            node.update(tokens)
            latency = _float(event.get("latency_ms"))
            node["latency_ms"] = latency
            node["duration_ms"] = latency
            node["active_ms"] = latency
            node["request_id"] = event.get("request_id")
            node["response_model"] = event.get("response_model")
            node["finish_reason"] = event.get("finish_reason")
            node["max_tokens"] = _int(event.get("max_tokens"))
            node["temperature"] = _float(event.get("temperature"))
            node["messages_sha256"] = event.get("messages_sha256")
            node["request_body_sha256"] = event.get("request_body_sha256")
            nodes.append(node)
            by_id[node_id] = node
            continue
        if kind == "tool_call":
            node_id = str(event.get("node_id") or f"n{event.get('step_id')}")
            if node_id in by_id:
                node_id = f"{node_id}-{seq}"
            node = _base_node(node_id, "tool_call", event, seq)
            latency = _float(event.get("latency_ms"))
            node["latency_ms"] = latency
            node["duration_ms"] = latency
            node["active_ms"] = latency
            node["retryable"] = event.get("retryable")
            node["attempt"] = _int(event.get("attempt"))
            node["failure_origin"] = event.get("failure_origin")
            node["content_preview"] = _preview(event.get("content_preview"), 200)
            node["args_preview"] = _preview(event.get("args"), 200)
            node["error"] = _preview(event.get("error"), 300)
            client = event.get("client_footprint")
            if isinstance(client, dict):
                node["client_cpu_ms"] = _float(client.get("cpu_ms"))
                node["client_rss_peak_mb"] = _float(client.get("rss_peak_mb"))
                node["system_mem_used_mb"] = _float(client.get("system_mem_used_mb"))
            if event.get("tool") == "gate.request":
                gate_wait = _float(event.get("gate_wait_ms"))
                node["wait_ms"] = gate_wait
                if gate_wait is not None and latency is not None:
                    node["active_ms"] = round(max(0.0, latency - gate_wait), 3)
                gate_tool_ids[str(event.get("step_id"))] = node_id
            nodes.append(node)
            by_id[node_id] = node
            continue
        if kind == "submit":
            node_id = str(event.get("node_id") or f"n{event.get('step_id')}")
            if node_id in by_id:
                node_id = f"{node_id}-{seq}"
            node = _base_node(node_id, "submit", event, seq)
            latency = _float(event.get("latency_ms"))
            node["latency_ms"] = latency
            node["duration_ms"] = latency
            node["active_ms"] = latency
            node["payload_preview"] = _preview(event.get("payload"), 300)
            node["payload_chars"] = len(str(event.get("payload") or ""))
            nodes.append(node)
            by_id[node_id] = node
            continue
        if kind == "human_gate_open":
            gate_id = str(event.get("gate_id") or event.get("node_id") or "")
            key = str(event.get("step_id"))
            gate_opens[key] = event
            node = _base_node(
                str(event.get("node_id") or f"g{event.get('step_id')}"),
                "gate_wait", event, seq,
            )
            node["gate_id"] = gate_id
            node["gate_decision"] = None
            node["status"] = "pending"
            node["reason"] = _preview(event.get("reason"), 200)
            node["gate_mode"] = event.get("gate_mode")
            node["gate_actor"] = event.get("gate_actor")
            node["gate_policy_id"] = event.get("gate_policy_id")
            node["gate_simulated"] = event.get("gate_simulated")
            node["timeout_s"] = _float(event.get("timeout_s"))
            nodes.append(node)
            by_id[node["id"]] = node
            continue
        if kind == "human_gate_decision":
            key = str(event.get("step_id"))
            gate_decisions[key] = event
            node_id = str(event.get("node_id") or f"g{event.get('step_id')}")
            node = by_id.get(node_id)
            if node is None:
                node = _base_node(node_id, "gate_wait", event, seq)
                node["gate_id"] = str(event.get("gate_id") or "")
                node["reason"] = None
                node["timeout_s"] = None
                nodes.append(node)
                by_id[node_id] = node
            wait = _float(event.get("wait_ms"))
            if wait is None:
                wait = _float(event.get("gate_wait_ms"))
            node["wait_ms"] = wait
            node["duration_ms"] = wait
            node["latency_ms"] = None
            node["active_ms"] = None
            decision = event.get("decision")
            node["gate_decision"] = decision
            node["gate_simulated"] = event.get("gate_simulated")
            node["gate_reject_reason"] = event.get("gate_reject_reason")
            node["gate_mode"] = event.get("gate_mode")
            node["gate_actor"] = event.get("gate_actor")
            node["gate_policy_id"] = event.get("gate_policy_id")
            node["status"] = "timeout" if event.get("timed_out") else (decision or "decided")
            node["timed_out"] = bool(event.get("timed_out", False))
            node["by"] = event.get("by")
            node["note"] = event.get("note")
            node["decided_at"] = event.get("decided_at")
            node["approve_if_ok"] = event.get("approve_if_ok")
            node["revision_count_after_reject"] = _int(event.get("revision_count_after_reject"))
            node["request_index"] = _int(event.get("request_index"))
            node["prompt_sha256"] = event.get("prompt_sha256")
            node["llm_model"] = event.get("llm_model")
            node["llm_temperature"] = _float(event.get("llm_temperature"))
            node["gate_decision_file"] = event.get("gate_decision_file")
            node["gate_source"] = event.get("gate_source")
            node["error"] = _preview(event.get("error"), 300)
            # Decision timestamp is the end of the wait; keep start_ts from open.
            node["end_ts"] = event.get("ts")
            continue
        if kind in {"error", "budget_exhausted"}:
            node_id = str(event.get("node_id") or f"b{event.get('step_id')}")
            if node_id in by_id:
                node_id = f"{node_id}-{seq}"
            node = _base_node(node_id, "error", event, seq)
            node["status"] = event.get("status") or "error"
            node["error_class"] = event.get("error_class") or (
                (event.get("payload") or {}).get("reason")
                if isinstance(event.get("payload"), dict) else None
            )
            node["error"] = _preview(
                event.get("message") or event.get("error_message") or event.get("payload"),
                300,
            )
            node["duration_ms"] = 0.0
            node["active_ms"] = 0.0
            nodes.append(node)
            by_id[node_id] = node
            continue
        if kind == "http_attempt":
            parent = event.get("parent_id")
            if isinstance(parent, str):
                http_attempts.setdefault(parent, []).append({
                    "node_id": event.get("node_id"),
                    "attempt": event.get("attempt"),
                    "http_status": event.get("http_status"),
                    "network_rtt_ms": event.get("network_rtt_ms"),
                    "failure_origin": event.get("failure_origin"),
                    "retry_count": event.get("retry_count"),
                    "status": event.get("status"),
                })
            continue

    if plan_event is None and plan_llm is not None:
        node = _base_node("plan-1", "plan", plan_llm, _int(plan_llm.get("seq")))
        node["parent_id"] = None
        node["phase"] = "plan"
        node["duration_ms"] = _float(plan_llm.get("latency_ms"))
        node["latency_ms"] = node["duration_ms"]
        node["active_ms"] = node["duration_ms"]
        node["plan_actions"] = []
        node["plan_source"] = None
        node["plan_step_count"] = None
        nodes.insert(0, node)
        by_id["plan-1"] = node
    if plan_llm is not None and "plan-1" in by_id:
        node = by_id["plan-1"]
        node["model"] = plan_llm.get("model") or node.get("model")
        latency = _float(plan_llm.get("latency_ms"))
        if latency is not None:
            node["duration_ms"] = latency
            node["latency_ms"] = latency
            node["active_ms"] = latency
        node["ttft_ms"] = _float(plan_llm.get("ttft_ms"))
        node["request_id"] = plan_llm.get("request_id")
        node["response_model"] = plan_llm.get("response_model")
        node["finish_reason"] = plan_llm.get("finish_reason")
        node["max_tokens"] = _int(plan_llm.get("max_tokens"))
        node["temperature"] = _float(plan_llm.get("temperature"))
        node["messages_sha256"] = plan_llm.get("messages_sha256")
        node["request_body_sha256"] = plan_llm.get("request_body_sha256")
        _apply_tokens(node, plan_llm)

    for node in nodes:
        node["stage"] = _active_stage(node.get("seq"), spans)
        parent = node.get("parent_id")
        if node["id"] in http_attempts:
            node["http_attempts"] = http_attempts[node["id"]]
        if node.get("kind") == "gate_wait":
            step_key = str(node.get("step_id"))
            tool_id = gate_tool_ids.get(step_key)
            if tool_id and tool_id in by_id:
                node["parent_id"] = tool_id
                node["gate_request_node"] = tool_id

    if plan_json is not None:
        raw_steps = plan_json.get("steps")
        steps: list[Any] = raw_steps if isinstance(raw_steps, list) else []
        if "plan-1" in by_id:
            by_id["plan-1"]["plan_step_count"] = len(steps)
        raw_edges = plan_json.get("edges")
        if isinstance(raw_edges, list):
            plan_edges = [edge for edge in raw_edges if isinstance(edge, list) and len(edge) == 2]
        elif steps and all(isinstance(step, dict) for step in steps):
            for step in steps:
                for dep in step.get("depends_on") or []:
                    plan_edges.append([dep, step.get("id")])
    elif "plan-1" in by_id:
        actions = by_id["plan-1"].get("plan_actions") or []
        by_id["plan-1"]["plan_step_count"] = len(actions)

    # Downstream work that traced its parent to the gate.request tool actually
    # waits for the gate decision. Rewire those parents through the gate node so
    # the DAG and critical path include the wait exactly once.
    gate_nodes: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if node.get("kind") == "gate_wait":
            tool_id = node.get("gate_request_node")
            if tool_id:
                gate_nodes[tool_id] = node
    for node in nodes:
        if node.get("kind") == "gate_wait":
            continue
        parent = node.get("parent_id")
        if parent in gate_nodes and node.get("seq") is not None:
            gate_node = gate_nodes[parent]
            if gate_node.get("seq") is not None and node["seq"] > gate_node["seq"]:
                node["parent_id"] = gate_node["id"]

    gate_tool_by_step = {
        str(node.get("step_id")): node.get("id")
        for node in nodes if node.get("kind") == "tool_call" and node.get("tool") == "gate.request"
    }
    # Fill gate fields from the gate.request tool when the decision event lacked them.
    for key, event in gate_opens.items():
        tool_id = gate_tool_by_step.get(key)
        if not tool_id:
            continue
        tool_node = by_id.get(tool_id)
        gate_node = gate_nodes.get(tool_id)
        if tool_node is None or gate_node is None:
            continue
        if gate_node.get("gate_wait_ms") is None:
            gate_node["gate_wait_ms"] = tool_node.get("wait_ms")
        if gate_node.get("gate_decision") is None:
            gate_node["gate_decision"] = tool_node.get("gate_decision")
            gate_node["status"] = gate_node["gate_decision"] or gate_node.get("status")
        if gate_node.get("gate_simulated") is None:
            gate_node["gate_simulated"] = tool_node.get("gate_simulated")
        if gate_node.get("gate_reject_reason") is None:
            gate_node["gate_reject_reason"] = tool_node.get("gate_reject_reason")
        if gate_node.get("wait_ms") is None:
            gate_node["wait_ms"] = tool_node.get("wait_ms")
            gate_node["duration_ms"] = gate_node["wait_ms"]

    # Nodes with no trace events still produce a deterministic workflow.
    if not nodes:
        warnings.append("no workflow nodes derived from trace.jsonl")
    return nodes, by_id, plan_edges


def _topo_and_derived(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
    spans: list[dict[str, Any]],
    events: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    node_ids = [str(node["id"]) for node in nodes]
    known = set(node_ids)
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    for edge in edges:
        src, dst = edge["from"], edge["to"]
        if src in known and dst in known and src != dst:
            adjacency[src].append(dst)
            indegree[dst] += 1
    queue = [node_id for node_id in node_ids if indegree[node_id] == 0]
    order: list[str] = []
    while queue:
        current = queue.pop(0)
        order.append(current)
        for nxt in adjacency[current]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    has_cycle = len(order) != len(node_ids)
    cycle_nodes = [node_id for node_id in node_ids if node_id not in set(order)]
    if has_cycle:
        warnings.append("workflow graph contains a cycle; longest path metrics omitted")
    by_id = {str(node["id"]): node for node in nodes}

    def weight(node: dict[str, Any]) -> float:
        if node.get("kind") == "gate_wait":
            value = node.get("wait_ms")
            if value is None:
                value = node.get("duration_ms")
        elif node.get("kind") == "tool_call":
            value = node.get("active_ms")
            if value is None:
                value = node.get("latency_ms")
        else:
            value = node.get("duration_ms")
        return max(0.0, float(value or 0.0))

    depth: dict[str, int] = {node_id: 0 for node_id in node_ids}
    width_by_depth: dict[int, int] = {}
    if not has_cycle:
        for current in order:
            for nxt in adjacency[current]:
                depth[nxt] = max(depth[nxt], depth[current] + 1)
        for value in depth.values():
            width_by_depth[value] = width_by_depth.get(value, 0) + 1
    max_fanout = max((len(adjacency[node_id]) for node_id in node_ids), default=0)

    critical_ids: list[str] = []
    critical_ms = 0.0
    critical_active_ms = 0.0
    critical_wait_ms = 0.0
    if not has_cycle and order:
        best: dict[str, float] = {}
        prev: dict[str, str | None] = {}
        for current in order:
            own = weight(by_id[current])
            best[current] = own
            prev[current] = None
            for pred in [e["from"] for e in edges if e["to"] == current]:
                if pred in best and best[pred] + own > best[current]:
                    best[current] = best[pred] + own
                    prev[current] = pred
        end = max(order, key=lambda node_id: best.get(node_id, 0.0))
        while end is not None:
            critical_ids.append(end)
            end = prev.get(end)
        critical_ids.reverse()
        for node_id in critical_ids:
            node = by_id[node_id]
            if node.get("kind") == "gate_wait":
                critical_wait_ms += weight(node)
            elif node.get("kind") == "tool_call":
                critical_active_ms += weight(node)
            else:
                critical_active_ms += weight(node)
        critical_ms = sum(weight(by_id[node_id]) for node_id in critical_ids)

    gate_wait_total = sum(
        float(node.get("wait_ms") or 0.0)
        for node in nodes if node.get("kind") == "gate_wait"
    )
    retry_nodes = [
        str(node["id"]) for node in nodes
        if (node.get("retry_count") or 0) > 0 or (node.get("attempt") or 1) > 1
    ]
    retry_total = sum(max(0, int(node.get("retry_count") or 0)) for node in nodes)
    wall_time_ms = None
    if events:
        first_ts = events[0].get("ts")
        last_ts = events[-1].get("ts")
        wall_time_ms = _ts_diff_ms(first_ts, last_ts)
    stage_total = sum(float(span.get("duration_ms") or 0.0) for span in spans)
    return {
        "depth": max(depth.values(), default=0) if not has_cycle else None,
        "depth_nodes": (max(depth.values(), default=0) + 1) if nodes and not has_cycle else 0,
        "max_width": max(width_by_depth.values(), default=0) if not has_cycle else None,
        "width_by_depth": (
            {str(key): value for key, value in sorted(width_by_depth.items())}
            if not has_cycle else {}
        ),
        "max_fanout": max_fanout,
        "has_cycle": has_cycle,
        "cycle_count": 1 if has_cycle else 0,
        "cycle_nodes": cycle_nodes,
        "critical_path": {
            "node_ids": critical_ids,
            "duration_ms": round(critical_ms, 3),
            "active_ms": round(critical_active_ms, 3),
            "wait_ms": round(critical_wait_ms, 3),
        },
        "gate_wait_ms_total": round(gate_wait_total, 3),
        "gate_wait_ratio": (
            round(gate_wait_total / critical_ms, 4) if critical_ms > 0 else 0.0
        ),
        "retry_count": retry_total,
        "retry_node_ids": retry_nodes,
        "stage_spans": spans,
        "stage_count": len(spans),
        "stage_duration_ms_total": round(stage_total, 3),
        "wall_time_ms": wall_time_ms,
    }


def build_workflow(run_dir: str | Path) -> dict[str, Any]:
    """Build the workflow.json dictionary for one run directory."""
    run_path = Path(run_dir)
    events, warnings = _read_events(run_path / "trace.jsonl")
    plan_json = _read_json(run_path / "plan.json")
    eval_data = _read_json(run_path / "eval.json") or {}
    run_meta = _read_json(run_path / "run_meta.json") or {}
    episode_start = next(
        (event for event in events if event.get("type") == "episode_start"), {}
    )
    spans = _stage_spans(events)
    nodes, by_id, plan_edges = _build_nodes(events, plan_json, spans, warnings)
    known = {str(node["id"]) for node in nodes}
    edge_keys: set[tuple[str, str, str]] = set()
    edges: list[dict[str, str]] = []

    def add_edge(src: Any, dst: Any, edge_type: str) -> None:
        if not isinstance(src, str) or not isinstance(dst, str):
            return
        if src not in known or dst not in known or src == dst:
            return
        key = (src, dst, edge_type)
        if key in edge_keys:
            return
        edge_keys.add(key)
        edges.append({"from": src, "to": dst, "type": edge_type})

    for node in nodes:
        parent = node.get("parent_id")
        if isinstance(parent, str) and parent in known:
            edge_type = "parent"
            if node.get("kind") == "gate_wait" and parent == node.get("gate_request_node"):
                edge_type = "gate_wait"
            add_edge(parent, node["id"], edge_type)
    # A model call and the tool/submit it requested share a step; link them so
    # the request latency is part of the same path as its action.
    llm_by_step: dict[int, list[str]] = {}
    for node in nodes:
        if node.get("kind") == "llm_call" and node.get("step_id") is not None:
            llm_by_step.setdefault(int(node["step_id"]), []).append(str(node["id"]))
    for node in nodes:
        if node.get("kind") not in {"tool_call", "submit"} or node.get("step_id") is None:
            continue
        for llm_id in llm_by_step.get(int(node["step_id"]), []):
            if llm_id != node["id"]:
                add_edge(llm_id, node["id"], "step")
    for node in nodes:
        if node.get("kind") == "gate_wait":
            gate_id = node.get("id")
            for other in nodes:
                if other.get("parent_id") == gate_id:
                    add_edge(gate_id, other["id"], "parent")
    if plan_json is not None and isinstance(plan_json.get("steps"), list):
        steps = plan_json["steps"]
    else:
        steps = []
    plan_section = {
        "present": plan_json is not None,
        "source": (plan_json or {}).get("source") or (
            by_id.get("plan-1", {}).get("plan_source") if "plan-1" in by_id else None
        ),
        "step_count": len(steps) if steps else by_id.get("plan-1", {}).get("plan_step_count"),
        "steps": [],
        "edges": plan_edges,
    }
    for index, step in enumerate(steps):
        if isinstance(step, dict):
            plan_section["steps"].append({
                "id": str(step.get("id") or f"s{index + 1}"),
                "action": step.get("action"),
                "tool": step.get("tool"),
                "depends_on": step.get("depends_on") or [],
            })
        else:
            plan_section["steps"].append({"id": f"s{index + 1}", "action": str(step), "tool": None, "depends_on": []})
    derived = _topo_and_derived(nodes, edges, spans, events, warnings)
    rework = classify_rework(events, run_meta, eval_data)
    derived["rework"] = rework
    kind_counts: dict[str, int] = {}
    for node in nodes:
        kind = str(node.get("kind"))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    node_tokens = sum(int(node.get("total_tokens") or 0) for node in nodes)
    plan_node = by_id.get("plan-1") if "plan-1" in by_id else None
    computed_plan_tokens = int(plan_node.get("total_tokens") or 0) if plan_node else 0
    computed_exec_tokens = sum(
        int(node.get("total_tokens") or 0) for node in nodes
        if node.get("kind") == "llm_call"
    )
    plan_tokens = run_meta.get("plan_tokens")
    exec_tokens = run_meta.get("exec_tokens")
    if plan_tokens is None or exec_tokens is None:
        # Older runs did not record plan/exec split in run_meta; derive both
        # from trace nodes so the workflow token total is consistent.
        plan_tokens = computed_plan_tokens if plan_tokens is None else plan_tokens
        exec_tokens = computed_exec_tokens if exec_tokens is None else exec_tokens
        total_tokens = int(plan_tokens or 0) + int(exec_tokens or 0)
    else:
        total_tokens = run_meta.get("tokens")
        if total_tokens is None:
            total_tokens = int(plan_tokens or 0) + int(exec_tokens or 0)
    tool_calls = run_meta.get("tool_calls")
    if tool_calls is None:
        tool_calls = kind_counts.get("tool_call", 0)
    llm_calls = run_meta.get("llm_calls")
    if llm_calls is None:
        llm_calls = kind_counts.get("llm_call", 0) + (1 if plan_node else 0)
    gate_simulated = run_meta.get("gate_simulated", eval_data.get("gate_simulated"))
    if gate_simulated is None:
        gate_values = [node.get("gate_simulated") for node in nodes if node.get("kind") == "gate_wait"]
        gate_simulated = gate_values[0] if gate_values else None
    gate_wait_ms = eval_data.get("gate_wait_ms")
    if gate_wait_ms is None:
        gate_wait_ms = run_meta.get("gate_wait_ms")
    if gate_wait_ms is None:
        gate_wait_ms = derived["gate_wait_ms_total"]
    summary = {
        "episode_id": str(run_meta.get("episode_id") or episode_start.get("episode_id") or run_path.name),
        "task_id": run_meta.get("task_id") or eval_data.get("task_id") or episode_start.get("task_id"),
        "status": run_meta.get("status"),
        "eval_status": eval_data.get("status"),
        "score": eval_data.get("score"),
        "status_detail": eval_data.get("status_detail"),
        "plan_relation": eval_data.get("plan_relation"),
        "joint_outcome": eval_data.get("joint_outcome"),
        "agent_kind": episode_start.get("agent_kind"),
        "model": run_meta.get("model") or episode_start.get("model"),
        "tool_profile": run_meta.get("tool_profile") or episode_start.get("tool_profile"),
        "tools_count": run_meta.get("tools_count") or episode_start.get("tools_count"),
        "gate_mode": run_meta.get("gate_mode") or eval_data.get("gate_mode") or episode_start.get("gate_mode"),
        "gate_simulated": gate_simulated,
        "gate_wait_ms": gate_wait_ms,
        "steps": run_meta.get("steps"),
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "tokens": total_tokens,
        "plan_tokens": plan_tokens,
        "exec_tokens": exec_tokens,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "kind_counts": kind_counts,
        "stage_count": derived["stage_count"],
        "stage_duration_ms_total": derived["stage_duration_ms_total"],
        "rework_count": rework["count"],
        "rework_execution_count": rework["by_layer"]["execution"]["count"],
        "rework_interaction_count": rework["by_layer"]["interaction"]["count"],
        "rework_reason_counts": rework["reasons"],
    }
    workflow = {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "run_dir": str(run_path),
        "summary": summary,
        "nodes": nodes,
        "edges": edges,
        "plan": plan_section,
        "derived": derived,
        "outcome": {
            "status": eval_data.get("status"),
            "score": eval_data.get("score"),
            "status_detail": eval_data.get("status_detail"),
            "plan_present": eval_data.get("plan_present"),
            "plan_relation": eval_data.get("plan_relation"),
            "joint_outcome": eval_data.get("joint_outcome"),
            "error": eval_data.get("error"),
            "failure_summary": eval_data.get("failure_summary"),
        },
        "warnings": warnings,
    }
    return workflow


def load_csv_rows(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten workflow nodes into one row per node for load.csv."""
    rows: list[dict[str, Any]] = []
    for node in workflow.get("nodes") or []:
        row = {column: node.get(column) for column in LOAD_COLUMNS}
        if row.get("node_id") is None:
            row["node_id"] = node.get("id")
        rows.append(row)
    return rows


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    return None


def request_records(
    events: list[dict[str, Any]],
    spans: list[dict[str, Any]],
    engine_samples: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """One record per LLM request (llm_call event), including the planner."""
    rows: list[dict[str, Any]] = []
    samples = engine_samples or []
    for event in events:
        if event.get("type") != "llm_call":
            continue
        tokens = _tokens_from_event(event)
        prompt_tokens = tokens["prompt_tokens"]
        cached_tokens = tokens["cached_tokens"]
        cache_miss_tokens = _int(event.get("cache_miss_tokens"))
        if cache_miss_tokens is None and prompt_tokens is not None and cached_tokens is not None:
            cache_miss_tokens = max(0, prompt_tokens - cached_tokens)
        cache_hit_ratio = _float(event.get("cache_hit_ratio"))
        if cache_hit_ratio is None and prompt_tokens and cached_tokens is not None:
            cache_hit_ratio = round(cached_tokens / prompt_tokens, 4)
        seq = _int(event.get("seq"))
        phase = event.get("phase")
        stage = "plan" if phase == "plan" else _active_stage(seq, spans)
        ttft_val = _float(event.get("ttft_ms"))
        latency_val = _float(event.get("latency_ms"))
        aligned = align_request_engine_metrics(
            samples,
            _float(event.get("started_at_unix")),
            _float(event.get("ended_at_unix")),
            latency_ms=latency_val,
            ttft_ms=ttft_val,
            completion_tokens=tokens["completion_tokens"],
        )
        rows.append({
            "request_index": len(rows) + 1,
            "seq": seq,
            "node_id": event.get("node_id"),
            "step_id": _int(event.get("step_id")),
            "parent_id": event.get("parent_id"),
            "stage": stage,
            "phase": phase,
            "model": event.get("model"),
            "status": event.get("status"),
            "finish_reason": event.get("finish_reason"),
            "truncated": _bool(event.get("truncated")),
            "max_tokens": _int(event.get("max_tokens")),
            "temperature": _float(event.get("temperature")),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": tokens["completion_tokens"],
            "total_tokens": tokens["total_tokens"],
            "cached_tokens": cached_tokens,
            "cache_miss_tokens": cache_miss_tokens,
            "cache_hit_ratio": cache_hit_ratio,
            "context_delta_tokens": _int(event.get("context_delta_tokens")),
            "ttft_ms": ttft_val,
            "latency_ms": latency_val,
            "tools_count": _int(event.get("tools_count")),
            "schema_chars": _int(event.get("schema_chars")),
            "schema_tokens_est": _int(event.get("schema_tokens_est")),
            "decode_ms": aligned["decode_ms"],
            "tpot_ms": aligned["tpot_ms"],
            "engine_samples": aligned["engine_samples"],
            "engine_kv_peak_perc": aligned["engine_kv_peak_perc"],
            "engine_waiting_max": aligned["engine_waiting_max"],
            "engine_running_max": aligned["engine_running_max"],
        })
    return rows


def tool_records(
    events: list[dict[str, Any]], spans: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One record per tool call (tool_call event), with derived core/distractor role."""
    tools_core: set[str] = set()
    tools_distractors: set[str] = set()
    for event in events:
        if event.get("type") == "episode_start":
            tools_core = {str(item) for item in event.get("tools_core") or []}
            tools_distractors = {str(item) for item in event.get("tools_distractors") or []}
            break
    rows: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "tool_call":
            continue
        seq = _int(event.get("seq"))
        tool = event.get("tool")
        tool_name = str(tool) if tool is not None else ""
        role = None
        if tool_name:
            if tool_name in tools_core:
                role = "core"
            elif tool_name in tools_distractors:
                role = "distractor"
        latency = _float(event.get("latency_ms"))
        wait_ms = _float(event.get("gate_wait_ms")) if tool == "gate.request" else None
        active_ms = latency
        if active_ms is not None and wait_ms is not None:
            active_ms = round(max(0.0, active_ms - wait_ms), 3)
        exec_mode = event.get("exec_mode")
        mock = _bool(event.get("mock"))
        if mock is None:
            mock = exec_mode == "mock_local"
        raw_footprint = event.get("client_footprint")
        footprint: dict[str, Any] = raw_footprint if isinstance(raw_footprint, dict) else {}
        rows.append({
            "seq": seq,
            "node_id": event.get("node_id"),
            "step_id": _int(event.get("step_id")),
            "parent_id": event.get("parent_id"),
            "stage": _active_stage(seq, spans),
            "tool": tool,
            "tool_role": role,
            "mock": mock,
            "status": event.get("status"),
            "latency_ms": latency,
            "active_ms": active_ms,
            "wait_ms": wait_ms,
            "bytes_in": _int(event.get("bytes_in")),
            "bytes_out": _int(event.get("bytes_out")),
            "content_len": _int(event.get("content_len")),
            "exec_mode": exec_mode,
            "network_path": event.get("network_path"),
            "remote_tool": _bool(event.get("remote_tool")),
            "authoritative": _bool(event.get("authoritative")),
            "network_rtt_ms": _float(event.get("network_rtt_ms")),
            "server_processing_ms": _float(event.get("server_processing_ms")),
            "http_status": _int(event.get("http_status")),
            "retry_count": _int(event.get("retry_count")),
            "attempt": _int(event.get("attempt")),
            "retryable": _bool(event.get("retryable")),
            "failure_origin": event.get("failure_origin"),
            "error": _preview(event.get("error"), 300),
            "cpu_pct": _float(event.get("cpu_pct")),
            "rss_mb": _float(event.get("rss_mb")),
            "gpu_mem_mb": _float(event.get("gpu_mem_mb")),
            "client_cpu_ms": _float(event.get("client_cpu_ms")) if event.get("client_cpu_ms") is not None else _float(footprint.get("cpu_ms")),
            "client_rss_peak_mb": _float(event.get("client_rss_peak_mb")) if event.get("client_rss_peak_mb") is not None else _float(footprint.get("rss_peak_mb")),
            "system_mem_used_mb": _float(event.get("system_mem_used_mb")) if event.get("system_mem_used_mb") is not None else _float(footprint.get("system_mem_used_mb")),
        })
    return rows


def stage_records(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """One record per stage span in the derived workflow."""
    rows: list[dict[str, Any]] = []
    for span in (workflow.get("derived") or {}).get("stage_spans") or []:
        if not isinstance(span, dict):
            continue
        rows.append({
            "stage": span.get("stage"),
            "status": span.get("status"),
            "start_seq": span.get("start_seq"),
            "end_seq": span.get("end_seq"),
            "start_step_id": span.get("start_step_id"),
            "end_step_id": span.get("end_step_id"),
            "start_ts": span.get("start_ts"),
            "end_ts": span.get("end_ts"),
            "duration_ms": _float(span.get("duration_ms")),
            "note": span.get("note"),
        })
    return rows


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_value(row.get(column)) for column in columns})


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


def workflow_paths(run_dir: str | Path) -> tuple[Path, Path]:
    """workflow.json and load.csv always live beside trace.jsonl."""
    target = Path(run_dir)
    return target / "workflow.json", target / "load.csv"


def load_table_paths(run_dir: str | Path) -> dict[str, Path]:
    """All load outputs live in the same directory as the episode trace."""
    target = Path(run_dir)
    return {
        "workflow": target / "workflow.json",
        "load": target / "load.csv",
        "requests": target / "requests.json",
        "tools": target / "tools.json",
        "stages": target / "stages.json",
    }


def write_workflow(run_dir: str | Path) -> dict[str, Any]:
    """Write workflow.json, load.csv and split JSON load files beside trace.jsonl."""
    workflow = build_workflow(run_dir)
    paths = load_table_paths(run_dir)
    paths["workflow"].parent.mkdir(parents=True, exist_ok=True)
    paths["workflow"].write_text(
        json.dumps(workflow, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    _write_csv(paths["load"], LOAD_COLUMNS, load_csv_rows(workflow))
    events, _warnings = _read_events(Path(run_dir) / "trace.jsonl")
    engine_samples = read_engine_metrics(Path(run_dir) / "engine_metrics.jsonl")
    spans = (workflow.get("derived") or {}).get("stage_spans") or []
    episode_id = (workflow.get("summary") or {}).get("episode_id")
    request_rows = request_records(events, spans, engine_samples=engine_samples)
    tool_rows = tool_records(events, spans)
    stage_rows = stage_records(workflow)
    _write_json(paths["requests"], {
        "schema_version": "load.requests.v1",
        "episode_id": episode_id,
        "source": "trace.jsonl",
        "request_count": len(request_rows),
        "requests": request_rows,
    })
    _write_json(paths["tools"], {
        "schema_version": "load.tools.v1",
        "episode_id": episode_id,
        "source": "trace.jsonl",
        "tool_call_count": len(tool_rows),
        "tool_calls": tool_rows,
    })
    _write_json(paths["stages"], {
        "schema_version": "load.stages.v1",
        "episode_id": episode_id,
        "source": "trace.jsonl",
        "stage_count": len(stage_rows),
        "stages": stage_rows,
    })
    return workflow


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python -m runner.workflow <run_dir> [<run_dir> ...]")
        return 2
    for run_dir in args:
        workflow = write_workflow(run_dir)
        summary = workflow["summary"]
        print(
            f"{run_dir}: {summary.get('node_count')} nodes, "
            f"{summary.get('edge_count')} edges, "
            f"{summary.get('kind_counts')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
