"""S7 L1 pilot report: matrix table, rework/deviation, and load figures.

Reads recorded runs under code/runs/ (default glob l1-*-pilot-s*-*), writes a
deterministic JSON/Markdown report and four SVG figures under runs/analysis.
Every aggregate point keeps the contributing run_ids; error and fail are
reported separately, and goodput/conditional token use only successful runs.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from xml.sax.saxutils import escape as xml_escape

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.workflow import build_workflow  # noqa: E402

RUNS_ROOT = CODE_ROOT / "runs"
OUTPUT_DIR = RUNS_ROOT / "analysis"
DEFAULT_PATTERN = "l1-*-pilot-s*-*"
MATRIX_RE = re.compile(r"^(?P<task>l1-.+)-pilot-s(?P<seed>\d+)-(?P<profile>oracle|pool20)$")
STAGE_ORDER = ["plan", "data_check", "analysis", "figure", "report", "unassigned"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _read_events(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "trace.jsonl"
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


def _mean(values: Iterable[float | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _median(values: Iterable[float | None]) -> float | None:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    mid = len(vals) // 2
    if len(vals) % 2:
        return round(vals[mid], 3)
    return round((vals[mid - 1] + vals[mid]) / 2.0, 3)


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _stage_sort_key(stage: str) -> tuple[int, str]:
    return (STAGE_ORDER.index(stage) if stage in STAGE_ORDER else len(STAGE_ORDER), stage)


def classify_rework(events: list[dict[str, Any]], run_meta: dict[str, Any], evaluation: dict[str, Any]) -> dict[str, Any]:
    """Heuristic rework events derived only from recorded trace evidence."""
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
            details.append({"reason": "tool_error", "seq": seq, "tool": tool, "detail": str(event.get("error"))[:160]})
        args = json.dumps(event.get("args"), sort_keys=True, ensure_ascii=False)
        key = (tool, args)
        if key in seen_calls:
            if tool in {"git.local", "pytest.local"}:
                reason = "repeated_validation"
            elif tool == "python.local":
                reason = "repeated_execution"
            elif tool == "filesystem.mcp":
                reason = "repeated_read"
            else:
                reason = "repeated_tool_call"
            reasons[reason] += 1
            details.append({"reason": reason, "seq": seq, "tool": tool, "previous_seq": seen_calls[key]})
        else:
            seen_calls[key] = seq
    stage_starts = Counter(e.get("stage") for e in events if e.get("type") == "stage_start")
    for stage, count in sorted(stage_starts.items()):
        if count > 1:
            reasons["stage_reopen"] += count - 1
            details.append({"reason": "stage_reopen", "stage": stage, "count": count})
    for event in events:
        if event.get("type") == "human_gate_decision" and event.get("decision") == "reject":
            reasons["gate_rejection"] += 1
            details.append({"reason": "gate_rejection", "gate_id": event.get("gate_id"), "detail": event.get("gate_reject_reason")})
        if event.get("type") == "plan" and (_int(event.get("parse_retries")) or 0) > 0:
            reasons["plan_parse_retry"] += _int(event.get("parse_retries")) or 0
            details.append({"reason": "plan_parse_retry", "count": _int(event.get("parse_retries"))})
    return {"reasons": dict(reasons), "count": sum(reasons.values()), "events": details}


def _collect_load(workflow: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nodes = workflow.get("nodes") or []
    stage_acc: dict[str, dict[str, list[float]]] = {}
    request_rows: list[dict[str, Any]] = []
    request_index = 0
    for node in nodes:
        if node.get("kind") not in {"plan", "llm_call"}:
            continue
        if node.get("kind") == "llm_call" and node.get("phase") == "plan":
            continue
        stage = "plan" if node.get("kind") == "plan" else (node.get("stage") or "unassigned")
        prompt = _num(node.get("prompt_tokens")) or 0.0
        cached = _num(node.get("cached_tokens")) or 0.0
        total = _num(node.get("total_tokens"))
        if total is None:
            total = prompt + (_num(node.get("completion_tokens")) or 0.0)
        acc = stage_acc.setdefault(stage, {"total_tokens": [], "prompt_tokens": [], "cached_tokens": [], "ttft_ms": [], "duration_ms": []})
        acc["total_tokens"].append(total)
        acc["prompt_tokens"].append(prompt)
        acc["cached_tokens"].append(cached)
        if _num(node.get("ttft_ms")) is not None:
            acc["ttft_ms"].append(_num(node.get("ttft_ms")) or 0.0)
        if _num(node.get("duration_ms")) is not None:
            acc["duration_ms"].append(_num(node.get("duration_ms")) or 0.0)
        if node.get("kind") == "llm_call":
            request_index += 1
            request_rows.append({
                "request_index": request_index,
                "node_id": node.get("id"),
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "cache_hit_ratio": round(cached / prompt, 4) if prompt > 0 else None,
                "ttft_ms": _num(node.get("ttft_ms")),
                "total_tokens": total,
                "stage": stage,
            })
    stage_rows: dict[str, Any] = {}
    for stage, acc in sorted(stage_acc.items(), key=lambda kv: _stage_sort_key(kv[0])):
        prompt_sum = sum(acc["prompt_tokens"])
        cached_sum = sum(acc["cached_tokens"])
        stage_rows[stage] = {
            "total_tokens": round(sum(acc["total_tokens"]), 3),
            "prompt_tokens": round(prompt_sum, 3),
            "cached_tokens": round(cached_sum, 3),
            "cached_share": round(cached_sum / prompt_sum, 4) if prompt_sum > 0 else None,
            "ttft_ms": _mean(acc["ttft_ms"]),
            "duration_ms": round(sum(acc["duration_ms"]), 3),
        }
    return stage_rows, request_rows


def collect_run_dir(run_dir: Path) -> dict[str, Any] | None:
    evaluation = _read_json(run_dir / "eval.json")
    if evaluation is None:
        return None
    run_meta = _read_json(run_dir / "run_meta.json") or {}
    workflow = _read_json(run_dir / "workflow.json")
    if workflow is None:
        try:
            workflow = build_workflow(run_dir)
        except Exception:
            workflow = {}
    plan = _read_json(run_dir / "plan.json")
    events = _read_events(run_dir)
    summary = workflow.get("summary") or {}
    derived = workflow.get("derived") or {}
    alignment = evaluation.get("plan_alignment") or {}
    episode_id = str(evaluation.get("episode_id") or run_meta.get("episode_id") or run_dir.name)
    match = MATRIX_RE.match(run_dir.name)
    profile = (match.group("profile") if match else run_meta.get("tool_profile")) or "unknown"
    seed = _int(match.group("seed")) if match else _int(run_meta.get("seed"))
    task_id = (match.group("task") if match else run_meta.get("task_id")) or episode_id
    status = str(evaluation.get("status") or "unknown")
    error_class = None
    if status == "error":
        error_class = run_meta.get("error_class") or evaluation.get("error_class")
        if not error_class:
            nested_error = run_meta.get("error")
            if isinstance(nested_error, dict):
                error_class = nested_error.get("error_class")
        if not error_class:
            for event in events:
                if event.get("type") in {"error", "budget_exhausted"}:
                    error_class = event.get("error_class") or event.get("type")
                    break
        error_class = str(error_class or "error")
    rework = classify_rework(events, run_meta, evaluation)
    for event in rework["events"]:
        event["run_id"] = episode_id
    nodes = workflow.get("nodes") or []
    tool_nodes = [n for n in nodes if n.get("kind") == "tool_call"]
    distractors = set(run_meta.get("tools_distractors") or [])
    distractor_calls = sum(1 for n in tool_nodes if n.get("tool") in distractors)
    invalid_calls = sum(1 for n in tool_nodes if n.get("error"))
    stage_rows, request_rows = _collect_load(workflow)
    gate_wait = _num(summary.get("gate_wait_ms"))
    if gate_wait is None:
        gate_wait = _num(run_meta.get("gate_wait_ms"))
    tokens = _int(summary.get("tokens"))
    if not tokens:
        tokens = _int(run_meta.get("tokens")) or 0
    try:
        run_rel = str(run_dir.relative_to(RUNS_ROOT))
    except ValueError:
        run_rel = str(run_dir)
    row = {
        "run_id": episode_id,
        "run_dir": run_rel,
        "task_id": task_id,
        "profile": profile,
        "seed": seed,
        "status": status,
        "score": evaluation.get("score"),
        "error_class": error_class,
        "error": (str(evaluation.get("error") or run_meta.get("error") or "")[:200] or None),
        "steps": _int(summary.get("steps")) if summary.get("steps") is not None else _int(run_meta.get("steps")),
        "tool_calls": _int(summary.get("tool_calls")) if summary.get("tool_calls") is not None else _int(run_meta.get("tool_calls")),
        "llm_calls": _int(summary.get("llm_calls")) if summary.get("llm_calls") is not None else _int(run_meta.get("llm_calls")),
        "tokens": tokens,
        "plan_tokens": _int(summary.get("plan_tokens")),
        "exec_tokens": _int(summary.get("exec_tokens")),
        "plan_relation": str(alignment.get("plan_relation") or evaluation.get("plan_relation") or "undefined"),
        "joint_outcome": evaluation.get("joint_outcome"),
        "plan_coverage": _num(alignment.get("plan_coverage")),
        "depth_ratio": _num(alignment.get("depth_ratio")),
        "order_violations": _int(alignment.get("order_violations")),
        "unplanned_tool_calls": _int(alignment.get("unplanned_tool_calls")),
        "unmatched_plan_steps": _int(alignment.get("unmatched_plan_steps")),
        "plan_nodes": _int(alignment.get("plan_nodes")),
        "exec_nodes": _int(alignment.get("exec_nodes")),
        "node_count": _int(summary.get("node_count")),
        "edge_count": _int(summary.get("edge_count")),
        "depth": derived.get("depth"),
        "max_width": derived.get("max_width"),
        "critical_path_ms": (derived.get("critical_path") or {}).get("duration_ms"),
        "gate_wait_ms": gate_wait,
        "gate_wait_ratio": _num(derived.get("gate_wait_ratio")),
        "gate_mode": summary.get("gate_mode") or run_meta.get("gate_mode"),
        "gate_simulated": summary.get("gate_simulated") if summary.get("gate_simulated") is not None else run_meta.get("gate_simulated"),
        "gate_decision": summary.get("gate_decision") if summary.get("gate_decision") is not None else evaluation.get("gate_decision"),
        "rejection_count": _int(evaluation.get("rejection_count") or run_meta.get("rejection_count")),
        "tools_count": _int(summary.get("tools_count")) if summary.get("tools_count") is not None else _int(run_meta.get("tools_count")),
        "tool_calls_total": len(tool_nodes),
        "distractor_tool_calls": distractor_calls,
        "invalid_tool_calls": invalid_calls,
        "rework_count": rework["count"],
        "rework_reasons": rework["reasons"],
        "rework_events": rework["events"],
        "model": summary.get("model") or run_meta.get("model"),
        "stage_rows": stage_rows,
        "request_rows": request_rows,
    }
    return {
        "row": row,
        "workflow": workflow,
        "plan": plan,
        "evaluation": evaluation,
        "run_meta": run_meta,
        "events": events,
    }


def iter_run_dirs(runs_root: Path, pattern: str) -> list[Path]:
    if not runs_root.is_dir():
        return []
    dirs = []
    for path in sorted(runs_root.iterdir(), key=lambda p: p.name):
        if not path.is_dir() or path.name.startswith("_") or path.name == "analysis":
            continue
        if fnmatch.fnmatch(path.name, pattern) and (path / "eval.json").is_file():
            dirs.append(path)
    return dirs


def build_report(details: list[dict[str, Any]], runs_root: Path = RUNS_ROOT, pattern: str = DEFAULT_PATTERN, representative_run_id: str | None = None) -> dict[str, Any]:
    rows = [item["row"] for item in details]
    status_counts = Counter(row["status"] for row in rows)
    plan_counts = Counter(row["plan_relation"] for row in rows)
    profiles = sorted(set(row["profile"] for row in rows))
    profile_stats: dict[str, Any] = {}
    for profile in profiles:
        group = [row for row in rows if row["profile"] == profile]
        passed = [row for row in group if row["status"] == "pass"]
        failed = [row for row in group if row["status"] == "fail"]
        errored = [row for row in group if row["status"] == "error"]
        total_tokens = sum(int(row["tokens"] or 0) for row in group)
        success_tokens = [int(row["tokens"] or 0) for row in passed]
        profile_stats[profile] = {
            "runs": len(group),
            "pass": len(passed),
            "fail": len(failed),
            "error": len(errored),
            "pass_rate_overall": _rate(len(passed), len(group)),
            "pass_rate_valid": _rate(len(passed), len(passed) + len(failed)),
            "tokens_total": total_tokens,
            "tokens_mean_all": _mean(int(row["tokens"] or 0) for row in group),
            "tokens_mean_success": _mean(success_tokens),
            "tokens_median_success": _median(success_tokens),
            "goodput_success_per_million_tokens": round(len(passed) / (total_tokens / 1_000_000.0), 4) if total_tokens else None,
            "plan_tokens_mean_success": _mean(int(row["plan_tokens"] or 0) for row in passed),
            "exec_tokens_mean_success": _mean(int(row["exec_tokens"] or 0) for row in passed),
            "steps_mean_success": _mean(int(row["steps"] or 0) for row in passed),
            "tool_calls_mean_success": _mean(int(row["tool_calls"] or 0) for row in passed),
            "llm_calls_mean_success": _mean(int(row["llm_calls"] or 0) for row in passed),
            "node_count_mean_success": _mean(int(row["node_count"] or 0) for row in passed),
            "depth_mean_success": _mean(_num(row["depth"]) for row in passed),
        }
    rework_counts: Counter[str] = Counter()
    for row in rows:
        rework_counts.update(row["rework_reasons"])
    rework_total = sum(rework_counts.values())
    top_reasons = rework_counts.most_common()
    top3 = sum(count for _, count in top_reasons[:3])
    tool_stats: dict[str, Any] = {}
    for profile in profiles:
        group = [row for row in rows if row["profile"] == profile]
        calls = sum(int(row["tool_calls_total"] or 0) for row in group)
        distractor_calls = sum(int(row["distractor_tool_calls"] or 0) for row in group)
        invalid_calls = sum(int(row["invalid_tool_calls"] or 0) for row in group)
        tool_stats[profile] = {
            "runs": len(group),
            "tool_calls": calls,
            "distractor_tool_calls": distractor_calls,
            "distractor_call_ratio": _rate(distractor_calls, calls),
            "invalid_tool_calls": invalid_calls,
            "invalid_call_ratio": _rate(invalid_calls, calls),
            "tools_count_mean": _mean(_num(row["tools_count"]) for row in group),
        }
    gate_rows = [row for row in rows if row.get("gate_mode") == "scripted_user"]
    gate_waits = [_num(row.get("gate_wait_ms")) for row in gate_rows if _num(row.get("gate_wait_ms")) is not None]
    gate_summary = {
        "scripted_user_runs": len(gate_rows),
        "nonzero_wait_runs": sum(1 for v in gate_waits if v and v > 0),
        "gate_wait_ms_mean": _mean(gate_waits),
        "gate_wait_ms_total": round(sum(gate_waits), 3) if gate_waits else None,
        "gate_simulated_runs": sum(1 for row in gate_rows if row.get("gate_simulated")),
    }
    valid_rows = [row for row in rows if row["status"] in {"pass", "fail"}]
    nontrivial = [
        row for row in valid_rows
        if row["plan_relation"] == "diverged" and (
            (row["plan_coverage"] is not None and row["plan_coverage"] < 0.8)
            or (row["depth_ratio"] is not None and row["depth_ratio"] > 1.5)
            or (row["order_violations"] or 0) > 0
        )
    ]
    deviation_summary = {
        "valid_runs": len(valid_rows),
        "nontrivial_diverged_runs": len(nontrivial),
        "nontrivial_diverged_ratio": _rate(len(nontrivial), len(valid_rows)),
        "plan_relation_counts": dict(plan_counts),
    }
    rep_detail = None
    rep_reason = None
    if representative_run_id:
        rep_detail = next((d for d in details if d["row"]["run_id"] == representative_run_id), None)
        rep_reason = f"explicit --representative {representative_run_id}"
    if rep_detail is None:
        passed_llm = [d for d in details if d["row"]["status"] == "pass" and d["row"].get("llm_calls")]
        pool = passed_llm or [d for d in details if d["row"]["status"] == "pass"] or details
        if pool:
            rep_detail = max(pool, key=lambda d: (int(d["row"]["tokens"] or 0), d["row"]["run_id"]))
            rep_reason = "highest-token passing LLM run (deterministic tie-break: run_id)"
    rep: dict[str, Any] = {}
    if rep_detail is not None:
        workflow = rep_detail["workflow"]
        plan = rep_detail["plan"] or {}
        plan_nodes = []
        plan_edges = []
        steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
        if steps and all(isinstance(step, dict) for step in steps):
            for idx, step in enumerate(steps):
                plan_nodes.append({
                    "id": str(step.get("id") or f"step-{idx + 1}"),
                    "label": str(step.get("tool") or step.get("action") or step.get("title") or ""),
                    "depth": _int(step.get("depth")),
                })
            raw_edges = plan.get("edges")
            if isinstance(raw_edges, list):
                plan_edges = [[str(e[0]), str(e[1])] for e in raw_edges if isinstance(e, list) and len(e) == 2]
            else:
                for step in steps:
                    for dep in step.get("depends_on") or []:
                        plan_edges.append([str(dep), str(step.get("id"))])
        elif steps:
            for idx, step in enumerate(steps):
                plan_nodes.append({"id": f"s{idx + 1}", "label": str(step)[:40], "depth": idx})
            plan_edges = [[f"s{i + 1}", f"s{i + 2}"] for i in range(len(steps) - 1)]
        incoming: dict[str, list[str]] = defaultdict(list)
        for edge in plan_edges:
            incoming[edge[1]].append(edge[0])
        depth_cache: dict[str, int] = {}

        def plan_depth(node_id: str, stack: set[str] | None = None) -> int:
            if node_id in depth_cache:
                return depth_cache[node_id]
            stack = stack or set()
            if node_id in stack:
                return 0
            parents = incoming.get(node_id) or []
            depth = 0 if not parents else 1 + max(plan_depth(p, stack | {node_id}) for p in parents)
            depth_cache[node_id] = depth
            return depth

        for node in plan_nodes:
            if node.get("depth") is None:
                node["depth"] = plan_depth(node["id"])
        exec_nodes = []
        exec_edges = []
        for node in workflow.get("nodes") or []:
            if node.get("kind") in {"plan", "llm_call", "tool_call", "gate_wait", "submit"}:
                exec_nodes.append({
                    "id": node.get("id"),
                    "label": str(node.get("tool") or node.get("kind")),
                    "kind": node.get("kind"),
                    "stage": node.get("stage"),
                    "duration_ms": node.get("duration_ms"),
                    "wait_ms": node.get("wait_ms"),
                    "status": node.get("status"),
                })
        for edge in workflow.get("edges") or []:
            exec_edges.append([edge.get("from"), edge.get("to"), edge.get("type")])
        rep = {
            "run_id": rep_detail["row"]["run_id"],
            "selection_reason": rep_reason,
            "plan_nodes": plan_nodes,
            "plan_edges": plan_edges,
            "exec_nodes": exec_nodes,
            "exec_edges": exec_edges,
            "stage_spans": ((workflow.get("derived") or {}).get("stage_spans") or []),
            "workflow_summary": workflow.get("summary") or {},
            "workflow_derived": {k: v for k, v in (workflow.get("derived") or {}).items() if k != "stage_spans"},
        }
    by_stage: dict[str, list[dict[str, Any]]] = {}
    by_request: dict[str, list[dict[str, Any]]] = {}
    for profile in profiles:
        group_details = [d for d in details if d["row"]["profile"] == profile]
        stage_acc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for detail in group_details:
            for stage, value in detail["row"]["stage_rows"].items():
                stage_acc[stage].append({"run_id": detail["row"]["run_id"], **value})
        stage_out = []
        for stage in sorted(stage_acc, key=_stage_sort_key):
            vals = stage_acc[stage]
            prompt_sum = sum(v.get("prompt_tokens") or 0 for v in vals)
            cached_sum = sum(v.get("cached_tokens") or 0 for v in vals)
            stage_out.append({
                "stage": stage,
                "n_runs": len(vals),
                "run_ids": [v["run_id"] for v in vals],
                "mean_total_tokens": _mean(v.get("total_tokens") for v in vals),
                "mean_ttft_ms": _mean(v.get("ttft_ms") for v in vals),
                "mean_duration_ms": _mean(v.get("duration_ms") for v in vals),
                "cached_share": round(cached_sum / prompt_sum, 4) if prompt_sum else None,
            })
        by_stage[profile] = stage_out
        req_acc: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for detail in group_details:
            for item in detail["row"]["request_rows"]:
                req_acc[int(item["request_index"])].append({"run_id": detail["row"]["run_id"], **item})
        req_out = []
        for idx in sorted(req_acc):
            vals = req_acc[idx]
            req_out.append({
                "request_index": idx,
                "n_runs": len(vals),
                "run_ids": [v["run_id"] for v in vals],
                "mean_prompt_tokens": _mean(v.get("prompt_tokens") for v in vals),
                "mean_cached_tokens": _mean(v.get("cached_tokens") for v in vals),
                "mean_cache_hit_ratio": _mean(v.get("cache_hit_ratio") for v in vals),
                "mean_ttft_ms": _mean(v.get("ttft_ms") for v in vals),
                "mean_total_tokens": _mean(v.get("total_tokens") for v in vals),
            })
        by_request[profile] = req_out
    return {
        "schema": "pilot_report.v1",
        "generated_by": "pilot_report.py",
        "runs_root": str(runs_root),
        "pattern": pattern,
        "summary": {
            "total_runs": len(rows),
            "by_status": dict(sorted(status_counts.items())),
            "by_profile": profile_stats,
            "plan_relation_counts": dict(sorted(plan_counts.items())),
            "rework_reason_counts": dict(rework_counts.most_common()),
            "rework_total": rework_total,
            "rework_top3_coverage": _rate(top3, rework_total),
            "rework_classes": len(rework_counts),
            "tool_profile_stats": tool_stats,
            "gate": gate_summary,
            "deviation": deviation_summary,
            "representative_run_id": rep.get("run_id"),
            "representative_selection_reason": rep.get("selection_reason"),
            "definitions": {
                "valid_run": "status in {pass, fail}; error runs are excluded",
                "goodput_success_per_million_tokens": "pass count / (all runs tokens / 1e6) for the profile",
                "conditional_tokens": "tokens mean/median over status=pass runs only",
                "error_vs_fail": "fail = task verdict failed; error = run failed before task verdict (separate bucket)",
            },
        },
        "rows": rows,
        "rework_events": [event for row in rows for event in row["rework_events"]],
        "deviation": [
            {"run_id": row["run_id"], "profile": row["profile"], "seed": row["seed"], "status": row["status"],
             "plan_relation": row["plan_relation"], "plan_coverage": row["plan_coverage"],
             "depth_ratio": row["depth_ratio"], "order_violations": row["order_violations"],
             "unplanned_tool_calls": row["unplanned_tool_calls"], "unmatched_plan_steps": row["unmatched_plan_steps"],
             "plan_nodes": row["plan_nodes"], "exec_nodes": row["exec_nodes"]}
            for row in rows
        ],
        "representative": rep,
        "load": {"by_stage": by_stage, "by_request": by_request},
    }


def load_report(runs_root: Path, pattern: str = DEFAULT_PATTERN, representative: str | None = None) -> dict[str, Any]:
    details = []
    for run_dir in iter_run_dirs(runs_root, pattern):
        collected = collect_run_dir(run_dir)
        if collected is not None:
            details.append(collected)
    return build_report(details, runs_root=runs_root, pattern=pattern, representative_run_id=representative)


FIGURE_FILES = [
    "fig1_plan_vs_execution.svg",
    "fig2_stage_waterfall.svg",
    "fig3_rework_deviation.svg",
    "fig4_load_profile.svg",
]
PROFILE_COLORS = {"oracle": "#2f6f9f", "pool20": "#c9752b", "pool40": "#6b8e23", "unknown": "#7b8794"}
KIND_COLORS = {
    "plan": "#805ad5",
    "llm_call": "#3182ce",
    "tool_call": "#38a169",
    "gate_wait": "#dd6b20",
    "submit": "#4a5568",
    "error": "#c53030",
}
STAGE_COLORS = {
    "plan": "#805ad5",
    "data_check": "#2f6f9f",
    "analysis": "#2c7a7b",
    "figure": "#b7791f",
    "report": "#805ad5",
    "unassigned": "#7b8794",
}


def _svg_doc(width: int, height: int, body: str) -> str:
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='%s' height='%s' viewBox='0 0 %s %s' "
        "font-family='Segoe UI, Arial, sans-serif'>"
        "<rect width='%s' height='%s' fill='#ffffff'/>%s</svg>"
    ) % (width, height, width, height, width, height, body)


def _svg_text(x: float, y: float, text: Any, size: int = 12, fill: str = "#1f2933", anchor: str = "start", weight: str = "normal") -> str:
    return "<text x='%s' y='%s' font-size='%s' fill='%s' text-anchor='%s' font-weight='%s'>%s</text>" % (
        round(x, 2), round(y, 2), size, fill, anchor, weight, xml_escape(str(text)))


def _svg_rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "none", rx: float = 3, opacity: float = 1.0) -> str:
    return "<rect x='%s' y='%s' width='%s' height='%s' rx='%s' fill='%s' stroke='%s' opacity='%s'/>" % (
        round(x, 2), round(y, 2), round(w, 2), round(h, 2), rx, fill, stroke, opacity)


def _svg_line(x1: float, y1: float, x2: float, y2: float, stroke: str = "#cbd2d9", width: float = 1.0, dash: str = "") -> str:
    dash_attr = " stroke-dasharray='%s'" % dash if dash else ""
    return "<line x1='%s' y1='%s' x2='%s' y2='%s' stroke='%s' stroke-width='%s'%s/>" % (
        round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), stroke, width, dash_attr)


def _svg_circle(cx: float, cy: float, r: float, fill: str, stroke: str = "#ffffff") -> str:
    return "<circle cx='%s' cy='%s' r='%s' fill='%s' stroke='%s' stroke-width='1.5'/>" % (
        round(cx, 2), round(cy, 2), r, fill, stroke)


def _svg_legend(x: float, y: float, items: list[tuple[str, str]]) -> str:
    parts = []
    cursor = x
    for label, color in items:
        parts.append(_svg_rect(cursor, y - 9, 12, 12, color, rx=2))
        parts.append(_svg_text(cursor + 17, y, label, size=11, fill="#52606d"))
        cursor += 30 + 7 * len(label)
    return "".join(parts)


def render_plan_execution_svg(report: dict[str, Any]) -> str:
    rep = report.get("representative") or {}
    width = 1120
    margin = 40
    plan_nodes = rep.get("plan_nodes") or []
    plan_edges = rep.get("plan_edges") or []
    exec_nodes = rep.get("exec_nodes") or []
    title = "Figure 1. Representative run %s: planned DAG vs executed workflow" % (rep.get("run_id") or "none")
    subtitle = "Selection: %s. Plan nodes are layered by dependency depth; executed nodes are ordered by trace seq." % (rep.get("selection_reason") or "n/a")
    parts = [_svg_text(margin, 28, title, size=16, weight="bold"), _svg_text(margin, 47, subtitle, size=11, fill="#52606d")]
    y_cursor = 72
    if not plan_nodes:
        parts.append(_svg_text(margin, y_cursor + 20, "No plan nodes recorded for this run (scripted or plan-less).", size=12, fill="#52606d"))
        y_cursor += 50
    else:
        by_depth: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for idx, node in enumerate(plan_nodes):
            by_depth[int(node.get("depth") or 0)].append({"node": node, "idx": idx})
        max_depth = max(by_depth) if by_depth else 0
        max_rows = max((len(v) for v in by_depth.values()), default=1)
        col_w = 164
        row_h = 42
        box_w = 146
        box_h = 28
        plan_h = max(140, 40 + max_rows * row_h)
        pos: dict[str, tuple[float, float]] = {}
        for depth in sorted(by_depth):
            x = margin + depth * col_w
            for row_idx, item in enumerate(by_depth[depth]):
                node = item["node"]
                y = y_cursor + 14 + row_idx * row_h
                pos[str(node.get("id"))] = (x, y)
        for edge in plan_edges:
            src = pos.get(str(edge[0]))
            dst = pos.get(str(edge[1]))
            if not src or not dst:
                continue
            parts.append(_svg_line(src[0] + box_w, src[1] + box_h / 2, dst[0], dst[1] + box_h / 2, stroke="#a0aec0", width=1.2))
        for node_id, (x, y) in pos.items():
            node = next((n for n in plan_nodes if str(n.get("id")) == node_id), {})
            parts.append(_svg_rect(x, y, box_w, box_h, "#f7fafc", "#4a5568", rx=4))
            label = str(node.get("label") or node_id)[:22]
            parts.append(_svg_text(x + 6, y + 18, label, size=10, fill="#1f2933"))
        parts.append(_svg_text(margin, y_cursor + 8, "Plan DAG (%d nodes, %d edges)" % (len(plan_nodes), len(plan_edges)), size=12, weight="bold", fill="#2d3748"))
        legend_y = y_cursor + plan_h - 4
        parts.append(_svg_text(margin, legend_y + 12, "Plan layout: depth %d columns; nodes are labeled by planned tool/action." % (max_depth + 1), size=10, fill="#7b8794"))
        y_cursor += plan_h + 18
    parts.append(_svg_line(margin, y_cursor, width - margin, y_cursor, stroke="#e4e7eb"))
    y_cursor += 26
    if not exec_nodes:
        parts.append(_svg_text(margin, y_cursor + 20, "No executed nodes recorded.", size=12, fill="#52606d"))
        y_cursor += 50
    else:
        parts.append(_svg_text(margin, y_cursor, "Executed workflow (%d nodes, ordered by seq)" % len(exec_nodes), size=12, weight="bold", fill="#2d3748"))
        parts.extend(_svg_legend(margin + 300, y_cursor, [("plan", KIND_COLORS["plan"]), ("llm_call", KIND_COLORS["llm_call"]), ("tool_call", KIND_COLORS["tool_call"]), ("gate_wait", KIND_COLORS["gate_wait"]), ("submit", KIND_COLORS["submit"])]))
        y_cursor += 18
        cols = 8
        box_w = 120
        box_h = 26
        gap_x = 18
        row_h = 40
        pos2: dict[str, tuple[float, float]] = {}
        for idx, node in enumerate(exec_nodes):
            row = idx // cols
            col = idx % cols
            x = margin + col * (box_w + gap_x)
            y = y_cursor + 10 + row * row_h
            pos2[str(node.get("id"))] = (x, y)
        for edge in rep.get("exec_edges") or []:
            if len(edge) < 2 or edge[2] != "parent":
                continue
            src = pos2.get(str(edge[0]))
            dst = pos2.get(str(edge[1]))
            if not src or not dst:
                continue
            x1 = src[0] + box_w / 2
            y1 = src[1] + box_h
            x2 = dst[0] + box_w / 2
            y2 = dst[1]
            parts.append(_svg_line(x1, y1, x2, y2, stroke="#e2e8f0", width=1.0))
        for idx, node in enumerate(exec_nodes):
            row = idx // cols
            col = idx % cols
            x = margin + col * (box_w + gap_x)
            y = y_cursor + 10 + row * row_h
            kind = str(node.get("kind") or "unknown")
            color = KIND_COLORS.get(kind, "#7b8794")
            parts.append(_svg_rect(x, y, box_w, box_h, color, rx=4, opacity=0.92))
            label = str(node.get("label") or "")[:15]
            parts.append(_svg_text(x + 6, y + 17, label, size=10, fill="#ffffff"))
            seq_label = str(node.get("id") or "")
            parts.append(_svg_text(x + 6, y + box_h + 11, seq_label, size=8, fill="#7b8794"))
        exec_rows = (len(exec_nodes) + cols - 1) // cols
        y_cursor += 18 + exec_rows * row_h + 16
    height = int(max(320, y_cursor + 20))
    return _svg_doc(width, height, "".join(parts))


def render_stage_waterfall_svg(report: dict[str, Any]) -> str:
    width = 1120
    margin = 50
    parts = [_svg_text(margin, 28, "Figure 2. Stage waterfall and simulated gate wait share", size=16, weight="bold")]
    parts.append(_svg_text(margin, 47, "Representative run stages use recorded span durations; profile bars use mean per-run durations. Gate waits are simulated (scripted_user), not human waits.", size=10, fill="#52606d"))
    rep = report.get("representative") or {}
    spans = rep.get("stage_spans") or []
    y_cursor = 78
    parts.append(_svg_text(margin, y_cursor, "Representative run: %s" % (rep.get("run_id") or "none"), size=12, weight="bold"))
    y_cursor += 16
    if not spans:
        parts.append(_svg_text(margin, y_cursor + 14, "No closed stage spans recorded.", size=11, fill="#52606d"))
        y_cursor += 40
    else:
        total = sum(float(s.get("duration_ms") or 0) for s in spans)
        bar_x = margin + 130
        bar_w = width - bar_x - margin - 100
        cursor_ms = 0.0
        for span in spans:
            stage = str(span.get("stage") or "unassigned")
            dur = float(span.get("duration_ms") or 0)
            x = bar_x + (cursor_ms / total * bar_w if total else 0)
            w = (dur / total * bar_w) if total else 0
            color = STAGE_COLORS.get(stage, "#7b8794")
            parts.append(_svg_text(margin, y_cursor + 16, stage, size=11))
            parts.append(_svg_rect(x, y_cursor, max(w, 1), 22, color, rx=2))
            if w > 62:
                parts.append(_svg_text(x + w / 2, y_cursor + 15, "%.1fs" % (dur / 1000.0), size=10, fill="#ffffff", anchor="middle"))
            cursor_ms += dur
            y_cursor += 30
        parts.append(_svg_text(bar_x + bar_w, y_cursor + 14, "total %.1fs" % (total / 1000.0), size=10, fill="#52606d", anchor="end"))
        y_cursor += 26
    parts.append(_svg_line(margin, y_cursor, width - margin, y_cursor, stroke="#e4e7eb"))
    y_cursor += 28
    parts.append(_svg_text(margin, y_cursor, "Mean stage duration per tool profile (includes simulated gate wait as a separate segment)", size=12, weight="bold"))
    y_cursor += 22
    profiles = sorted((report.get("summary") or {}).get("by_profile", {}))
    rows_by_profile: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in report.get("rows") or []:
        rows_by_profile[row["profile"]].append(row)
    bar_x = margin + 130
    bar_w = width - bar_x - margin - 130
    max_total = 0.0
    profile_data = []
    for profile in profiles:
        rows = rows_by_profile.get(profile, [])
        n = len(rows) or 1
        stage_means = []
        for row in rows:
            for stage, vals in (row.get("stage_rows") or {}).items():
                stage_means.append((stage, float(vals.get("duration_ms") or 0), row["run_id"]))
        acc: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for stage, dur, run_id in stage_means:
            acc[stage].append((dur, run_id))
        stage_stats = {}
        for stage, pairs in acc.items():
            stage_stats[stage] = (sum(d for d, _ in pairs) / len(pairs), [rid for _, rid in pairs])
        wait_vals = [float(row.get("gate_wait_ms") or 0) for row in rows]
        wait_mean = sum(wait_vals) / n
        total_mean = sum(v[0] for v in stage_stats.values()) + wait_mean
        max_total = max(max_total, total_mean)
        profile_data.append((profile, stage_stats, wait_mean, total_mean, [row["run_id"] for row in rows]))
    if not profile_data or max_total <= 0:
        parts.append(_svg_text(margin, y_cursor + 16, "No duration data available.", size=11, fill="#52606d"))
        y_cursor += 40
    else:
        for idx, (profile, stage_stats, wait_mean, total_mean, run_ids) in enumerate(profile_data):
            y = y_cursor + idx * 46
            parts.append(_svg_text(margin, y + 20, profile, size=12, weight="bold"))
            parts.append(_svg_text(margin, y + 35, "%d runs" % len(run_ids), size=9, fill="#7b8794"))
            x = bar_x
            for stage in sorted(stage_stats, key=_stage_sort_key):
                dur, _ = stage_stats[stage]
                w = dur / max_total * bar_w
                parts.append(_svg_rect(x, y, max(w, 1), 24, STAGE_COLORS.get(stage, "#7b8794"), rx=2))
                if w > 54:
                    parts.append(_svg_text(x + w / 2, y + 16, stage, size=9, fill="#ffffff", anchor="middle"))
                x += w
            w_wait = wait_mean / max_total * bar_w
            if w_wait > 0:
                parts.append(_svg_rect(x, y, max(w_wait, 1.5), 24, "#dd6b20", rx=2))
            label_x = bar_x + bar_w + 8
            parts.append(_svg_text(label_x, y + 16, "%.1fs (wait %.2fs)" % (total_mean / 1000.0, wait_mean / 1000.0), size=10, fill="#52606d"))
        y_cursor += len(profile_data) * 46 + 8
        parts.append(_svg_text(margin, y_cursor + 10, "Traceability: run_ids per stage are in pilot_report.json -> rows[].stage_rows and load.by_stage; bar means aggregate listed runs.", size=9, fill="#7b8794"))
        y_cursor += 26
    return _svg_doc(width, int(max(360, y_cursor + 30)), "".join(parts))


def render_rework_deviation_svg(report: dict[str, Any]) -> str:
    width = 1120
    margin = 50
    summary = report.get("summary") or {}
    parts = [_svg_text(margin, 28, "Figure 3. Rework classification and plan-execution deviation", size=16, weight="bold")]
    parts.append(_svg_text(margin, 47, "Rework reasons are heuristic evidence buckets computed from trace events; deviation thresholds are plan_coverage < 0.8 or depth_ratio > 1.5 or order_violations > 0.", size=10, fill="#52606d"))
    y_cursor = 78
    reasons = summary.get("rework_reason_counts") or {}
    parts.append(_svg_text(margin, y_cursor, "Rework reasons (%d classes, %d events, top-3 coverage %s)" % (summary.get("rework_classes", 0), summary.get("rework_total", 0), summary.get("rework_top3_coverage")), size=12, weight="bold"))
    y_cursor += 18
    reason_events: dict[str, list[str]] = defaultdict(list)
    for event in report.get("rework_events") or []:
        reason_events[str(event.get("reason"))].append(str(event.get("run_id")))
    if not reasons:
        parts.append(_svg_text(margin, y_cursor + 14, "No rework events recorded.", size=11, fill="#52606d"))
        y_cursor += 40
    else:
        max_count = max(reasons.values())
        bar_x = margin + 180
        bar_w = width - bar_x - margin - 150
        for idx, (reason, count) in enumerate(reasons.items()):
            y = y_cursor + idx * 26
            parts.append(_svg_text(margin, y + 15, reason, size=11))
            w = count / max_count * bar_w
            parts.append(_svg_rect(bar_x, y, max(w, 1), 18, "#c53030", rx=2, opacity=0.85))
            run_set = sorted(set(reason_events.get(reason, [])))
            parts.append(_svg_text(bar_x + w + 6, y + 14, "%d events / %d runs" % (count, len(run_set)), size=10, fill="#52606d"))
        y_cursor += len(reasons) * 26 + 14
    parts.append(_svg_line(margin, y_cursor, width - margin, y_cursor, stroke="#e4e7eb"))
    y_cursor += 24
    parts.append(_svg_text(margin, y_cursor, "Plan coverage vs depth ratio per run (points labeled with run suffix; color = profile; hollow = non-pass)", size=12, weight="bold"))
    y_cursor += 20
    deviation = report.get("deviation") or []
    points = [d for d in deviation if d.get("plan_coverage") is not None and d.get("depth_ratio") is not None]
    chart_h = 250
    chart_w = width - 2 * margin
    left = margin + 50
    top = y_cursor + 10
    if points:
        max_y = max(float(d["depth_ratio"]) for d in points) * 1.12 or 1.0
        min_y = 0.0
        for tick in range(5):
            val = min_y + (max_y - min_y) * tick / 4
            y = top + chart_h - (val - min_y) / (max_y - min_y) * chart_h
            parts.append(_svg_line(left, y, left + chart_w, y, stroke="#edf2f7"))
            parts.append(_svg_text(left - 6, y + 4, "%.1f" % val, size=9, fill="#7b8794", anchor="end"))
        for tick in range(6):
            val = tick / 5
            x = left + val * chart_w
            parts.append(_svg_line(x, top, x, top + chart_h, stroke="#edf2f7"))
            parts.append(_svg_text(x, top + chart_h + 16, "%.1f" % val, size=9, fill="#7b8794", anchor="middle"))
        x_thresh = left + 0.8 * chart_w
        parts.append(_svg_line(x_thresh, top, x_thresh, top + chart_h, stroke="#c53030", width=1.2, dash="5 4"))
        parts.append(_svg_text(x_thresh - 4, top + 12, "plan_coverage 0.8", size=9, fill="#c53030", anchor="end"))
        if max_y > 1.5:
            y_thresh = top + chart_h - (1.5 - min_y) / (max_y - min_y) * chart_h
            parts.append(_svg_line(left, y_thresh, left + chart_w, y_thresh, stroke="#c53030", width=1.2, dash="5 4"))
            parts.append(_svg_text(left + 4, y_thresh - 4, "depth_ratio 1.5", size=9, fill="#c53030"))
        for d in points:
            x = left + float(d["plan_coverage"]) * chart_w
            y = top + chart_h - (float(d["depth_ratio"]) - min_y) / (max_y - min_y) * chart_h
            color = PROFILE_COLORS.get(str(d.get("profile")), "#7b8794")
            fill = color if d.get("status") == "pass" else "#ffffff"
            parts.append(_svg_circle(x, y, 5, fill, stroke=color))
            label = str(d.get("run_id"))
            short = label.replace("l1-", "", 1).replace("-pilot-", " ")
            parts.append(_svg_text(x + 7, y - 5, short[:34], size=8, fill="#4a5568"))
        parts.append(_svg_text(left + chart_w / 2, top + chart_h + 34, "plan_coverage (fraction of plan nodes matched in execution)", size=10, fill="#52606d", anchor="middle"))
        parts.append(_svg_text(margin, top + 12, "depth_ratio", size=10, fill="#52606d"))
        y_cursor = top + chart_h + 54
    else:
        parts.append(_svg_text(margin, y_cursor + 16, "No deviation metrics available.", size=11, fill="#52606d"))
        y_cursor += 40
    parts.append(_svg_line(margin, y_cursor, width - margin, y_cursor, stroke="#e4e7eb"))
    y_cursor += 24
    parts.append(_svg_text(margin, y_cursor, "Per-run deviation trajectory: plan coverage and unplanned execution nodes", size=12, weight="bold"))
    y_cursor += 18
    if deviation:
        row_h = 18
        label_w = 250
        bar_x = margin + label_w
        bar_w = width - bar_x - margin - 90
        shown = deviation[:40]
        for idx, d in enumerate(shown):
            y = y_cursor + idx * row_h
            if idx % 2 == 0:
                parts.append(_svg_rect(margin - 4, y - 1, width - 2 * margin + 8, row_h, "#f7fafc", rx=0))
            parts.append(_svg_text(margin, y + 12, str(d.get("run_id"))[:42], size=9))
            cov = float(d.get("plan_coverage") or 0)
            parts.append(_svg_rect(bar_x, y + 1, max(cov * bar_w, 0), 7, "#3182ce", rx=1))
            extra = int(d.get("unplanned_tool_calls") or 0)
            parts.append(_svg_rect(bar_x, y + 9, min(max(extra * 12.0, 0), bar_w - max(cov * bar_w, 0)), 5, "#dd6b20", rx=1))
            parts.append(_svg_text(bar_x + bar_w + 6, y + 11, "cov %.2f | extra %d | dep %.1f | ord %d" % (cov, extra, float(d.get("depth_ratio") or 0), int(d.get("order_violations") or 0)), size=8, fill="#52606d"))
        parts.append(_svg_legend(margin, y_cursor + len(shown) * row_h + 18, [("plan_coverage (blue)", "#3182ce"), ("unplanned calls (orange, 12px each)", "#dd6b20")]))
        y_cursor += len(shown) * row_h + 42
        parts.append(_svg_text(margin, y_cursor, "Only first 40 runs drawn if more exist; complete run-level rows are in pilot_report.json -> deviation.", size=9, fill="#7b8794"))
        y_cursor += 20
    else:
        parts.append(_svg_text(margin, y_cursor + 14, "No runs available.", size=11, fill="#52606d"))
        y_cursor += 30
    return _svg_doc(width, int(max(420, y_cursor + 30)), "".join(parts))


def render_load_svg(report: dict[str, Any]) -> str:
    width = 1120
    margin = 50
    parts = [_svg_text(margin, 28, "Figure 4. Token, TTFT and cache load by stage and request profile", size=16, weight="bold")]
    parts.append(_svg_text(margin, 47, "Means over runs per tool profile (error runs included in stage/request aggregation when recorded; conditional token means are in the report table). All values originate from trace usage fields.", size=10, fill="#52606d"))
    profiles = sorted((report.get("load") or {}).get("by_stage", {}))
    palette = PROFILE_COLORS
    panels = [
        ("Stage: mean total tokens per run", "stage", "mean_total_tokens", "tokens"),
        ("Stage: mean TTFT (ms)", "stage", "mean_ttft_ms", "ms"),
        ("Request: mean cache hit ratio", "request", "mean_cache_hit_ratio", "ratio"),
        ("Request: mean TTFT (ms)", "request", "mean_ttft_ms", "ms"),
    ]
    panel_w = 500
    panel_h = 260
    for p_idx, (title, source_kind, field, value_kind) in enumerate(panels):
        col = p_idx % 2
        row = p_idx // 2
        x0 = margin + col * 540
        y0 = 84 + row * 320
        parts.append(_svg_text(x0, y0, title, size=12, weight="bold"))
        chart_x = x0 + 48
        chart_y = y0 + 22
        chart_w = panel_w - 70
        chart_h = panel_h - 74
        parts.append(_svg_line(chart_x, chart_y + chart_h, chart_x + chart_w, chart_y + chart_h, stroke="#a0aec0"))
        parts.append(_svg_line(chart_x, chart_y, chart_x, chart_y + chart_h, stroke="#a0aec0"))
        source = (report.get("load") or {}).get("by_stage", {}) if source_kind == "stage" else (report.get("load") or {}).get("by_request", {})
        x_field = "stage" if source_kind == "stage" else "request_index"
        categories = []
        for profile in profiles:
            for item in source.get(profile, []):
                cat = item.get(x_field)
                if cat not in categories:
                    categories.append(cat)
        if isinstance(categories[0] if categories else None, str) and categories:
            categories = sorted(categories, key=_stage_sort_key)
        else:
            categories = sorted(categories)
        vals: dict[tuple[str, Any], float] = {}
        for profile in profiles:
            for item in source.get(profile, []):
                v = _num(item.get(field))
                if v is not None:
                    vals[(profile, item.get(x_field))] = v
        if not categories or not vals:
            parts.append(_svg_text(x0 + 70, y0 + 100, "No data for this panel.", size=11, fill="#52606d"))
            continue
        max_val = max(vals.values()) or 1.0
        group_w = chart_w / len(categories)
        bar_w = min(26.0, group_w / (len(profiles) + 1.5))
        for tick in range(5):
            val = max_val * tick / 4
            y = chart_y + chart_h - val / max_val * chart_h
            parts.append(_svg_line(chart_x, y, chart_x + chart_w, y, stroke="#edf2f7"))
            label = "%.2f" % val if value_kind == "ratio" else "%.0f" % val
            parts.append(_svg_text(chart_x - 6, y + 4, label, size=9, fill="#7b8794", anchor="end"))
        for c_idx, cat in enumerate(categories):
            gx = chart_x + c_idx * group_w
            short = str(cat)
            if len(short) > 9 and x_field == "stage":
                short = short[:8]
            parts.append(_svg_text(gx + group_w / 2, chart_y + chart_h + 16, short, size=9, fill="#52606d", anchor="middle"))
            for p_idx2, profile in enumerate(profiles):
                v = vals.get((profile, cat))
                if v is None:
                    continue
                h = v / max_val * chart_h
                bx = gx + (p_idx2 + 0.35) * (group_w / (len(profiles) + 0.8))
                color = palette.get(profile, "#7b8794")
                parts.append(_svg_rect(bx, chart_y + chart_h - h, bar_w, max(h, 0.8), color, rx=1))
        parts.extend(_svg_legend(x0 + 48, y0 + panel_h - 6, [(p, palette.get(p, "#7b8794")) for p in profiles]))
    height = int(84 + 2 * 320 + 20)
    return _svg_doc(width, height, "".join(parts))


def _fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    try:
        return ("%." + str(digits) + "f") % float(value)
    except (TypeError, ValueError):
        return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = ["# L1 pilot report", ""]
    lines.append("Runs pattern: `%s`; total runs: %s." % (report.get("pattern"), summary.get("total_runs")))
    lines.append("")
    lines.append("This report is generated by `code/scripts/pilot_report.py` from recorded runs only. Every aggregate is traceable to the listed run_ids in `pilot_report.json`.")
    lines.append("")
    lines.append("## Status (error and fail kept separate)")
    lines.append("")
    lines.append("| status | runs |")
    lines.append("| --- | ---: |")
    for status, count in (summary.get("by_status") or {}).items():
        lines.append("| %s | %s |" % (status, count))
    lines.append("")
    lines.append("## Tool profile matrix")
    lines.append("")
    lines.append("| profile | runs | pass | fail | error | pass_rate_all | pass_rate_valid | tokens_total | tokens_mean_success | goodput_success_per_1M | steps_mean_success | tool_calls_mean_success | llm_calls_mean_success |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for profile, data in (summary.get("by_profile") or {}).items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            profile, data.get("runs"), data.get("pass"), data.get("fail"), data.get("error"),
            _fmt_num(data.get("pass_rate_overall"), 4), _fmt_num(data.get("pass_rate_valid"), 4),
            data.get("tokens_total"), _fmt_num(data.get("tokens_mean_success"), 1),
            _fmt_num(data.get("goodput_success_per_million_tokens"), 4),
            _fmt_num(data.get("steps_mean_success"), 2), _fmt_num(data.get("tool_calls_mean_success"), 2),
            _fmt_num(data.get("llm_calls_mean_success"), 2)))
    lines.append("")
    lines.append("Definitions: `valid` = status pass/fail (error excluded); conditional token means use status=pass runs only; goodput = pass count per 1M tokens over all runs of that profile.")
    lines.append("")
    lines.append("## Workflow deviation")
    lines.append("")
    dev = summary.get("deviation") or {}
    lines.append("- valid runs: %s" % dev.get("valid_runs"))
    lines.append("- nontrivial diverged runs: %s (%s)" % (dev.get("nontrivial_diverged_runs"), _fmt_num(dev.get("nontrivial_diverged_ratio"), 4)))
    lines.append("- plan_relation counts: %s" % json.dumps(dev.get("plan_relation_counts") or {}, ensure_ascii=False, sort_keys=True))
    lines.append("")
    lines.append("### Per-run deviation")
    lines.append("")
    lines.append("| run_id | profile | seed | status | plan_relation | plan_coverage | depth_ratio | order_violations | unplanned_tool_calls | unmatched_plan_steps | plan_nodes | exec_nodes |")
    lines.append("| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report.get("deviation") or []:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            row.get("run_id"), row.get("profile"), row.get("seed"), row.get("status"), row.get("plan_relation"),
            _fmt_num(row.get("plan_coverage"), 3), _fmt_num(row.get("depth_ratio"), 3), row.get("order_violations"),
            row.get("unplanned_tool_calls"), row.get("unmatched_plan_steps"), row.get("plan_nodes"), row.get("exec_nodes")))
    lines.append("")
    lines.append("## Rework classification (heuristic trace buckets)")
    lines.append("")
    lines.append("Classes: %s; events: %s; top-3 coverage: %s." % (summary.get("rework_classes"), summary.get("rework_total"), _fmt_num(summary.get("rework_top3_coverage"), 4)))
    lines.append("")
    lines.append("| reason | events |")
    lines.append("| --- | ---: |")
    for reason, count in (summary.get("rework_reason_counts") or {}).items():
        lines.append("| %s | %s |" % (reason, count))
    lines.append("")
    lines.append("Event-level evidence (run_id, seq, tool, etc.) is in `pilot_report.json -> rework_events`.")
    lines.append("")
    lines.append("## Tool utilization (from executed tool_call nodes)")
    lines.append("")
    lines.append("| profile | runs | tool_calls | distractor_calls | distractor_ratio | invalid_calls | invalid_ratio | tools_count_mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for profile, data in (summary.get("tool_profile_stats") or {}).items():
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
            profile, data.get("runs"), data.get("tool_calls"), data.get("distractor_tool_calls"),
            _fmt_num(data.get("distractor_call_ratio"), 4), data.get("invalid_tool_calls"),
            _fmt_num(data.get("invalid_call_ratio"), 4), _fmt_num(data.get("tools_count_mean"), 2)))
    lines.append("")
    lines.append("## Simulated gate summary")
    lines.append("")
    gate = summary.get("gate") or {}
    lines.append("- scripted_user runs: %s" % gate.get("scripted_user_runs"))
    lines.append("- runs with nonzero simulated wait: %s" % gate.get("nonzero_wait_runs"))
    lines.append("- mean gate wait: %s ms; total: %s ms" % (_fmt_num(gate.get("gate_wait_ms_mean"), 3), _fmt_num(gate.get("gate_wait_ms_total"), 3)))
    lines.append("- gate_simulated runs: %s (these waits are simulated, not human waits)" % gate.get("gate_simulated_runs"))
    lines.append("")
    lines.append("## Representative run and figures")
    lines.append("")
    rep = report.get("representative") or {}
    lines.append("- representative: `%s` (%s)" % (rep.get("run_id"), rep.get("selection_reason")))
    lines.append("- `fig1_plan_vs_execution.svg`: planned DAG vs executed nodes")
    lines.append("- `fig2_stage_waterfall.svg`: stage duration waterfall and simulated gate wait")
    lines.append("- `fig3_rework_deviation.svg`: rework buckets and per-run deviation")
    lines.append("- `fig4_load_profile.svg`: token, TTFT and cache load by stage/request/profile")
    lines.append("")
    lines.append("## Stage load (mean per run, by profile)")
    lines.append("")
    lines.append("| profile | stage | runs | mean_total_tokens | mean_ttft_ms | mean_duration_ms | cached_share |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for profile, items in (report.get("load") or {}).get("by_stage", {}).items():
        for item in items:
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                profile, item.get("stage"), item.get("n_runs"), _fmt_num(item.get("mean_total_tokens"), 1),
                _fmt_num(item.get("mean_ttft_ms"), 2), _fmt_num(item.get("mean_duration_ms"), 1),
                _fmt_num(item.get("cached_share"), 4)))
    lines.append("")
    lines.append("Full run rows, request rows and per-stage run_ids are in `pilot_report.json`.")
    lines.append("")
    return "\n".join(lines)


def write_outputs(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": output_dir / "pilot_report.json",
        "markdown": output_dir / "pilot_report.md",
        "fig1": output_dir / FIGURE_FILES[0],
        "fig2": output_dir / FIGURE_FILES[1],
        "fig3": output_dir / FIGURE_FILES[2],
        "fig4": output_dir / FIGURE_FILES[3],
    }
    paths["json"].write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    paths["markdown"].write_text(render_markdown(report), encoding="utf-8")
    paths["fig1"].write_text(render_plan_execution_svg(report), encoding="utf-8")
    paths["fig2"].write_text(render_stage_waterfall_svg(report), encoding="utf-8")
    paths["fig3"].write_text(render_rework_deviation_svg(report), encoding="utf-8")
    paths["fig4"].write_text(render_load_svg(report), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--representative", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    runs_root = Path(args.runs_root)
    report = load_report(runs_root, pattern=args.pattern, representative=args.representative)
    output_dir = Path(args.output_dir)
    paths = write_outputs(report, output_dir)
    if args.json:
        print(json.dumps(report.get("summary") or {}, ensure_ascii=False, indent=2))
    else:
        print("wrote %s runs to %s" % (len(report.get("rows") or []), output_dir))
        for key, path in paths.items():
            print("%s: %s" % (key, path))
    return 0 if report.get("rows") else 1


if __name__ == "__main__":
    sys.exit(main())
