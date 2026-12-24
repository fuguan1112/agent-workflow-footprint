"""Collect S6.5 human-gate runs into runs/analysis/human_gate_log.json.

Scans top-level run directories with gate_mode=human, pairs trace
human_gate_open / human_gate_decision events (including note, by, wait time,
and rework after a reject), and writes a compact run-level plus summary JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.human_gate import (
    DECISIONS,
    gate_key,
    read_trace_events,
)
from runner.user_simulator import summarize_gate_events

SCHEMA_VERSION = "human_gate_log.v1"
RUN_ID_RE = re.compile(
    r"^(?P<task>l1-.+?)-s65-(?P<approver>[A-Za-z0-9][A-Za-z0-9._-]{0,31})-(?P<trial>\d+)$"
)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int_or_none(value: Any) -> int | None:
    number = _num(value)
    return int(number) if number is not None else None


def _first(value: Any, fallback: Any) -> Any:
    return value if value is not None else fallback


def _event_tokens(event: dict[str, Any]) -> float:
    total = _num(event.get("total_tokens"))
    if total is not None:
        return total
    return (_num(event.get("prompt_tokens")) or 0.0) + (_num(event.get("completion_tokens")) or 0.0)


def _approver_from_name(run_id: str) -> tuple[str | None, str | None, str | None]:
    match = RUN_ID_RE.match(run_id)
    if match is None:
        return None, None, None
    return match.group("approver"), match.group("task"), match.group("trial")


def _run_gate_entries(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    decision_indices = [i for i, event in enumerate(events) if event.get("type") == "human_gate_decision"]
    decision_index_iter = iter(decision_indices)
    for position, event in enumerate(events):
        kind = event.get("type")
        if kind == "human_gate_open":
            key = gate_key(event)
            entry: dict[str, Any] = {
                "gate_id": event.get("gate_id"),
                "step_id": event.get("step_id"),
                "request_index": None,
                "decision": None,
                "by": None,
                "note": None,
                "decided_at": None,
                "wait_ms": None,
                "timed_out": None,
                "gate_reject_reason": None,
                "revision_count_after_reject": None,
                "gate_source": None,
                "gate_simulated": False,
                "reason": event.get("reason"),
                "timeout_s": event.get("timeout_s"),
                "open_ts": event.get("ts"),
                "decision_ts": None,
            }
            entry["_decision_index"] = None
            entries.append(entry)
            by_key[key] = entry
            continue
        if kind != "human_gate_decision":
            continue
        decision_index = next(decision_index_iter, position)
        key = gate_key(event)
        existing = by_key.get(key)
        if existing is None:
            existing = {
                "gate_id": event.get("gate_id"),
                "step_id": event.get("step_id"),
                "request_index": None,
                "decision": None,
                "by": None,
                "note": None,
                "decided_at": None,
                "wait_ms": None,
                "timed_out": None,
                "gate_reject_reason": None,
                "revision_count_after_reject": None,
                "gate_source": None,
                "gate_simulated": False,
                "reason": None,
                "timeout_s": None,
                "open_ts": None,
                "decision_ts": None,
            }
            entries.append(existing)
            by_key[key] = existing
        existing["request_index"] = event.get("request_index")
        existing["decision"] = event.get("decision")
        existing["by"] = _first(event.get("by"), event.get("gate_decided_by"))
        existing["note"] = _first(event.get("note"), event.get("gate_note"))
        existing["decided_at"] = _first(event.get("decided_at"), event.get("gate_decided_at"))
        existing["wait_ms"] = event.get("wait_ms")
        existing["timed_out"] = event.get("timed_out")
        existing["gate_reject_reason"] = event.get("gate_reject_reason")
        existing["revision_count_after_reject"] = event.get("revision_count_after_reject")
        existing["gate_source"] = event.get("gate_source")
        existing["gate_simulated"] = bool(event.get("gate_simulated", False))
        existing["decision_ts"] = event.get("ts")
        existing["_decision_index"] = decision_index
    return entries


def _attach_rework(events: list[dict[str, Any]], entries: list[dict[str, Any]]) -> None:
    for entry in entries:
        index = entry.pop("_decision_index", None)
        decision = entry.get("decision")
        if decision not in {"reject", "edit"} or not isinstance(index, int):
            continue
        next_open = None
        for j in range(index + 1, len(events)):
            if events[j].get("type") == "human_gate_open":
                next_open = j
                break
        end = next_open if next_open is not None else len(events)
        window = events[index + 1:end]
        llm_events = [event for event in window if event.get("type") == "llm_call"]
        tool_calls = sum(1 for event in window if event.get("type") == "tool_call")
        tokens = sum(_event_tokens(event) for event in llm_events)
        episode_end = any(event.get("type") == "episode_end" for event in events[index + 1:])
        if next_open is not None:
            end_reason = "next_gate_open"
        elif episode_end:
            end_reason = "episode_end"
        else:
            end_reason = "trace_end"
        window_info = {
            "llm_calls": len(llm_events),
            "tool_calls": tool_calls,
            "tokens": int(tokens),
            "end_reason": end_reason,
            "window_complete": next_open is not None or episode_end,
        }
        entry["rework_after_decision"] = window_info
        if decision == "reject":
            entry["rework_after_reject"] = window_info
        elif decision == "edit":
            entry["rework_after_edit"] = window_info


def collect_run(run_dir: Path) -> dict[str, Any] | None:
    meta = _read_json(run_dir / "run_meta.json") or {}
    eval_data = _read_json(run_dir / "eval.json") or {}
    trace_path = run_dir / "trace.jsonl"
    trace_present = trace_path.is_file()
    events = read_trace_events(trace_path) if trace_present else []
    mode = meta.get("gate_mode") or eval_data.get("gate_mode")
    if not mode:
        for event in events:
            if event.get("type") == "human_gate_open":
                mode = event.get("gate_mode")
                break
    if mode != "human":
        return None
    approver, parsed_task, trial = _approver_from_name(run_dir.name)
    if approver is None:
        # Only S6.5 human-gate runs (l1-<task>-s65-<approver>-<trial>) count as
        # calibration samples; older human-mode scripted/smoke runs must not
        # contaminate the human baseline.
        return None
    entries = _run_gate_entries(events)
    _attach_rework(events, entries)
    for entry in entries:
        if not approver and entry.get("by"):
            approver = str(entry.get("by"))
            break
    if not approver:
        for event in events:
            if event.get("type") == "human_gate_decision":
                by = event.get("by") or event.get("gate_decided_by")
                if by:
                    approver = str(by)
                    break
    task_id = meta.get("task_id") or eval_data.get("task_id") or parsed_task
    decisions = [entry for entry in entries if entry.get("decision") is not None]
    rejects = [entry for entry in decisions if entry.get("decision") == "reject"]
    timed_out = [entry for entry in decisions if entry.get("timed_out") is True]
    open_without_decision = sum(1 for entry in entries if entry.get("decision") is None)
    waits = [_num(entry.get("wait_ms")) for entry in decisions]
    wait_values = [wait for wait in waits if wait is not None]
    gate_wait = _num(meta.get("gate_wait_ms"))
    if gate_wait is None:
        gate_wait = _num(eval_data.get("gate_wait_ms"))
    if gate_wait is None and wait_values:
        gate_wait = sum(wait_values)
    rejection_count = _int_or_none(_first(meta.get("rejection_count"), eval_data.get("rejection_count")))
    if rejection_count is None:
        rejection_count = len(rejects)
    issues: list[str] = []
    if not (run_dir / "eval.json").is_file():
        issues.append("missing_eval")
    if not (run_dir / "run_meta.json").is_file():
        issues.append("missing_run_meta")
    if not trace_present:
        issues.append("missing_trace")
    if not entries:
        issues.append("no_gate_events")
    if open_without_decision:
        issues.append(f"open_without_decision:{open_without_decision}")
    if timed_out:
        issues.append(f"timed_out_gates:{len(timed_out)}")
    gate_summary = summarize_gate_events(events) if trace_present and events else {}
    rework_tokens = _first(
        gate_summary.get("rework_tokens"),
        _first(meta.get("rework_tokens"), eval_data.get("rework_tokens")),
    )
    rework_llm_calls = _first(
        gate_summary.get("rework_llm_calls"),
        _first(meta.get("rework_llm_calls"), eval_data.get("rework_llm_calls")),
    )
    rework_tool_calls = _first(
        gate_summary.get("rework_tool_calls"),
        _first(meta.get("rework_tool_calls"), eval_data.get("rework_tool_calls")),
    )
    return {
        "run_id": run_dir.name,
        "task_id": task_id,
        "trial": trial,
        "approver": approver,
        "gate_mode": "human",
        "gate_simulated": False,
        "status": _first(eval_data.get("status"), meta.get("status")),
        "score": _first(eval_data.get("score"), meta.get("score")),
        "model": meta.get("model"),
        "agent": meta.get("agent"),
        "tool_profile": meta.get("tool_profile"),
        "steps": meta.get("steps"),
        "tool_calls": meta.get("tool_calls"),
        "llm_calls": meta.get("llm_calls"),
        "tokens": meta.get("tokens"),
        "gates": entries,
        "gate_requests": len(entries),
        "gate_decisions": len(decisions),
        "rejection_count": rejection_count,
        "gate_wait_ms_total": int(gate_wait) if gate_wait is not None else None,
        "rework_tokens": rework_tokens,
        "rework_llm_calls": rework_llm_calls,
        "rework_tool_calls": rework_tool_calls,
        "timed_out_gates": len(timed_out),
        "open_without_decision": open_without_decision,
        "run_meta_present": (run_dir / "run_meta.json").is_file(),
        "eval_present": (run_dir / "eval.json").is_file(),
        "trace_present": trace_present,
        "issues": issues,
    }


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    decision_counts: Counter[str] = Counter()
    by_approver: dict[str, dict[str, Any]] = {}
    by_task: dict[str, dict[str, Any]] = {}
    wait_values: list[float] = []
    all_issues: list[str] = []
    total_gates = 0
    total_decided = 0
    total_rejects = 0
    total_timed_out = 0
    total_opens_without_decision = 0
    for record in records:
        run_id = str(record.get("run_id"))
        raw_entries = record.get("gates")
        entries: list[dict[str, Any]] = raw_entries if isinstance(raw_entries, list) else []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            total_gates += 1
            decision = entry.get("decision")
            if entry.get("timed_out") is True:
                total_timed_out += 1
            if entry.get("decision") is None:
                total_opens_without_decision += 1
            if decision in DECISIONS:
                total_decided += 1
                decision_counts[str(decision)] += 1
                if decision == "reject":
                    total_rejects += 1
                wait = _num(entry.get("wait_ms"))
                if wait is not None:
                    wait_values.append(wait)
        approver_key = str(record.get("approver") or "unassigned")
        task_key = str(record.get("task_id") or "unknown")
        for bucket_name, key in (("by_approver", approver_key), ("by_task", task_key)):
            source = by_approver if bucket_name == "by_approver" else by_task
            bucket = source.setdefault(
                key,
                {
                    "runs": 0,
                    "gates": 0,
                    "decisions": 0,
                    "approve": 0,
                    "reject": 0,
                    "edit": 0,
                    "timed_out": 0,
                    "reject_rate": None,
                },
            )
            bucket["runs"] += 1
            run_entries = [e for e in entries if isinstance(e, dict)]
            bucket["gates"] += len(run_entries)
            for entry in run_entries:
                if entry.get("decision") in DECISIONS:
                    bucket["decisions"] += 1
                    bucket[str(entry["decision"])] += 1
                if entry.get("timed_out") is True:
                    bucket["timed_out"] += 1
        for issue in record.get("issues") or []:
            all_issues.append(f"{run_id}:{issue}")
    for bucket in list(by_approver.values()) + list(by_task.values()):
        bucket["reject_rate"] = (
            bucket["reject"] / bucket["decisions"] if bucket["decisions"] else None
        )
    reject_rate = total_rejects / total_decided if total_decided else None
    return {
        "runs": len(records),
        "gates": total_gates,
        "decisions": total_decided,
        "decision_counts": {
            "approve": decision_counts.get("approve", 0),
            "reject": decision_counts.get("reject", 0),
            "edit": decision_counts.get("edit", 0),
        },
        "reject_rate": reject_rate,
        "timed_out_gates": total_timed_out,
        "open_without_decision": total_opens_without_decision,
        "mean_wait_ms": (sum(wait_values) / len(wait_values)) if wait_values else None,
        "max_wait_ms": max(wait_values) if wait_values else None,
        "by_approver": by_approver,
        "by_task": by_task,
        "complete": bool(records) and not all_issues,
        "issues": all_issues,
    }


def collect_runs(runs_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not runs_root.is_dir():
        return records
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if run_dir.name.startswith("_") or run_dir.name == "analysis":
            continue
        if not (run_dir / "trace.jsonl").is_file() and not (run_dir / "eval.json").is_file():
            continue
        record = collect_run(run_dir)
        if record is not None:
            records.append(record)
    return records


def build_log(runs_root: Path) -> dict[str, Any]:
    records = collect_runs(runs_root)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_root": str(runs_root),
        "runs": records,
        "summary": _summarize(records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default=str(CODE_ROOT / "runs"))
    parser.add_argument("--out", default=str(CODE_ROOT / "runs" / "analysis" / "human_gate_log.json"))
    args = parser.parse_args(argv)
    runs_root = Path(args.runs_root).resolve()
    out_path = Path(args.out).resolve()
    log = build_log(runs_root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = log["summary"]
    print(
        f"wrote {out_path} (runs={summary['runs']}, gates={summary['gates']}, "
        f"decisions={summary['decisions']}, reject_rate={summary['reject_rate']}, "
        f"complete={summary['complete']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
