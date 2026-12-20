"""Shared helpers for human gates (S6.5 operator workflow)."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DECISIONS = ("approve", "reject", "edit")

_GATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_OPERATOR_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")


def validate_gate_id(gate_id: str) -> str:
    if not isinstance(gate_id, str) or not _GATE_ID_RE.match(gate_id):
        raise ValueError("gate_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    return gate_id


def validate_operator_id(operator: str) -> str:
    text = str(operator or "").strip()
    if not _OPERATOR_ID_RE.match(text):
        raise ValueError(
            "operator id must be anonymous ASCII (for example H1) and match "
            "^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$"
        )
    return text


def decision_path(run_dir: str | Path, gate_id: str) -> Path:
    validate_gate_id(gate_id)
    return Path(run_dir).resolve() / "workspace" / "gates" / f"{gate_id}.json"


def write_decision(
    run_dir: str | Path,
    gate_id: str,
    decision: str,
    by: str,
    note: str = "",
    decided_at: str | None = None,
) -> dict[str, Any]:
    """Write an operator decision atomically where GateAdapter waits for it."""
    validate_gate_id(gate_id)
    if decision not in DECISIONS:
        raise ValueError("decision must be one of: approve, reject, edit")
    operator = validate_operator_id(by)
    text = str(note or "").strip()
    if decision in {"reject", "edit"} and not text:
        raise ValueError(f"{decision} requires a non-empty note")
    if len(text) > 2000:
        raise ValueError("note must be at most 2000 characters")
    payload: dict[str, Any] = {
        "gate_id": gate_id,
        "decision": decision,
        "by": operator,
        "note": text,
        "decided_at": decided_at or datetime.now(timezone.utc).isoformat(),
    }
    path = decision_path(run_dir, gate_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return payload


def read_trace_events(trace_path: str | Path) -> list[dict[str, Any]]:
    """Read trace JSONL tolerantly; skip blank, corrupt, or incomplete lines."""
    path = Path(trace_path)
    if not path.is_file():
        return []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(raw, dict):
            events.append(raw)
    return events


def gate_key(event: dict[str, Any]) -> tuple[str, str]:
    step = event.get("step_id")
    if step is None:
        step = event.get("node_id")
    return (str(event.get("gate_id") or ""), str(step))


def gate_requests(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("type") == "human_gate_open"]


def gate_decisions(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("type") == "human_gate_decision"]


def pending_gate_requests(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return gate opens that have no matching human_gate_decision yet."""
    decided = {gate_key(event) for event in gate_decisions(events)}
    seen: set[tuple[str, str]] = set()
    pending: list[dict[str, Any]] = []
    for event in gate_requests(events):
        key = gate_key(event)
        if key in decided or key in seen:
            continue
        seen.add(key)
        pending.append(event)
    return pending


def find_consumed_decision(
    events: list[dict[str, Any]], decided_at: str
) -> dict[str, Any] | None:
    """Find the trace decision event whose decided_at matches the given time."""
    if not decided_at:
        return None
    for event in gate_decisions(events):
        if event.get("decided_at") == decided_at or event.get("gate_decided_at") == decided_at:
            return event
    return None


def review_artifacts(workspace: str | Path) -> list[Path]:
    """Return the standard review files that exist, in review order."""
    base = Path(workspace)
    candidates: list[Path] = [base / "analysis" / "results.json"]
    candidates.extend(sorted((base / "figures").glob("*.svg")))
    candidates.append(base / "report" / "report.md")
    return [path for path in candidates if path.is_file()]
