"""Run-level metric aggregation shared by the orchestrator and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def network_rtt_stats(events: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    """Aggregate remote HTTP round-trip times from tool_call trace events.

    Only calls marked remote_tool contribute. Every HTTP attempt that recorded
    network_rtt_ms is counted, not just the last retry, so a run-level p50/p90
    reflects the actual network exchange.
    """

    values: list[float] = []
    for event in events:
        if event.get("type") != "tool_call" or event.get("remote_tool") is not True:
            continue
        attempts = event.get("http_attempts") or []
        found = False
        for attempt in attempts:
            value = attempt.get("network_rtt_ms") if isinstance(attempt, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
                found = True
        if found:
            continue
        value = event.get("network_rtt_ms")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    if not values:
        return None
    return {
        "count": len(values),
        "min": round(min(values), 3),
        "p50": round(_percentile(values, 0.50), 3),
        "p90": round(_percentile(values, 0.90), 3),
        "max": round(max(values), 3),
        "source": "remote_http_attempts",
    }


def _timestamp_ms(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000.0
    except ValueError:
        return None


def stage_summary(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Pair stage_start and stage_end trace events into per-stage records.

    Stage marks are optional in a task, so an episode with no stage events
    returns ``{"count": 0, "stages": []}`` rather than an error.  Pairing is
    LIFO per stage name: a stage may be opened and closed more than once, and
    a run may legitimately end with a stage still open when a budget stops it.
    """

    open_stages: dict[str, list[dict[str, Any]]] = {}
    stages: list[dict[str, Any]] = []
    unmatched_ends: list[dict[str, Any]] = []
    started = 0
    ended = 0
    for event in events:
        event_type = event.get("type")
        if event_type not in {"stage_start", "stage_end"}:
            continue
        stage = str(event.get("stage") or "")
        if not stage:
            continue
        if event_type == "stage_start":
            started += 1
            open_stages.setdefault(stage, []).append({
                "stage": stage,
                "start_seq": event.get("seq"),
                "start_step": event.get("step_id"),
                "start_ts": event.get("ts"),
                "note": event.get("note"),
            })
            continue
        ended += 1
        stack = open_stages.get(stage) or []
        if not stack:
            unmatched_ends.append({
                "stage": stage,
                "end_seq": event.get("seq"),
                "end_step": event.get("step_id"),
            })
            continue
        record = stack.pop()
        duration = event.get("stage_duration_ms")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool):
            start_ms = _timestamp_ms(record.get("start_ts"))
            end_ms = _timestamp_ms(event.get("ts"))
            duration = (
                round(end_ms - start_ms, 3)
                if start_ms is not None and end_ms is not None else None
            )
        record.update({
            "end_seq": event.get("seq"),
            "end_step": event.get("step_id"),
            "end_ts": event.get("ts"),
            "duration_ms": round(float(duration), 3) if isinstance(duration, (int, float)) else None,
            "closed": True,
        })
        stages.append(record)

    for stack in open_stages.values():
        for record in stack:
            record["closed"] = False
            record["duration_ms"] = None
            stages.append(record)

    closed = [item["duration_ms"] for item in stages if item.get("duration_ms") is not None]
    return {
        "count": len(stages),
        "starts": started,
        "ends": ended,
        "open": sum(1 for item in stages if not item.get("closed")),
        "total_ms": round(sum(closed), 3) if closed else None,
        "stages": stages,
        "unmatched_ends": unmatched_ends,
    }
