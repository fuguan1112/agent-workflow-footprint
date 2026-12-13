"""Run-level metric aggregation shared by the orchestrator and reports."""

from __future__ import annotations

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
