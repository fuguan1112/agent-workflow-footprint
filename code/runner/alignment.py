"""Approximate alignment between the planner track and the execution trace.

Plan nodes are planner steps; execution nodes are trace tool_call events.  The
execution edge source is parent_id (a sequence chain, not a causal DAG), so the
edge metrics are explicitly approximate.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable


def _canonical_args(value: Any) -> Any:
    """Stable, path-normalized representation used for node matching."""
    if isinstance(value, dict):
        return {str(key): _canonical_args(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_canonical_args(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        while text.startswith("./"):
            text = text[2:]
        return text
    return value


def args_hash(args: Any) -> str:
    raw = json.dumps(_canonical_args(args), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _plan_steps(plan: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not plan:
        return []
    steps = plan.get("steps") or []
    out: list[dict[str, Any]] = []
    for index, step in enumerate(steps):
        if isinstance(step, str):
            out.append({"id": f"s{index + 1}", "action": step, "tool": None, "args": {}})
        elif isinstance(step, dict):
            out.append({
                "id": str(step.get("id") or f"s{index + 1}"),
                "action": str(step.get("action") or ""),
                "tool": step.get("tool"),
                "args": step.get("args") or {},
            })
    return out


def _plan_edges(plan: dict[str, Any] | None) -> set[tuple[str, str]]:
    if not plan:
        return set()
    edges: set[tuple[str, str]] = set()
    for step in _plan_steps(plan):
        for parent in step.get("depends_on") or []:
            edges.add((str(parent), str(step["id"])))
    for edge in plan.get("edges") or []:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            edges.add((str(edge[0]), str(edge[1])))
    return edges


def _exec_nodes(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    for event in events:
        if event.get("type") != "tool_call":
            continue
        nodes.append({
            "node_id": str(event.get("node_id") or ""),
            "tool": event.get("tool"),
            "args": event.get("args") or {},
            "parent_id": event.get("parent_id"),
        })
    return nodes


def _longest_depth(node_ids: list[str], edges: set[tuple[str, str]]) -> int:
    """Longest path length in nodes; cycles are ignored defensively."""
    if not node_ids:
        return 0
    index = {node: i for i, node in enumerate(node_ids)}
    adjacency: dict[str, list[str]] = {node: [] for node in node_ids}
    for src, dst in edges:
        if src in adjacency and dst in index:
            adjacency[src].append(dst)
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def visit(node: str) -> int:
        if node in memo:
            return memo[node]
        if node in visiting:
            return 1
        visiting.add(node)
        best = 1
        for child in adjacency.get(node, []):
            best = max(best, 1 + visit(child))
        visiting.discard(node)
        memo[node] = best
        return best

    return max(visit(node) for node in node_ids)


def _ratio(matched: int, total: int) -> float:
    return round(matched / total, 4) if total else 0.0


def compute_alignment(plan: dict[str, Any] | None, events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return the eval.json.plan_alignment object."""
    events = list(events)
    steps = _plan_steps(plan)
    exec_nodes = _exec_nodes(events)
    if not plan or not steps:
        return {
            "status": "no_plan",
            "nodes": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matched": 0, "plan_only": 0, "exec_only": 0},
            "edges": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matched": 0, "plan_only": 0, "exec_only": 0},
            "order_violations": 0,
            "depth_ratio": 0.0,
            "plan_coverage": 0.0,
            "edge_source": "parent_id",
            "plan_nodes": 0,
            "exec_nodes": len(exec_nodes),
            "planned_tool_steps": 0,
            "matched_tool_steps": 0,
            "unplanned_tool_calls": 0,
            "unmatched_plan_steps": 0,
            "plan_followed": None,
            "plan_relation": "not_applicable",
            "first_divergence_node": None,
            "notes": "no plan.json; alignment not computed",
        }

    plan_ids = [step["id"] for step in steps]
    plan_keys = [(step.get("tool"), args_hash(step.get("args") or {})) if step.get("tool") else None for step in steps]
    exec_ids = [node["node_id"] for node in exec_nodes]
    exec_keys = [(node.get("tool"), args_hash(node.get("args") or {})) for node in exec_nodes]

    plan_to_exec: dict[int, int] = {}
    exec_used: set[int] = set()
    for p_index, key in enumerate(plan_keys):
        if key is None:
            continue
        for e_index, exec_key in enumerate(exec_keys):
            if e_index not in exec_used and exec_key == key:
                plan_to_exec[p_index] = e_index
                exec_used.add(e_index)
                break

    # Fuzzy fallback: same tool and at least one equal identity parameter.
    identity_fields = ("op", "path", "db", "table", "method")
    for p_index, step in enumerate(steps):
        if p_index in plan_to_exec or not step.get("tool"):
            continue
        plan_args = _canonical_args(step.get("args") or {})
        for e_index, node in enumerate(exec_nodes):
            if e_index in exec_used or node.get("tool") != step.get("tool"):
                continue
            exec_args = _canonical_args(node.get("args") or {})
            if not isinstance(plan_args, dict) or not isinstance(exec_args, dict):
                continue
            if any(
                field in plan_args and field in exec_args and plan_args[field] == exec_args[field]
                for field in identity_fields
            ):
                plan_to_exec[p_index] = e_index
                exec_used.add(e_index)
                break

    matched = len(plan_to_exec)
    plan_only = len(steps) - matched
    exec_only = len(exec_nodes) - matched
    node_precision = _ratio(matched, len(exec_nodes))
    node_recall = _ratio(matched, len(steps))
    node_f1 = round(
        2 * node_precision * node_recall / (node_precision + node_recall), 4
    ) if (node_precision + node_recall) else 0.0

    plan_edges = _plan_edges(plan)
    exec_id_index = {node_id: index for index, node_id in enumerate(exec_ids)}
    exec_edges: set[tuple[str, str]] = set()
    for node in exec_nodes:
        parent = node.get("parent_id")
        if parent in exec_id_index and node["node_id"] in exec_id_index:
            exec_edges.add((str(parent), str(node["node_id"])))

    matched_edges: set[tuple[str, str]] = set()
    plan_edge_matched: set[tuple[str, str]] = set()
    plan_id_to_index = {step["id"]: index for index, step in enumerate(steps)}
    for src, dst in plan_edges:
        p_src = plan_id_to_index.get(src)
        p_dst = plan_id_to_index.get(dst)
        if p_src is None or p_dst is None:
            continue
        e_src = plan_to_exec.get(p_src)
        e_dst = plan_to_exec.get(p_dst)
        if e_src is None or e_dst is None:
            continue
        plan_edge_matched.add((src, dst))
        exec_pair = (exec_ids[e_src], exec_ids[e_dst])
        if exec_pair in exec_edges:
            matched_edges.add(exec_pair)

    edge_precision = _ratio(len(matched_edges), len(exec_edges))
    edge_recall = _ratio(len(plan_edge_matched), len(plan_edges))
    edge_f1 = round(
        2 * edge_precision * edge_recall / (edge_precision + edge_recall), 4
    ) if (edge_precision + edge_recall) else 0.0

    order_violations = 0
    for src, dst in plan_edge_matched:
        p_src = plan_id_to_index[src]
        p_dst = plan_id_to_index[dst]
        e_src = plan_to_exec.get(p_src)
        e_dst = plan_to_exec.get(p_dst)
        if e_src is not None and e_dst is not None and e_src > e_dst:
            order_violations += 1

    planned_tool_steps = sum(1 for step in steps if step.get("tool"))
    matched_tool_steps = matched
    unplanned_tool_calls = len(exec_nodes) - matched
    unmatched_plan_steps = planned_tool_steps - matched
    plan_followed = (
        None
        if planned_tool_steps == 0
        else (
            unmatched_plan_steps == 0
            and unplanned_tool_calls == 0
            and order_violations == 0
        )
    )
    plan_relation = "not_applicable" if planned_tool_steps == 0 else ("aligned" if plan_followed else "diverged")

    divergence_indices = [index for index in range(len(exec_nodes)) if index not in exec_used]
    for src, dst in plan_edge_matched:
        e_src = plan_to_exec.get(plan_id_to_index[src])
        e_dst = plan_to_exec.get(plan_id_to_index[dst])
        if e_src is not None and e_dst is not None and e_src > e_dst:
            divergence_indices.append(e_dst)
    first_divergence_node = exec_ids[min(divergence_indices)] if divergence_indices else None

    exec_edges_by_id = {(item[0], item[1]) for item in exec_edges}
    plan_depth = _longest_depth(plan_ids, plan_edges)
    exec_depth = _longest_depth(exec_ids, exec_edges_by_id)
    return {
        "status": "ok",
        "nodes": {
            "precision": node_precision,
            "recall": node_recall,
            "f1": node_f1,
            "matched": matched,
            "plan_only": plan_only,
            "exec_only": exec_only,
        },
        "edges": {
            "precision": edge_precision,
            "recall": edge_recall,
            "f1": edge_f1,
            "matched": len(matched_edges),
            "plan_only": len(plan_edges) - len(plan_edge_matched),
            "exec_only": len(exec_edges) - len(matched_edges),
        },
        "order_violations": order_violations,
        "depth_ratio": round(exec_depth / plan_depth, 4) if plan_depth else 0.0,
        "plan_coverage": _ratio(matched, len(steps)),
        "edge_source": "parent_id",
        "plan_nodes": len(steps),
        "exec_nodes": len(exec_nodes),
        "plan_matched_nodes": matched,
        "planned_tool_steps": planned_tool_steps,
        "matched_tool_steps": matched_tool_steps,
        "unplanned_tool_calls": unplanned_tool_calls,
        "unmatched_plan_steps": unmatched_plan_steps,
        "plan_followed": plan_followed,
        "plan_relation": plan_relation,
        "first_divergence_node": first_divergence_node,
        "notes": "approximate; execution edges come from parent_id and are a sequence chain",
    }


def classify_outcome(task_outcome: str, plan_present: bool, alignment: dict[str, Any]) -> dict[str, Any]:
    """Combine the task result and the descriptive plan relation without changing the main pass."""
    relation = str(alignment.get("plan_relation") or "not_applicable")
    followed = alignment.get("plan_followed")
    if not plan_present or relation == "not_applicable":
        joint_outcome = "no_plan"
    elif task_outcome == "pass":
        joint_outcome = "success_and_followed" if followed is True else "success_but_diverged"
    elif task_outcome == "fail":
        joint_outcome = "failure_and_followed" if followed is True else "failure_and_diverged"
    else:
        joint_outcome = "not_classified"
    return {
        "task_outcome": task_outcome,
        "plan_relation": relation,
        "plan_followed": followed,
        "joint_outcome": joint_outcome,
        "strict_task_and_plan_success": bool(task_outcome == "pass" and followed is True),
    }


def footprint_summary(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Count tool nodes and how many footprint fields were actually measured."""
    tool_events = [event for event in events if event.get("type") == "tool_call"]
    null_counts: dict[str, int] = {}
    below = 0
    covered = 0
    for event in tool_events:
        footprint = event.get("client_footprint") or {}
        if footprint:
            covered += 1
        if footprint.get("below_sampling_resolution"):
            below += 1
        for key in ("cpu_ms", "rss_peak_mb", "system_mem_used_mb", "gpu_mem_peak_mb"):
            if footprint.get(key) is None:
                null_counts[key] = null_counts.get(key, 0) + 1
    return {
        "tool_nodes": len(tool_events),
        "footprint_nodes": covered,
        "null_counts": null_counts,
        "below_sampling_resolution": below,
    }


def failure_summary(events: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        if event.get("type") != "tool_call" or event.get("status") == "ok":
            continue
        origin = str(event.get("failure_origin") or "unknown")
        counts[origin] = counts.get(origin, 0) + 1
    return counts
