"""Print the task DAG stored in plan.json.

plan.json is the model-authored plan track: every entry of "steps" is a node,
and every entry of "edges" (or of a step's "depends_on") is a dependency.
trace.jsonl records what actually ran; this script only reads the plan.

Usage:
    python scripts/show_dag.py runs/<family>/<episode>
    python scripts/show_dag.py runs/<family>/<episode>/plan.json
    python scripts/show_dag.py <plan.json> --format mermaid
    python scripts/show_dag.py <plan.json> --format json

Formats: text (default), mermaid (paste into a GitHub Markdown block), json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_plan(path: Path) -> dict[str, Any]:
    if path.is_dir():
        path = path / "plan.json"
    with path.open("r", encoding="utf-8") as fh:
        plan = json.load(fh)
    plan["_path"] = str(path)
    return plan


def nodes_and_edges(plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    steps = plan.get("steps") or []
    if not isinstance(steps, list) or not steps:
        raise ValueError("plan.json has no steps")

    nodes: list[dict[str, Any]] = []
    for i, step in enumerate(steps):
        node_id = str(step.get("id") or "s%d" % (i + 1))
        nodes.append({
            "id": node_id,
            "tool": str(step.get("tool") or "-"),
            "action": " ".join(str(step.get("action") or "").split()),
            "depends_on": [str(d) for d in (step.get("depends_on") or [])],
        })

    known = {node["id"] for node in nodes}
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(src: str, dst: str) -> None:
        if src in known and dst in known and src != dst and (src, dst) not in seen:
            seen.add((src, dst))
            edges.append((src, dst))

    for node in nodes:
        for dep in node["depends_on"]:
            add(dep, node["id"])
    for edge in plan.get("edges") or []:
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            add(str(edge[0]), str(edge[1]))
    return nodes, edges


def layers(nodes: list[dict[str, Any]], edges: list[tuple[str, str]]) -> dict[str, int]:
    """Longest-path depth of every node (roots are 0)."""
    indegree = {node["id"]: 0 for node in nodes}
    children: dict[str, list[str]] = {node["id"]: [] for node in nodes}
    for src, dst in edges:
        children[src].append(dst)
        indegree[dst] += 1

    depth = {node_id: 0 for node_id in indegree}
    queue = [node_id for node_id, deg in indegree.items() if deg == 0]
    if not queue:
        raise ValueError("plan has a cycle; no root node")
    visited = 0
    while queue:
        current = queue.pop()
        visited += 1
        for child in children[current]:
            depth[child] = max(depth[child], depth[current] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if visited != len(nodes):
        raise ValueError("plan has a cycle")
    return depth


def render_text(plan: dict[str, Any], nodes, edges, depth) -> str:
    plan_id = plan.get("plan_id") or "-"
    task_id = plan.get("task_id") or "-"
    root = Path(plan.get("_path") or "plan.json")
    lines = [
        "plan : %s" % plan_id,
        "task : %s" % task_id,
        "file : %s" % root.name,
        "graph: %d nodes, %d edges, depth %d" % (
            len(nodes), len(edges), max(depth.values()) if depth else 0),
        "",
        "%-6s %-14s %-4s %s" % ("id", "tool", "dep", "action"),
        "%-6s %-14s %-4s %s" % ("-" * 6, "-" * 14, "-" * 4, "-" * 6),
    ]
    for node in nodes:
        lines.append("%-6s %-14s %-4s %s" % (
            node["id"], node["tool"], depth[node["id"]], node["action"][:88]))
    lines.append("")
    lines.append("edges: " + ", ".join("%s -> %s" % edge for edge in edges))
    return "\n".join(lines)


def render_mermaid(plan: dict[str, Any], nodes, edges) -> str:
    def label(node: dict[str, Any]) -> str:
        text = node["action"].replace('"', "'")
        if len(text) > 60:
            text = text[:57] + "..."
        return '%s["%s · %s<br/>%s"]' % (node["id"], node["id"], node["tool"], text)

    lines = ["graph LR"]
    for node in nodes:
        lines.append("  " + label(node))
    for src, dst in edges:
        lines.append("  %s --> %s" % (src, dst))
    return "\n".join(lines)


def render_json(plan: dict[str, Any], nodes, edges, depth) -> str:
    payload = {
        "plan_id": plan.get("plan_id"),
        "task_id": plan.get("task_id"),
        "nodes": [dict(node, depth=depth[node["id"]]) for node in nodes],
        "edges": [{"from": src, "to": dst} for src, dst in edges],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the DAG stored in plan.json")
    parser.add_argument("path", help="plan.json or the run directory that contains it")
    parser.add_argument("--format", choices=("text", "mermaid", "json"), default="text")
    args = parser.parse_args(argv)

    source = Path(args.path)
    if not source.exists():
        print("not found: %s" % source, file=sys.stderr)
        return 2

    plan = load_plan(source)
    nodes, edges = nodes_and_edges(plan)
    depth = layers(nodes, edges)

    if args.format == "mermaid":
        print(render_mermaid(plan, nodes, edges))
    elif args.format == "json":
        print(render_json(plan, nodes, edges, depth))
    else:
        print(render_text(plan, nodes, edges, depth))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
