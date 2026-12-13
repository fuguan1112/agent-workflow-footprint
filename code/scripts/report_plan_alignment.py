"""Descriptive report of plan/execution alignment across recorded runs.

The alignment numbers do not change a task verdict; this script only aggregates
the recorded plan_alignment blocks so divergence can be attributed and reviewed.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
RUNS_ROOT = CODE_ROOT / "runs"
OUTPUT_DIR = RUNS_ROOT / "analysis"
FAMILIES = {"data-reconciliation", "code-repair", "customer-tickets"}
REASON_ORDER = [
    "extra_tool_calls",
    "skipped_plan_steps",
    "order_violation",
    "plan_shape_missing",
    "unplanned_nodes",
    "other_divergence",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def attribution_reasons(alignment: dict[str, Any]) -> list[str]:
    nodes = alignment.get("nodes") or {}
    edges = alignment.get("edges") or {}
    reasons: list[str] = []
    if int(alignment.get("unplanned_tool_calls") or 0) > 0:
        reasons.append("extra_tool_calls")
    if int(alignment.get("unmatched_plan_steps") or 0) > 0:
        reasons.append("skipped_plan_steps")
    if int(alignment.get("order_violations") or 0) > 0:
        reasons.append("order_violation")
    if int(nodes.get("plan_only") or 0) > 0 or int(edges.get("plan_only") or 0) > 0:
        reasons.append("plan_shape_missing")
    if int(nodes.get("exec_only") or 0) > 0 or int(edges.get("exec_only") or 0) > 0:
        reasons.append("unplanned_nodes")
    if not reasons and str(alignment.get("plan_relation") or "") not in {"", "aligned", "not_applicable"}:
        reasons.append("other_divergence")
    return reasons


def iter_eval_files(runs_root: Path):
    for path in sorted(runs_root.rglob("eval.json")):
        relative = path.relative_to(runs_root)
        if "analysis" in relative.parts:
            continue
        if any(part.startswith("_") for part in relative.parts):
            continue
        yield path


def family_of(path: Path, runs_root: Path) -> str:
    relative = path.relative_to(runs_root)
    if len(relative.parts) >= 3 and relative.parts[0] in FAMILIES:
        return relative.parts[0]
    return "standalone"


def collect_runs(runs_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in iter_eval_files(runs_root):
        try:
            evaluation = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        alignment = evaluation.get("plan_alignment") or {}
        relation = str(alignment.get("plan_relation") or evaluation.get("plan_relation") or "undefined")
        reasons = attribution_reasons(alignment) if relation == "diverged" else []
        rows.append({
            "episode_id": evaluation.get("episode_id") or path.parent.name,
            "family": family_of(path, runs_root),
            "run_dir": str(path.parent.relative_to(runs_root)).replace("\\", "/"),
            "eval_status": evaluation.get("status"),
            "task_outcome": evaluation.get("task_outcome"),
            "plan_relation": relation,
            "joint_outcome": evaluation.get("joint_outcome"),
            "attribution_reasons": reasons,
            "first_divergence_node": alignment.get("first_divergence_node"),
            "plan_coverage": alignment.get("plan_coverage"),
            "depth_ratio": alignment.get("depth_ratio"),
            "unplanned_tool_calls": alignment.get("unplanned_tool_calls"),
            "unmatched_plan_steps": alignment.get("unmatched_plan_steps"),
            "order_violations": alignment.get("order_violations"),
            "nodes_plan_only": (alignment.get("nodes") or {}).get("plan_only"),
            "nodes_exec_only": (alignment.get("nodes") or {}).get("exec_only"),
            "edges_plan_only": (alignment.get("edges") or {}).get("plan_only"),
            "edges_exec_only": (alignment.get("edges") or {}).get("exec_only"),
        })
    return rows


def build_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    relation_counts = Counter(row["plan_relation"] for row in rows)
    joint_counts = Counter(str(row["joint_outcome"] or "undefined") for row in rows)
    reason_counts: Counter[str] = Counter()
    for row in rows:
        reason_counts.update(row["attribution_reasons"])
    first_nodes = Counter(
        str(row["first_divergence_node"]) for row in rows
        if row["plan_relation"] == "diverged" and row["first_divergence_node"]
    )
    by_family: dict[str, dict[str, Any]] = {}
    for family, family_rows in _group(rows, "family").items():
        div = [row for row in family_rows if row["plan_relation"] == "diverged"]
        family_reasons: Counter[str] = Counter()
        for row in div:
            family_reasons.update(row["attribution_reasons"])
        by_family[family] = {
            "runs": len(family_rows),
            "task_pass": sum(1 for row in family_rows if row["task_outcome"] == "pass"),
            "task_fail": sum(1 for row in family_rows if row["task_outcome"] == "fail"),
            "aligned": sum(1 for row in family_rows if row["plan_relation"] == "aligned"),
            "diverged": len(div),
            "not_applicable": sum(1 for row in family_rows if row["plan_relation"] == "not_applicable"),
            "reason_counts": dict(family_reasons.most_common()),
        }
    return {
        "generated_at": utc_now(),
        "runs_root": str(RUNS_ROOT),
        "runs": rows,
        "summary": {
            "runs": len(rows),
            "plan_relation": dict(relation_counts.most_common()),
            "joint_outcome": dict(joint_counts.most_common()),
            "attribution_reason_counts": dict(reason_counts.most_common()),
            "first_divergence_nodes": dict(first_nodes.most_common(15)),
            "by_family": by_family,
        },
    }


def _group(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "undefined")].append(row)
    return grouped


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Plan alignment report",
        "",
        "Generated: " + report["generated_at"],
        "",
        "Runs: " + str(summary["runs"]),
        "",
        "Plan relation: " + ", ".join(f"{key}={value}" for key, value in summary["plan_relation"].items()),
        "",
        "Joint outcome: " + ", ".join(f"{key}={value}" for key, value in summary["joint_outcome"].items()),
        "",
        "## Attribution reasons (diverged runs only)",
        "",
        "| reason | runs |",
        "|---|---:|",
    ]
    for reason in REASON_ORDER:
        if summary["attribution_reason_counts"].get(reason):
            lines.append(f"| {reason} | {summary['attribution_reason_counts'][reason]} |")
    lines += [
        "",
        "## By family",
        "",
        "| family | runs | task pass | task fail | aligned | diverged | not_applicable | top reasons |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for family, item in sorted(summary["by_family"].items()):
        top = ", ".join(f"{key}={value}" for key, value in list(item["reason_counts"].items())[:4])
        lines.append(
            f"| {family} | {item['runs']} | {item['task_pass']} | {item['task_fail']} | "
            f"{item['aligned']} | {item['diverged']} | {item['not_applicable']} | {top} |"
        )
    lines += [
        "",
        "## Diverged runs",
        "",
        "| episode | family | joint outcome | reasons | first divergence | extra calls | skipped steps | order | coverage |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in report["runs"]:
        if row["plan_relation"] != "diverged":
            continue
        lines.append(
            f"| {row['episode_id']} | {row['family']} | {row['joint_outcome']} | "
            f"{', '.join(row['attribution_reasons'])} | {row['first_divergence_node']} | "
            f"{row['unplanned_tool_calls']} | {row['unmatched_plan_steps']} | "
            f"{row['order_violations']} | {row['plan_coverage']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    rows = collect_runs(args.runs_root)
    if not rows:
        print(f"no eval.json found under {args.runs_root}")
        return 1
    report = build_report(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "plan_alignment.json"
    md_path = args.out_dir / "plan_alignment.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
