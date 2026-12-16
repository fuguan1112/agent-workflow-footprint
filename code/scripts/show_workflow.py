"""Print the actual execution workflow derived from trace.jsonl.

workflow.json is used when present; otherwise it is rebuilt from trace.jsonl
(and plan.json / eval.json / run_meta.json when available).

Usage:
    python scripts/show_workflow.py runs/<episode>
    python scripts/show_workflow.py runs/<episode>/workflow.json --format mermaid
    python scripts/show_workflow.py runs/<episode> --format json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.workflow import build_workflow  # noqa: E402


def load_workflow(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    cached = path / "workflow.json"
    if cached.exists():
        try:
            return json.loads(cached.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    if not (path / "trace.jsonl").exists():
        raise FileNotFoundError(f"{path} 既没有 workflow.json 也没有 trace.jsonl")
    return build_workflow(path)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _node_label(node: dict[str, Any]) -> str:
    parts = [str(node.get("id")), str(node.get("kind"))]
    if node.get("tool"):
        parts.append(str(node["tool"]))
    if node.get("stage"):
        parts.append(f"阶段={node['stage']}")
    if node.get("wait_ms") is not None:
        parts.append(f"等待={_fmt(node.get('wait_ms'))}ms")
    elif node.get("duration_ms") is not None:
        parts.append(f"{_fmt(node.get('duration_ms'))}ms")
    if node.get("gate_decision"):
        parts.append(f"门={node['gate_decision']}")
    return " · ".join(parts)


def render_text(workflow: dict[str, Any]) -> str:
    summary = workflow.get("summary") or {}
    derived = workflow.get("derived") or {}
    lines = [
        f"工作流：{summary.get('episode_id')}  任务={summary.get('task_id')}",
        (
            f"状态={summary.get('status')} 评估={summary.get('eval_status')} "
            f"分数={summary.get('score')} 计划关系={summary.get('plan_relation')} "
            f"联合结果={summary.get('joint_outcome')}"
        ),
        (
            f"节点={summary.get('node_count')} 边={summary.get('edge_count')} "
            f"深度={_fmt(derived.get('depth'), 0)} 宽度={_fmt(derived.get('max_width'), 0)} "
            f"有环={derived.get('has_cycle')} "
            f"关键路径={_fmt((derived.get('critical_path') or {}).get('duration_ms'))}ms "
            f"等待={_fmt(derived.get('gate_wait_ms_total'))}ms "
            f"等待占比={_fmt(derived.get('gate_wait_ratio'))}"
        ),
        (
            f"步数={summary.get('steps')} 工具调用={summary.get('tool_calls')} "
            f"LLM 调用={summary.get('llm_calls')} tokens={summary.get('tokens')} "
            f"tokens（计划={summary.get('plan_tokens')}，执行={summary.get('exec_tokens')}）"
        ),
        "",
        "节点",
        f"{'序号':>4}  {'类型':<10} {'节点':<8} {'阶段':<12} {'工具/模型':<24} {'状态':<10} {'耗时ms':>10} {'tokens':>9} {'等待ms':>10}",
    ]
    for node in workflow.get("nodes") or []:
        tool_or_model = node.get("tool") or node.get("model") or "-"
        tokens = node.get("total_tokens")
        lines.append(
            f"{_fmt(node.get('seq'), 0):>4}  {str(node.get('kind')):<10} "
            f"{str(node.get('id')):<8} {str(node.get('stage') or '-'):<12} "
            f"{str(tool_or_model):<24} {str(node.get('status') or '-'):<10} "
            f"{_fmt(node.get('duration_ms')):>10} {_fmt(tokens, 0):>9} "
            f"{_fmt(node.get('wait_ms')):>10}"
        )
    lines.extend(["", "边"])
    for edge in workflow.get("edges") or []:
        lines.append(f"{edge.get('from')} --{edge.get('type')}--> {edge.get('to')}")
    plan = workflow.get("plan") or {}
    if plan.get("present"):
        lines.extend(["", f"计划（{plan.get('step_count')} 步，来源={plan.get('source')}）"])
        for step in plan.get("steps") or []:
            lines.append(
                f"  {step.get('id')}: {step.get('action')} "
                f"[tool={step.get('tool')}, depends_on={step.get('depends_on')}]"
            )
    stages = derived.get("stage_spans") or []
    if stages:
        lines.extend(["", "阶段"])
        for span in stages:
            lines.append(
                f"  {span.get('stage')}: {_fmt(span.get('duration_ms'))}ms "
                f"序号={span.get('start_seq')}..{span.get('end_seq')} 状态={span.get('status')}"
            )
    warnings = workflow.get("warnings") or []
    if warnings:
        lines.extend(["", "警告"] + [f"  {warning}" for warning in warnings])
    return "\n".join(lines)


def _mermaid_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace('"', "&quot;")
        .replace("<", "&lt;").replace(">", "&gt;").replace("|", "&#124;")
        .replace("\n", " ")
    )


def render_mermaid(workflow: dict[str, Any]) -> str:
    nodes = workflow.get("nodes") or []
    alias: dict[str, str] = {}
    lines = ["flowchart TD"]
    for index, node in enumerate(nodes):
        node_id = str(node.get("id"))
        key = f"w{index}"
        alias[node_id] = key
        label = _mermaid_escape(_node_label(node))
        lines.append(f'  {key}["{label}"]')
    for edge in workflow.get("edges") or []:
        src = alias.get(str(edge.get("from")))
        dst = alias.get(str(edge.get("to")))
        if not src or not dst:
            continue
        edge_type = str(edge.get("type") or "")
        if edge_type == "parent":
            lines.append(f"  {src} --> {dst}")
        else:
            lines.append(f"  {src} -->|{_mermaid_escape(edge_type)}| {dst}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="run directory or workflow.json")
    parser.add_argument("--format", choices=("text", "mermaid", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        workflow = load_workflow(Path(args.path))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        print(json.dumps(workflow, ensure_ascii=False, indent=2))
    elif args.format == "mermaid":
        print(render_mermaid(workflow))
    else:
        print(render_text(workflow))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
