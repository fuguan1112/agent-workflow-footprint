"""Cross-tier x cross-family Plan-vs-Execution divergence and two-layer rework matrix."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

RUNS_ROOT = CODE_ROOT / "runs"
OUT_DIR = RUNS_ROOT / "analysis"

_COHORT_ORDER = [
    ("L0-base", "L0 受控底座 (DeepSeek)"),
    ("L1-guided-flash", "L1 Guided (deepseek-flash)"),
    ("L1-guided-v4pro", "L1 Guided (DeepSeek-V4-Pro)"),
    ("L1-guided-qwen35flash", "L1 Guided (Qwen3.5-Flash)"),
    ("L1-guided-kimi32flash", "L1 Guided (Kimi-K3.2-Flash)"),
    ("L1-guided-qwen7b", "L1 Guided (Qwen2.5-7B vLLM)"),
    ("L1-guided-qwen14b", "L1 Guided (Qwen2.5-14B-AWQ vLLM)"),
    ("L1-guided-qwen3_30b", "L1 Guided (Qwen3-30B-A3B vLLM)"),
    ("L1-blind-deepseek", "L1 Blind (deepseek-flash)"),
    ("L1-blind-qwen35flash", "L1 Blind (Qwen3.5-Flash)"),
    ("L1-blind-kimi32flash", "L1 Blind (Kimi-K3.2-Flash)"),
    ("L1-pool20-all", "L1 Pool20 (3 家族)"),
    ("L1-pool40-all", "L1 Pool40 (3 家族)"),
    ("L2-deepseek", "L2 异构长程 (deepseek-flash)"),
    ("L2-kimi32flash", "L2 异构长程 (Kimi-K3.2-Flash)"),
    ("L2-qwen35flash", "L2 异构长程 (Qwen3.5-Flash)"),
    ("L2-qwen14b", "L2 异构长程 (Qwen2.5-14B-AWQ vLLM)"),
]


def classify_run_id(run_id: str) -> str | None:
    if run_id.startswith("_") or "scripted" in run_id or "-s65-" in run_id:
        return None
    if re.match(r"^(code-repair|customer-tickets|data-reconciliation|dr)-\d+-deepseek-\d+$", run_id) or run_id.startswith(
        "customer-tickets-004-remote-tunnel-deepseek"
    ):
        return "L0-base"
    if re.match(r"^l1-[a-z0-9-]+-pilot-s[01]-oracle$", run_id):
        return "L1-guided-flash"
    if re.match(r"^l1-[a-z0-9-]+-modelcmp-(v4pro|qwen35flash|kimi32flash|qwen7b|qwen14b|qwen3_30b)-s[01]-oracle$", run_id):
        arm = run_id.split("-modelcmp-")[1].split("-s")[0]
        return f"L1-guided-{arm}"
    if re.match(r"^l1-[a-z0-9-]+-blind-s[01]-oracle$", run_id):
        return "L1-blind-deepseek"
    if re.match(r"^l1-[a-z0-9-]+-blind-(qwen35flash|kimi32flash)-s[01]-oracle$", run_id):
        arm = run_id.split("-blind-")[1].split("-s")[0]
        return f"L1-blind-{arm}"
    if re.match(r"^l1-[a-z0-9-]+-pilot-s[01]-pool20$", run_id) or re.match(
        r"^l1-[a-z0-9-]+-modelcmp-(qwen35flash|kimi32flash)-s[01]-pool20$", run_id
    ):
        return "L1-pool20-all"
    if re.match(r"^l1-[a-z0-9-]+-modelcmp-(flash|qwen35flash|kimi32flash)-s[01]-pool40$", run_id):
        return "L1-pool40-all"
    if re.match(r"^l2-[a-z0-9-]+-(deepseek|kimi32flash|qwen35flash|qwen14b)-s[01]-oracle$", run_id):
        for arm in ("deepseek", "kimi32flash", "qwen35flash", "qwen14b"):
            if f"-{arm}-s" in run_id:
                return f"L2-{arm}"
    return None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 3) if vals else None


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def summarize_cohort(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    status_counts = Counter(str(r.get("status") or "unknown") for r in rows)
    joint_counts = Counter(str(r.get("joint_outcome") or "unknown") for r in rows)
    rel_counts = Counter(str(r.get("plan_relation") or "unknown") for r in rows)
    applicable = [r for r in rows if r.get("plan_relation") in {"aligned", "diverged"}]
    diverged = [r for r in applicable if r.get("plan_relation") == "diverged"]

    div_nodes = Counter(str(r["first_divergence_node"]) for r in diverged if r.get("first_divergence_node"))
    reason_counts: Counter[str] = Counter()
    for r in rows:
        for k, v in (r.get("rework_reasons") or {}).items():
            reason_counts[str(k)] += int(v or 0)

    cov = [float(r["plan_coverage"]) for r in applicable if r.get("plan_coverage") is not None]
    ov = [float(r["order_violations"]) for r in applicable if r.get("order_violations") is not None]
    dr = [float(r["depth_ratio"]) for r in applicable if r.get("depth_ratio") is not None]
    exec_rw = [float(r.get("rework_exec") or 0) for r in rows]
    inter_rw = [float(r.get("rework_inter") or 0) for r in rows]
    toks = [float(r["tokens"]) for r in rows if r.get("tokens") is not None and float(r["tokens"]) > 0]
    rw_pairs_x = [float((r.get("rework_exec") or 0) + (r.get("rework_inter") or 0)) for r in rows if (r.get("tokens") or 0) > 0]
    rw_pairs_y = [float(r["tokens"]) for r in rows if (r.get("tokens") or 0) > 0]

    return {
        "label": label,
        "runs": len(rows),
        "status_counts": dict(status_counts),
        "applicable_plan_runs": len(applicable),
        "diverged_count": len(diverged),
        "diverged_rate": round(len(diverged) / len(applicable), 4) if applicable else None,
        "plan_relation_counts": dict(rel_counts),
        "joint_outcome_counts": dict(joint_counts),
        "mean_plan_coverage": _mean(cov),
        "mean_order_violations": _mean(ov),
        "mean_depth_ratio": _mean(dr),
        "top_first_divergence_nodes": div_nodes.most_common(3),
        "mean_rework_exec": _mean(exec_rw),
        "mean_rework_inter": _mean(inter_rw),
        "top_rework_reasons": reason_counts.most_common(4),
        "tokens_p50": _percentile(toks, 0.50),
        "tokens_p95": _percentile(toks, 0.95),
        "tokens_max": _percentile(toks, 1.00),
        "rework_token_pearson_r": _pearson(rw_pairs_x, rw_pairs_y),
    }


def _iter_run_dirs(runs_root: Path) -> list[Path]:
    dirs: list[Path] = []
    if not runs_root.is_dir():
        return dirs
    for child in sorted(runs_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "eval.json").is_file():
            dirs.append(child)
        elif child.name in {"code-repair", "customer-tickets", "data-reconciliation"}:
            for sub in sorted(child.iterdir()):
                if sub.is_dir() and (sub / "eval.json").is_file():
                    dirs.append(sub)
    return dirs


def build_plan_divergence_report(runs_root: Path = RUNS_ROOT) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {cid: [] for cid, _ in _COHORT_ORDER}
    all_rows: list[dict[str, Any]] = []
    for rdir in _iter_run_dirs(runs_root):
        cid = classify_run_id(rdir.name)
        if cid is None:
            continue
        ev = _read_json(rdir / "eval.json")
        wf = _read_json(rdir / "workflow.json")
        rm = _read_json(rdir / "run_meta.json")
        if not isinstance(ev, dict):
            continue
        if not isinstance(wf, dict):
            try:
                from runner.workflow import build_workflow
                wf = build_workflow(rdir)
            except Exception:
                wf = None
        pa = ev.get("plan_alignment") if isinstance(ev.get("plan_alignment"), dict) else {}
        wf_sum = wf.get("summary") if isinstance(wf, dict) and isinstance(wf.get("summary"), dict) else {}
        wf_drv = wf.get("derived") if isinstance(wf, dict) and isinstance(wf.get("derived"), dict) else {}
        rw = wf_drv.get("rework") if isinstance(wf_drv.get("rework"), dict) else {}
        by_layer = rw.get("by_layer") if isinstance(rw.get("by_layer"), dict) else {}
        exec_rw = wf_sum.get("rework_execution_count")
        if exec_rw is None:
            exec_rw = (by_layer.get("execution") or {}).get("count", 0)
        inter_rw = wf_sum.get("rework_interaction_count")
        if inter_rw is None:
            inter_rw = (by_layer.get("interaction") or {}).get("count", 0)
        reasons = wf_sum.get("rework_reason_counts") or rw.get("reasons") or {}
        tok_usage = ev.get("token_usage") if isinstance(ev.get("token_usage"), dict) else {}
        rm_tok = rm.get("tokens") if isinstance(rm, dict) else None
        row = {
            "run_id": rdir.name,
            "cohort": cid,
            "status": ev.get("status"),
            "plan_relation": pa.get("plan_relation") or ev.get("plan_relation"),
            "joint_outcome": ev.get("joint_outcome"),
            "plan_coverage": pa.get("plan_coverage"),
            "order_violations": pa.get("order_violations"),
            "depth_ratio": pa.get("depth_ratio"),
            "first_divergence_node": pa.get("first_divergence_node"),
            "rework_exec": int(exec_rw or 0),
            "rework_inter": int(inter_rw or 0),
            "rework_reasons": reasons,
            "tokens": tok_usage.get("total_tokens") or wf_sum.get("tokens") or rm_tok or 0,
        }
        buckets[cid].append(row)
        all_rows.append(row)

    cohorts: dict[str, Any] = {}
    for cid, label in _COHORT_ORDER:
        if buckets[cid]:
            cohorts[cid] = summarize_cohort(buckets[cid], label)

    return {
        "schema_version": "plan_divergence_report.v1",
        "total_classified_runs": len(all_rows),
        "overall": summarize_cohort(all_rows, "全部已归类运行总计"),
        "cohorts": cohorts,
    }


def _fmt(v: Any, d: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{d}f}"
    return str(v)


def render_plan_divergence_markdown(report: dict[str, Any]) -> str:
    ov = report["overall"]
    lines = [
        "# 跨层级 × 跨家族计划-执行偏离与双层返工全景矩阵",
        "",
        f"- 覆盖总运行数：**{report['total_classified_runs']}** 条；可比计划运行数：{ov['applicable_plan_runs']}；"
        f"总体偏离率：**{(ov['diverged_rate'] or 0) * 100:.2f}%**（`{ov['diverged_count']}/{ov['applicable_plan_runs']}`）；"
        f"返工数与总 Token 相关系数：`r = {_fmt(ov.get('rework_token_pearson_r'), 4)}`。",
        "",
        "## 1. 分层级 × 分家族矩阵",
        "",
        "| 队列 | 运行数 | 状态分布 | 偏离率 | 成功但偏离 | 计划覆盖率 | 乱序均值 | 深度比 | 执行返工 | 交互返工 | Token P50 / P95 / Max |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for cid, _ in _COHORT_ORDER:
        c = report["cohorts"].get(cid)
        if not c:
            continue
        dr = f"{c['diverged_rate'] * 100:.1f}%" if c.get("diverged_rate") is not None else "-"
        sbd = (c.get("joint_outcome_counts") or {}).get("success_but_diverged", 0)
        tok_str = f"{_fmt(c['tokens_p50'], 0)} / {_fmt(c['tokens_p95'], 0)} / {_fmt(c['tokens_max'], 0)}"
        lines.append(
            f"| {c['label']} | {c['runs']} | `{json.dumps(c['status_counts'], ensure_ascii=False)}` | "
            f"**{dr}** | {sbd} | {_fmt(c['mean_plan_coverage'], 3)} | {_fmt(c['mean_order_violations'], 2)} | "
            f"{_fmt(c['mean_depth_ratio'], 2)} | {_fmt(c['mean_rework_exec'], 2)} | {_fmt(c['mean_rework_inter'], 2)} | {tok_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_plan_divergence_svg(report: dict[str, Any]) -> str:
    items = [
        (cid, report["cohorts"][cid])
        for cid, _ in _COHORT_ORDER
        if cid in report["cohorts"] and report["cohorts"][cid].get("diverged_rate") is not None
    ]
    width = 900
    row_h = 26
    top = 56
    height = top + max(1, len(items)) * row_h + 36
    bar_x = 300
    bar_w = 430
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">Plan-vs-Execution Divergence Rate &amp; Depth Ratio Across Tiers and Families</text>',
    ]
    for idx, (_cid, c) in enumerate(items):
        y = top + idx * row_h
        rate = float(c["diverged_rate"] or 0.0)
        w = max(2, int(round(bar_w * rate)))
        color = "#dc2626" if rate >= 0.85 else ("#ea580c" if rate >= 0.5 else "#2563eb")
        parts.append(f'<text x="24" y="{y + 16}" font-family="sans-serif" font-size="11" fill="#1f2937">{c["label"]}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y + 3}" width="{bar_w}" height="16" fill="#f3f4f6" rx="3"/>')
        parts.append(f'<rect x="{bar_x}" y="{y + 3}" width="{w}" height="16" fill="{color}" rx="3"/>')
        lbl = f"{rate * 100:.1f}% ({c['diverged_count']}/{c['applicable_plan_runs']}) | depth {_fmt(c['mean_depth_ratio'], 2)}x"
        parts.append(f'<text x="{bar_x + bar_w + 10}" y="{y + 15}" font-family="sans-serif" font-size="11" fill="#374151">{lbl}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = build_plan_divergence_report(runs_root=args.runs_root)
    jpath = args.out_dir / "plan_divergence_report.json"
    mpath = args.out_dir / "plan_divergence_report.md"
    spath = args.out_dir / "fig9_plan_divergence_matrix.svg"
    jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mpath.write_text(render_plan_divergence_markdown(rep), encoding="utf-8")
    spath.write_text(render_plan_divergence_svg(rep), encoding="utf-8")
    print(f"wrote {jpath}")
    print(f"wrote {mpath}")
    print(f"wrote {spath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
