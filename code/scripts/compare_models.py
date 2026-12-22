"""Compare the deepseek-flash baseline with the cross-model comparison arm.

Baseline runs: l1-<task>-pilot-s0-oracle (existing S6 seed-0 oracle arm).
Comparison runs: l1-<task>-modelcmp-<variant>-s0-oracle (run_model_comparison.py).
Reads only recorded runs; makes no model calls. Writes deterministic JSON and
Markdown under runs/analysis/ by default.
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
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import pilot_report  # noqa: E402
from run_model_comparison import TASKS, VARIANTS, episode_id as cmp_episode_id  # noqa: E402

RUNS_ROOT = CODE_ROOT / "runs"
OUT_DIR = RUNS_ROOT / "analysis"
BASELINE_MODEL = "deepseek-flash"
EXPECTED_PLANNER = "deepseek-chat"
SEED = 0
PROFILE = "oracle"

FEATURES: list[tuple[str, str]] = [
    ("tokens", "总 token"),
    ("plan_tokens", "规划 token"),
    ("exec_tokens", "执行 token"),
    ("steps", "步数"),
    ("llm_calls", "模型调用次数"),
    ("tool_calls", "工具调用次数"),
    ("node_count", "工作流节点数"),
    ("depth", "工作流深度"),
    ("max_width", "最大宽度"),
    ("plan_coverage", "计划覆盖率"),
    ("depth_ratio", "深度比"),
    ("order_violations", "顺序违例数"),
    ("rework_execution_count", "执行层返工事件"),
    ("rework_interaction_count", "交互层返工事件"),
    ("gate_wait_ms", "门等待(ms, 模拟)"),
    ("critical_path_ms", "关键路径(ms)"),
    ("wall_time_ms", "墙钟时间(ms)"),
    ("request_count", "请求数"),
    ("prompt_tokens_total", "请求 prompt token 总量"),
    ("completion_tokens_total", "请求 completion token 总量"),
    ("cache_hit_ratio", "前缀缓存命中率"),
    ("mean_prompt_tokens", "平均请求 prompt token"),
    ("p95_prompt_tokens", "P95 请求 prompt token"),
    ("max_prompt_tokens", "最大请求 prompt token"),
    ("mean_completion_tokens", "平均 completion token"),
    ("mean_ttft_ms", "平均 TTFT(ms)"),
    ("p95_ttft_ms", "P95 TTFT(ms)"),
    ("mean_latency_ms", "平均请求延迟(ms)"),
    ("exec_schema_tokens_est", "执行请求 schema token 估计"),
]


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


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(ordered[idx], 3)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return round(ordered[mid], 4)
    return round((ordered[mid - 1] + ordered[mid]) / 2.0, 4)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _requests_for(run_dir: Path, workflow: dict[str, Any]) -> list[dict[str, Any]]:
    data = _read_json(run_dir / "requests.json")
    if isinstance(data, dict) and isinstance(data.get("requests"), list):
        return [r for r in data["requests"] if isinstance(r, dict)]
    requests: list[dict[str, Any]] = []
    for node in workflow.get("nodes") or []:
        if node.get("kind") not in {"plan", "llm_call"}:
            continue
        if node.get("kind") == "llm_call" and node.get("phase") == "plan":
            continue
        requests.append({
            "phase": "plan" if node.get("kind") == "plan" else "exec",
            "prompt_tokens": node.get("prompt_tokens"),
            "completion_tokens": node.get("completion_tokens"),
            "cached_tokens": node.get("cached_tokens"),
            "ttft_ms": node.get("ttft_ms"),
            "latency_ms": node.get("duration_ms"),
            "tools_count": node.get("tools_count"),
            "schema_tokens_est": node.get("schema_tokens_est"),
        })
    return requests


def _request_metrics(requests: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = [float(_num(r.get("prompt_tokens")) or 0) for r in requests]
    completion = [float(_num(r.get("completion_tokens")) or 0) for r in requests]
    cached = [float(_num(r.get("cached_tokens")) or 0) for r in requests]
    ttft = [v for v in (_num(r.get("ttft_ms")) for r in requests) if v is not None]
    latency = [v for v in (_num(r.get("latency_ms")) for r in requests) if v is not None]
    schema = [v for v in (_num(r.get("schema_tokens_est")) for r in requests if (_int(r.get("tools_count")) or 0) > 0) if v is not None]
    prompt_sum = sum(prompt)
    cached_sum = sum(cached)
    return {
        "request_count": len(requests),
        "plan_request_count": sum(1 for r in requests if r.get("phase") == "plan"),
        "exec_request_count": sum(1 for r in requests if r.get("phase") != "plan"),
        "prompt_tokens_total": int(prompt_sum),
        "completion_tokens_total": int(sum(completion)),
        "cached_tokens_total": int(cached_sum),
        "cache_hit_ratio": round(cached_sum / prompt_sum, 4) if prompt_sum > 0 else None,
        "mean_prompt_tokens": _mean(prompt),
        "p95_prompt_tokens": _percentile(prompt, 0.95),
        "max_prompt_tokens": int(max(prompt)) if prompt else None,
        "mean_completion_tokens": _mean(completion),
        "mean_ttft_ms": _mean(ttft),
        "p95_ttft_ms": _percentile(ttft, 0.95),
        "mean_latency_ms": _mean(latency),
        "exec_schema_tokens_est": int(max(schema)) if schema else None,
    }


def collect_run(run_dir: Path) -> dict[str, Any] | None:
    detail = pilot_report.collect_run_dir(run_dir)
    if detail is None:
        return None
    row = detail["row"]
    run_meta = detail["run_meta"]
    workflow = detail["workflow"]
    summary = workflow.get("summary") or {}
    derived = workflow.get("derived") or {}
    planner = run_meta.get("planner") if isinstance(run_meta.get("planner"), dict) else {}
    metrics: dict[str, Any] = {
        "run_id": row["run_id"],
        "task_id": row["task_id"],
        "model": row.get("model"),
        "model_version": run_meta.get("model_version"),
        "planner_model": planner.get("model"),
        "status": row["status"],
        "score": row["score"],
        "seed": row["seed"],
        "tool_profile": row["profile"],
        "gate_mode": row["gate_mode"],
        "gate_policy_id": run_meta.get("gate_policy_id"),
        "gate_decision": row["gate_decision"],
        "rejection_count": row["rejection_count"],
        "limits": run_meta.get("limits"),
        "steps": row["steps"],
        "llm_calls": row["llm_calls"],
        "tool_calls": row["tool_calls"],
        "tokens": row["tokens"],
        "plan_tokens": row["plan_tokens"],
        "exec_tokens": row["exec_tokens"],
        "node_count": row["node_count"],
        "edge_count": row["edge_count"],
        "depth": row["depth"],
        "max_width": row["max_width"],
        "plan_relation": row["plan_relation"],
        "plan_coverage": row["plan_coverage"],
        "depth_ratio": row["depth_ratio"],
        "order_violations": row["order_violations"],
        "rework_count": row["rework_count"],
        "rework_reasons": row["rework_reasons"],
        "rework_execution_count": row["rework_execution_count"],
        "rework_interaction_count": row["rework_interaction_count"],
        "rework_execution_reasons": row["rework_execution_reasons"],
        "rework_interaction_reasons": row["rework_interaction_reasons"],
        "gate_wait_ms": row["gate_wait_ms"],
        "critical_path_ms": row["critical_path_ms"],
        "wall_time_ms": derived.get("wall_time_ms"),
        "stage_duration_ms_total": summary.get("stage_duration_ms_total"),
    }
    metrics.update(_request_metrics(_requests_for(run_dir, workflow)))
    return {
        "metrics": metrics,
        "evaluation": detail["evaluation"],
        "run_meta": run_meta,
    }


def _compare_limits(baseline: dict[str, Any], comparison: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (issue, caveat) for run limit differences.

    Steps/tool-call caps must match. A token-cap difference is a non-binding
    caveat only when both runs stayed strictly below the smaller cap.
    """
    bl_raw = baseline.get("limits")
    cl_raw = comparison.get("limits")
    bl: dict[str, Any] = bl_raw if isinstance(bl_raw, dict) else {}
    cl: dict[str, Any] = cl_raw if isinstance(cl_raw, dict) else {}
    if bl == cl:
        return None, None
    if bl.get("max_steps") != cl.get("max_steps") or bl.get("max_tool_calls") != cl.get("max_tool_calls"):
        return "limits differ between baseline and comparison runs", None
    bcap = _int(bl.get("max_tokens"))
    ccap = _int(cl.get("max_tokens"))
    btok = _int(baseline.get("tokens"))
    ctok = _int(comparison.get("tokens"))
    if bcap is None or ccap is None or btok is None or ctok is None:
        return "token limits differ and observed tokens are unavailable", None
    smaller = min(bcap, ccap)
    if max(btok, ctok) >= smaller:
        return "token limits differ and at least one run reached the smaller cap", None
    return None, (
        f"token budget differs (baseline {bcap}, comparison {ccap}) but observed tokens "
        f"(baseline {btok}, comparison {ctok}) stay below both caps; the cap is non-binding"
    )


def _pair(task_id: str, variant: str, runs_root: Path) -> dict[str, Any]:
    baseline_id = f"{task_id}-pilot-s0-{PROFILE}"
    comparison_id = cmp_episode_id(task_id, variant)
    baseline_dir = runs_root / baseline_id
    comparison_dir = runs_root / comparison_id
    baseline = collect_run(baseline_dir) if baseline_dir.is_dir() else None
    comparison = collect_run(comparison_dir) if comparison_dir.is_dir() else None
    issues: list[str] = []
    caveats: list[str] = []
    if baseline is None:
        issues.append(f"baseline run missing or unreadable: {baseline_id}")
    if comparison is None:
        issues.append(f"comparison run missing or unreadable: {comparison_id}")
    if baseline is not None and baseline["metrics"]["model"] != BASELINE_MODEL:
        issues.append(f"baseline model is {baseline['metrics']['model']!r}, expected {BASELINE_MODEL!r}")
    expected_cmp_model = VARIANTS[variant]["agent_model"]
    if comparison is not None and comparison["metrics"]["model"] != expected_cmp_model:
        issues.append(f"comparison model is {comparison['metrics']['model']!r}, expected {expected_cmp_model!r}")
    for label, item in (("baseline", baseline), ("comparison", comparison)):
        if item is None:
            continue
        m = item["metrics"]
        if m.get("planner_model") != EXPECTED_PLANNER:
            issues.append(f"{label} planner model is {m.get('planner_model')!r}, expected {EXPECTED_PLANNER!r}")
        if m.get("seed") != SEED:
            issues.append(f"{label} seed is {m.get('seed')!r}, expected {SEED}")
        if m.get("tool_profile") != PROFILE:
            issues.append(f"{label} tool_profile is {m.get('tool_profile')!r}, expected {PROFILE!r}")
        if m.get("gate_mode") != "scripted_user" or m.get("gate_policy_id") != "lenient":
            issues.append(f"{label} gate config is {m.get('gate_mode')!r}/{m.get('gate_policy_id')!r}")
    if baseline is not None and comparison is not None:
        issue, caveat = _compare_limits(baseline["metrics"], comparison["metrics"])
        if issue:
            issues.append(issue)
        if caveat:
            caveats.append(caveat)
    paired = baseline is not None and comparison is not None
    return {
        "task_id": task_id,
        "baseline_run_id": baseline_id,
        "comparison_run_id": comparison_id,
        "paired": paired,
        "issues": issues,
        "caveats": caveats,
        "baseline": baseline["metrics"] if baseline else None,
        "comparison": comparison["metrics"] if comparison else None,
    }


def _paired_feature(baseline: dict[str, Any], comparison: dict[str, Any], key: str) -> dict[str, Any]:
    b = _num(baseline.get(key))
    c = _num(comparison.get(key))
    ratio = round(c / b, 4) if b is not None and c is not None and b != 0 else None
    delta = round(c - b, 4) if b is not None and c is not None else None
    return {"baseline": b, "comparison": c, "ratio": ratio, "delta": delta}


def _feature_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [p for p in pairs if p["paired"]]
    result: dict[str, Any] = {}
    for key, label in FEATURES:
        values = [
            _paired_feature(p["baseline"], p["comparison"], key)
            for p in complete
        ]
        ratios = [v["ratio"] for v in values if v["ratio"] is not None]
        within_20 = sum(1 for r in ratios if 0.8 <= r <= 1.2)
        result[key] = {
            "label": label,
            "n": len(ratios),
            "median_ratio": _median(ratios),
            "min_ratio": round(min(ratios), 4) if ratios else None,
            "max_ratio": round(max(ratios), 4) if ratios else None,
            "within_20pct": within_20,
            "within_20pct_fraction": round(within_20 / len(ratios), 4) if ratios else None,
            "per_task": {
                p["task_id"]: v for p, v in zip(complete, values)
            },
        }
    return result


def _aggregate(pairs: list[dict[str, Any]], role: str) -> dict[str, Any]:
    runs = [p[role] for p in pairs if p.get(role) is not None]
    status_counts: dict[str, int] = {}
    for item in runs:
        status = str(item.get("status") or "unknown")
        status_counts[status] = status_counts.get(status, 0) + 1
    agg: dict[str, Any] = {"runs": len(runs), "status_counts": status_counts}
    for key, _ in FEATURES:
        vals = [_num(item.get(key)) for item in runs]
        nums = [v for v in vals if v is not None]
        agg[key] = {
            "mean": _mean(nums),
            "total": round(sum(nums), 3) if nums else None,
            "min": round(min(nums), 3) if nums else None,
            "max": round(max(nums), 3) if nums else None,
        }
    agg["models"] = sorted({str(item.get("model")) for item in runs})
    agg["planner_models"] = sorted({str(item.get("planner_model")) for item in runs})
    return agg


def build_comparison(runs_root: Path = RUNS_ROOT, variant: str = "v4pro") -> dict[str, Any]:
    pairs = [_pair(task_id, variant, runs_root) for task_id in TASKS]
    issues: list[str] = []
    caveats: list[str] = []
    for pair in pairs:
        issues.extend(f"{pair['task_id']}: {issue}" for issue in pair["issues"])
        caveats.extend(f"{pair['task_id']}: {caveat}" for caveat in pair["caveats"])
    complete = all(p["paired"] for p in pairs) and not issues
    return {
        "schema_version": "model_comparison.v1",
        "variant": variant,
        "comparison_label": VARIANTS[variant]["label"],
        "baseline_model": BASELINE_MODEL,
        "comparison_model": VARIANTS[variant]["agent_model"],
        "planner_model": EXPECTED_PLANNER,
        "seed": SEED,
        "tool_profile": PROFILE,
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "complete": complete,
        "tasks": list(TASKS),
        "n_pairs": sum(1 for p in pairs if p["paired"]),
        "n_tasks": len(TASKS),
        "issues": issues,
        "caveats": caveats,
        "pairs": pairs,
        "aggregate": {
            "baseline": _aggregate(pairs, "baseline"),
            "comparison": _aggregate(pairs, "comparison"),
        },
        "feature_comparison": _feature_summary(pairs),
        "notes": [
            "仅比较同一批 8 道 L1 任务的 seed=0、oracle 工具、scripted_user lenient 门策略；每模型每题 1 条，n=8，仅描述性，不作统计推断。",
            "比较臂只更换执行模型（agent.model=deepseek-v4-pro），planner 固定 deepseek-chat，其余配置与基线一致。",
            "基线 deepseek-flash 数值来自已完成的 S6 主矩阵 seed-0 oracle run；比较臂为 modelcmp-v4pro-s0-oracle。",
            "历史基线 iris/wine/gapminder 的 token 上限为 800k（当时任务合同），比较臂使用现在的 1M；两臂步数/工具调用上限相同，且所有观测 token 均远低于 800k，上限未触发（见“控制变量说明”）。",
            "负载特征是否稳定应对照逐题比值；prefix cache 命中率受服务端缓存与时间影响，TTFT 为真实 API 观测而非引擎隔离测量。",
        ],
    }


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        if isinstance(value, float):
            return f"{value:,.{digits}f}"
        return f"{value:,}"
    return str(value)


def render_markdown(data: dict[str, Any]) -> str:
    lines = [
        "# 跨模型小规模对比（deepseek-flash vs %s）" % data["comparison_label"],
        "",
        "- 基线模型：`%s`；比较模型：`%s`；planner 固定：`%s`。" % (data["baseline_model"], data["comparison_model"], data["planner_model"]),
        "- 范围：现有 8 道 L1 任务，seed=%s，tool_profile=%s，gate_mode=%s/%s；每模型每题 1 条（n=8），仅作描述性对比。" % (data["seed"], data["tool_profile"], data["gate_mode"], data["gate_policy_id"]),
        "- 配对完成：%s / %s；complete=%s。" % (data["n_pairs"], data["n_tasks"], data["complete"]),
        "",
        "## 1. 配对任务总表",
        "",
        "| 任务 | 模型 | 状态 | 分数 | 总 token | 步数 | 模型调用 | 工具调用 | 执行层返工 | 交互层返工 | 请求缓存命中率 | 平均 TTFT(ms) | 最大 prompt |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in data["pairs"]:
        for role in ("baseline", "comparison"):
            m = pair.get(role)
            if not m:
                lines.append("| %s | %s | 缺失 | - | - | - | - | - | - | - | - | - | - |" % (pair["task_id"], role))
                continue
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                pair["task_id"], m.get("model"), m.get("status"), _fmt(m.get("score"), 4), _fmt(m.get("tokens")), _fmt(m.get("steps")),
                _fmt(m.get("llm_calls")), _fmt(m.get("tool_calls")), _fmt(m.get("rework_execution_count")), _fmt(m.get("rework_interaction_count")),
                _fmt(m.get("cache_hit_ratio"), 4), _fmt(m.get("mean_ttft_ms")), _fmt(m.get("max_prompt_tokens")),
            ))
    lines.extend(["", "## 2. 逐题特征比值（比较/基线）", "", "| 特征 | 完整配对数 | 比值中位数 | 最小 | 最大 | ±20% 内题数 |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for key, label in FEATURES:
        entry = data["feature_comparison"][key]
        lines.append("| %s（%s） | %s | %s | %s | %s | %s |" % (
            label, key, entry["n"], _fmt(entry["median_ratio"], 4), _fmt(entry["min_ratio"], 4), _fmt(entry["max_ratio"], 4),
            "%s/%s" % (entry["within_20pct"], entry["n"]),
        ))
    lines.extend(["", "## 3. 模型级汇总", "", "| 指标 | 基线 %s | 比较 %s |" % (data["baseline_model"], data["comparison_model"]), "| --- | ---: | ---: |"])
    b = data["aggregate"]["baseline"]
    c = data["aggregate"]["comparison"]
    for key, label in [("tokens", "总 token/题均值"), ("steps", "步数/题均值"), ("llm_calls", "模型调用/题均值"), ("tool_calls", "工具调用/题均值"), ("rework_execution_count", "执行层返工/题均值"), ("rework_interaction_count", "交互层返工/题均值"), ("cache_hit_ratio", "缓存命中率/题均值"), ("mean_ttft_ms", "平均 TTFT/题均值(ms)")]:
        lines.append("| %s | %s | %s |" % (label, _fmt((b.get(key) or {}).get("mean"), 4 if key in {"cache_hit_ratio"} else 2), _fmt((c.get(key) or {}).get("mean"), 4 if key in {"cache_hit_ratio"} else 2)))
    lines.extend(["", "状态分布：基线 %s；比较 %s。" % (json.dumps(b["status_counts"], ensure_ascii=False), json.dumps(c["status_counts"], ensure_ascii=False)), ""])
    if data.get("caveats"):
        lines.append("## 控制变量说明")
        lines.append("")
        for caveat in data["caveats"]:
            lines.append("- " + caveat)
        lines.append("")
    if data["issues"]:
        lines.append("## 问题")
        lines.append("")
        for issue in data["issues"]:
            lines.append("- " + issue)
        lines.append("")
    lines.append("## 口径与局限")
    lines.append("")
    for note in data["notes"]:
        lines.append("- " + note)
    lines.append("")
    lines.append("数据来源：`runs/analysis/model_comparison.json`；原始 run 位于 `code/runs/`（未提交）。")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="v4pro")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    data = build_comparison(args.runs_root, args.variant)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "model_comparison.json"
    md_path = args.out_dir / "model_comparison.md"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(data), encoding="utf-8")
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
