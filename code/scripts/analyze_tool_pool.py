"""Cross-family nested tool-pool causal disentanglement (oracle < pool20 < pool40)."""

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

import compare_models as cmp  # noqa: E402
from run_s6_matrix import TASKS  # noqa: E402

RUNS_ROOT = CODE_ROOT / "runs"
OUT_DIR = RUNS_ROOT / "analysis"
PROFILES = ("oracle", "pool20", "pool40")
FAMILIES: tuple[tuple[str, str], ...] = (
    ("deepseek", "DeepSeek-Flash"),
    ("qwen35flash", "Qwen3.5-Flash"),
    ("kimi32flash", "Kimi-K3.2-Flash"),
)


def _run_id(family_id: str, task_id: str, profile: str, seed: int = 0) -> str:
    if family_id == "deepseek":
        if profile in ("oracle", "pool20"):
            return f"{task_id}-pilot-s{seed}-{profile}"
        return f"{task_id}-modelcmp-flash-s{seed}-{profile}"
    return f"{task_id}-modelcmp-{family_id}-s{seed}-{profile}"


def _distractor_calls(run_dir: Path) -> int:
    path = run_dir / "tools.json"
    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    calls = data.get("tool_calls") if isinstance(data, dict) else None
    if not isinstance(calls, list):
        return 0
    return sum(1 for item in calls if isinstance(item, dict) and item.get("mock") is True)


def _schema_tokens_fallback(run_dir: Path, metrics: dict[str, Any]) -> float | None:
    val = metrics.get("exec_schema_tokens_est")
    if val is not None:
        return float(val)
    rm_path = run_dir / "run_meta.json"
    if rm_path.is_file():
        try:
            rm = json.loads(rm_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rm = {}
        if isinstance(rm, dict):
            if rm.get("schema_tokens_est") is not None:
                return float(rm["schema_tokens_est"])
            if rm.get("schema_chars") is not None:
                return float(round(float(rm["schema_chars"]) / 4.0))
    return None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 3) if vals else None


def build_tool_pool_report(
    runs_root: Path = RUNS_ROOT,
    seed: int | None = None,
    seeds: tuple[int, ...] = (0, 1),
    tasks: tuple[str, ...] = tuple(TASKS),
) -> dict[str, Any]:
    active_seeds = (seed,) if seed is not None else tuple(seeds)
    cells: dict[str, dict[str, Any]] = {}
    for fam_id, fam_label in FAMILIES:
        fam_cells: dict[str, Any] = {}
        oracle_pass_by_key: dict[tuple[str, int], dict[str, Any]] = {}
        for profile in PROFILES:
            rows: list[dict[str, Any]] = []
            distractors_total = 0
            for s in active_seeds:
                for task_id in tasks:
                    rid = _run_id(fam_id, task_id, profile, seed=s)
                    rdir = runs_root / rid
                    col = cmp.collect_run(rdir) if rdir.is_dir() else None
                    if col is None:
                        continue
                    m = dict(col["metrics"])
                    m["run_id"] = rid
                    m["task_id"] = task_id
                    m["seed"] = s
                    m["exec_schema_tokens_est"] = _schema_tokens_fallback(rdir, m)
                    d_calls = _distractor_calls(rdir)
                    m["distractor_calls"] = d_calls
                    distractors_total += d_calls
                    rows.append(m)

            status_counts: dict[str, int] = {}
            for r in rows:
                st = str(r.get("status") or "unknown")
                status_counts[st] = status_counts.get(st, 0) + 1
            passed = [r for r in rows if r.get("status") == "pass"]
            pass_by_key = {(r["task_id"], int(r["seed"])): r for r in passed}
            total_tok_all = sum(float(r.get("tokens") or 0.0) for r in rows)
            goodput = round(len(passed) / (total_tok_all / 1_000_000.0), 4) if total_tok_all > 0 else None

            pass_tok = _mean([float(r["tokens"]) for r in passed if r.get("tokens") is not None])
            pass_llm = _mean([float(r["llm_calls"]) for r in passed if r.get("llm_calls") is not None])
            pass_schema = _mean([
                float(r["exec_schema_tokens_est"])
                for r in passed
                if r.get("exec_schema_tokens_est") is not None
            ])
            pass_exec_rework = _mean([
                float(r["rework_execution_count"])
                for r in passed
                if r.get("rework_execution_count") is not None
            ])
            pass_cache = _mean([
                float(r["cache_hit_ratio"])
                for r in passed
                if r.get("cache_hit_ratio") is not None
            ])
            pass_ttft = _mean([
                float(r["mean_ttft_ms"])
                for r in passed
                if r.get("mean_ttft_ms") is not None
            ])

            if profile == "oracle":
                oracle_pass_by_key = pass_by_key

            paired_n = 0
            paired_oracle_tok: float | None = None
            paired_prof_tok: float | None = None
            paired_delta_pct: float | None = None
            decl_tax_est: float | None = None
            behav_drift_est: float | None = None
            if profile != "oracle":
                common = sorted(set(oracle_pass_by_key) & set(pass_by_key))
                paired_n = len(common)
                if common:
                    o_rows = [oracle_pass_by_key[k] for k in common]
                    p_rows = [pass_by_key[k] for k in common]
                    paired_oracle_tok = _mean([float(r["tokens"]) for r in o_rows if r.get("tokens") is not None])
                    paired_prof_tok = _mean([float(r["tokens"]) for r in p_rows if r.get("tokens") is not None])
                    if paired_oracle_tok and paired_prof_tok is not None:
                        paired_delta_pct = round((paired_prof_tok - paired_oracle_tok) / paired_oracle_tok * 100.0, 2)
                    o_schema = _mean([float(r["exec_schema_tokens_est"]) for r in o_rows if r.get("exec_schema_tokens_est") is not None])
                    p_schema = _mean([float(r["exec_schema_tokens_est"]) for r in p_rows if r.get("exec_schema_tokens_est") is not None])
                    p_llm = _mean([float(r["llm_calls"]) for r in p_rows if r.get("llm_calls") is not None])
                    if o_schema is not None and p_schema is not None and p_llm is not None and paired_oracle_tok is not None and paired_prof_tok is not None:
                        decl_tax_est = round((p_schema - o_schema) * p_llm, 1)
                        behav_drift_est = round((paired_prof_tok - paired_oracle_tok) - decl_tax_est, 1)

            by_seed: dict[str, Any] = {}
            for s in active_seeds:
                s_rows = [r for r in rows if int(r.get("seed", -1)) == s]
                s_pass = [r for r in s_rows if r.get("status") == "pass"]
                s_tok_all = sum(float(r.get("tokens") or 0.0) for r in s_rows)
                s_gp = round(len(s_pass) / (s_tok_all / 1_000_000.0), 4) if s_tok_all > 0 else None
                s_paired_n = len(s_pass) if profile == "oracle" else 0
                s_delta: float | None = None
                if profile != "oracle":
                    s_common = sorted(
                        k for k in (set(oracle_pass_by_key) & set(pass_by_key)) if k[1] == s
                    )
                    s_paired_n = len(s_common)
                    if s_common:
                        so = _mean([float(oracle_pass_by_key[k]["tokens"]) for k in s_common if oracle_pass_by_key[k].get("tokens") is not None])
                        sp = _mean([float(pass_by_key[k]["tokens"]) for k in s_common if pass_by_key[k].get("tokens") is not None])
                        if so and sp is not None:
                            s_delta = round((sp - so) / so * 100.0, 2)
                by_seed[str(s)] = {
                    "runs_present": len(s_rows),
                    "pass_count": len(s_pass),
                    "paired_n": s_paired_n,
                    "paired_token_delta_pct": s_delta,
                    "goodput_passes_per_mtok": s_gp,
                }

            fam_cells[profile] = {
                "runs_present": len(rows),
                "runs_expected": len(tasks) * len(active_seeds),
                "status_counts": status_counts,
                "pass_count": len(passed),
                "pass_rate": round(len(passed) / len(rows), 4) if rows else None,
                "passing_mean_tokens": pass_tok,
                "paired_n": paired_n if profile != "oracle" else len(passed),
                "paired_oracle_mean_tokens": paired_oracle_tok,
                "paired_profile_mean_tokens": paired_prof_tok,
                "paired_token_delta_pct": paired_delta_pct,
                "passing_mean_llm_calls": pass_llm,
                "passing_mean_schema_tokens_est": pass_schema,
                "decl_tax_tokens_est": decl_tax_est,
                "behavioral_drift_tokens_est": behav_drift_est,
                "distractor_calls_total": distractors_total,
                "passing_mean_exec_rework": pass_exec_rework,
                "passing_mean_cache_hit": pass_cache,
                "passing_mean_ttft_ms": pass_ttft,
                "goodput_passes_per_mtok": goodput,
                "by_seed": by_seed,
                "rows": [
                    {
                        "task_id": r["task_id"],
                        "seed": r["seed"],
                        "run_id": r["run_id"],
                        "status": r.get("status"),
                        "tokens": r.get("tokens"),
                        "llm_calls": r.get("llm_calls"),
                        "exec_schema_tokens_est": r.get("exec_schema_tokens_est"),
                        "distractor_calls": r.get("distractor_calls"),
                        "rework_execution_count": r.get("rework_execution_count"),
                    }
                    for r in rows
                ],
            }
        cells[fam_id] = {"label": fam_label, "profiles": fam_cells}

    return {
        "schema_version": "tool_pool_cross_family.v1",
        "seed": active_seeds[0] if active_seeds else 0,
        "seeds": list(active_seeds),
        "tasks": list(tasks),
        "profiles": list(PROFILES),
        "families": cells,
    }


def _fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return str(v)


def render_tool_pool_markdown(report: dict[str, Any]) -> str:
    seeds_list = report.get("seeds") or [report.get("seed", 0)]
    lines = [
        "# 跨家族嵌套工具池因果剥离报告（oracle ⊂ pool20 ⊂ pool40）",
        "",
        f"- Seeds：{seeds_list}；任务数：{len(report['tasks'])}；家族数：{len(report['families'])}；每档预期：{len(report['tasks']) * len(seeds_list)} 条。",
        "",
        "## 1. 跨家族三档汇总（严格同题同 Seed 成功配对：声明税 vs. 行为漂移）",
        "",
        "| 家族 | 工具档位 | 已有/预期 | 通过/状态 | 配对数 n | 同题相对 oracle Δ% | 成功均值 Tokens | Schema 估计 | 声明税增量 | 行为漂移残差 | 干扰调用数 | 执行返工 | 缓存命中 | Goodput (pass/Mtok) |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam_id, _ in FAMILIES:
        fam = report["families"][fam_id]
        for prof in PROFILES:
            c = fam["profiles"][prof]
            d_pct = c.get("paired_token_delta_pct")
            d_str = f"{d_pct:+.1f}%" if d_pct is not None else "-"
            lines.append(
                f"| {fam['label']} | `{prof}` | {c['runs_present']}/{c['runs_expected']} | "
                f"{c['pass_count']} `{json.dumps(c['status_counts'], ensure_ascii=False)}` | "
                f"{c.get('paired_n', '-')} | {d_str} | "
                f"{_fmt(c['passing_mean_tokens'])} | {_fmt(c['passing_mean_schema_tokens_est'])} | "
                f"{_fmt(c['decl_tax_tokens_est'])} | {_fmt(c['behavioral_drift_tokens_est'])} | "
                f"{c['distractor_calls_total']} | {_fmt(c['passing_mean_exec_rework'], 2)} | "
                f"{_fmt(c['passing_mean_cache_hit'], 4)} | {_fmt(c['goodput_passes_per_mtok'], 2)} |"
            )
    if len(seeds_list) > 1:
        lines.extend([
            "",
            "## 2. 分 Seed 一致性校验（Seed 0 vs. Seed 1）",
            "",
            "| 家族 | 工具档位 | Seed 0 通过 | Seed 0 Δ% | Seed 0 GP | Seed 1 通过 | Seed 1 Δ% | Seed 1 GP |",
            "| --- | --- | --- | ---: | ---: | --- | ---: | ---: |",
        ])
        for fam_id, _ in FAMILIES:
            fam = report["families"][fam_id]
            for prof in PROFILES:
                bs = fam["profiles"][prof].get("by_seed") or {}
                s0 = bs.get(str(seeds_list[0])) or {}
                s1 = bs.get(str(seeds_list[1])) or {}
                d0 = f"{s0['paired_token_delta_pct']:+.1f}%" if s0.get("paired_token_delta_pct") is not None else "-"
                d1 = f"{s1['paired_token_delta_pct']:+.1f}%" if s1.get("paired_token_delta_pct") is not None else "-"
                lines.append(
                    f"| {fam['label']} | `{prof}` | {s0.get('pass_count', 0)}/{s0.get('runs_present', 0)} | {d0} | {_fmt(s0.get('goodput_passes_per_mtok'), 2)} | "
                    f"{s1.get('pass_count', 0)}/{s1.get('runs_present', 0)} | {d1} | {_fmt(s1.get('goodput_passes_per_mtok'), 2)} |"
                )
    lines.append("")
    return "\n".join(lines)


def render_tool_pool_svg(report: dict[str, Any]) -> str:
    width = 880
    group_h = 84
    top = 64
    height = top + len(FAMILIES) * group_h + 40
    max_tok = 1.0
    for fam_id, _ in FAMILIES:
        for prof in PROFILES:
            v = float(report["families"][fam_id]["profiles"][prof].get("passing_mean_tokens") or 0.0)
            if v > max_tok:
                max_tok = v
    colors = {"oracle": "#2563eb", "pool20": "#16a34a", "pool40": "#dc2626"}
    bar_x = 220
    bar_w = 500
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="30" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">Cross-Family Nested Tool Pool: Passing Mean Tokens (oracle &lt; pool20 &lt; pool40)</text>',
        '<rect x="24" y="42" width="12" height="12" fill="#2563eb"/><text x="42" y="52" font-family="sans-serif" font-size="11" fill="#374151">oracle</text>',
        '<rect x="104" y="42" width="12" height="12" fill="#16a34a"/><text x="122" y="52" font-family="sans-serif" font-size="11" fill="#374151">pool20</text>',
        '<rect x="184" y="42" width="12" height="12" fill="#dc2626"/><text x="202" y="52" font-family="sans-serif" font-size="11" fill="#374151">pool40</text>',
    ]
    for idx, (fam_id, fam_label) in enumerate(FAMILIES):
        y0 = top + idx * group_h
        parts.append(f'<text x="24" y="{y0 + 36}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">{fam_label}</text>')
        for p_idx, prof in enumerate(PROFILES):
            c = report["families"][fam_id]["profiles"][prof]
            val = float(c.get("passing_mean_tokens") or 0.0)
            w = max(2, int(round(bar_w * (val / max_tok)))) if val > 0 else 2
            yy = y0 + p_idx * 22
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{bar_w}" height="16" fill="#f3f4f6" rx="3"/>')
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{w}" height="16" fill="{colors[prof]}" rx="3"/>')
            gp = _fmt(c.get("goodput_passes_per_mtok"), 2)
            lbl = f"{int(round(val)):,} tok | GP {gp}" if val > 0 else "n/a"
            parts.append(f'<text x="{bar_x + bar_w + 10}" y="{yy + 12}" font-family="sans-serif" font-size="11" fill="#374151">{lbl}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = build_tool_pool_report(runs_root=args.runs_root, seed=args.seed, seeds=tuple(args.seeds))
    jpath = args.out_dir / "tool_pool_cross_family.json"
    mpath = args.out_dir / "tool_pool_cross_family.md"
    spath = args.out_dir / "fig7_tool_pool_cross_family.svg"
    jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mpath.write_text(render_tool_pool_markdown(rep), encoding="utf-8")
    spath.write_text(render_tool_pool_svg(rep), encoding="utf-8")
    print(f"wrote {jpath}")
    print(f"wrote {mpath}")
    print(f"wrote {spath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
