"""Run and summarize the 4 L2 heterogeneous long-horizon tasks."""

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
from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.orchestrator import run_episode  # noqa: E402
from verify_l2_tasks import L2_TASKS  # noqa: E402


def episode_id(task_id: str, variant: str = "deepseek", seed: int = 0, profile: str = "oracle") -> str:
    return f"{task_id}-{variant}-s{seed}-{profile}"


def run_l2_batch(
    *,
    variant: str = "deepseek",
    tasks: tuple[str, ...] = L2_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    profile: str = "oracle",
    force: bool = False,
) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for task_id in tasks:
            ep_id = episode_id(task_id, variant=variant, seed=seed, profile=profile)
            ep_path = ROOT / "episodes" / f"{ep_id}.yaml"
            if not ep_path.is_file():
                raise FileNotFoundError(f"missing episode config: {ep_path}")
            run_dir = ROOT / "runs" / ep_id
            if (run_dir / "eval.json").is_file() and not force:
                results.append({"run_id": ep_id, "action": "skipped-existing"})
                continue
            res = run_episode(ep_path, runs_dir=ROOT / "runs", force=force)
            ev = res.get("eval") or {}
            results.append({
                "run_id": ep_id,
                "action": "ran",
                "status": ev.get("status"),
                "score": ev.get("score"),
                "tokens": res.get("tokens"),
            })
    return results


def build_l2_report(
    runs_root: Path | None = None,
    *,
    variant: str = "deepseek",
    tasks: tuple[str, ...] = L2_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    profile: str = "oracle",
) -> dict[str, Any]:
    rdir = runs_root or (ROOT / "runs")
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for task_id in tasks:
            ep_id = episode_id(task_id, variant=variant, seed=seed, profile=profile)
            run_dir = rdir / ep_id
            col = pilot_report.collect_run_dir(run_dir) if run_dir.is_dir() else None
            if col:
                rows.append(col["row"])
            else:
                rows.append({"run_id": ep_id, "task_id": task_id, "seed": seed, "status": "pending"})
    present = [r for r in rows if r.get("status") != "pending"]
    passed = [r for r in present if r.get("status") == "pass"]
    return {
        "schema_version": "l2_pilot_report.v1",
        "variant": variant,
        "profile": profile,
        "seeds": list(seeds),
        "tasks": list(tasks),
        "runs_expected": len(rows),
        "runs_present": len(present),
        "pass_count": len(passed),
        "rows": rows,
    }


def render_l2_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# L2 异构长程任务运行报告",
        "",
        f"- 变体：`{report['variant']}`；Profile：`{report['profile']}`；Seeds：{report['seeds']}；已有/预期：{report['runs_present']}/{report['runs_expected']}（通过：{report['pass_count']}）。",
        "",
        "| Run ID | 任务 | Seed | 状态 | 得分 | Tokens | 步数 | 工具调用 | 执行层返工 | 交互层返工 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["rows"]:
        lines.append(
            f"| `{r['run_id']}` | `{r['task_id']}` | {r['seed']} | {r.get('status')} | "
            f"{r.get('score', '-')} | {r.get('tokens', '-')} | {r.get('steps', '-')} | "
            f"{r.get('tool_calls', '-')} | {r.get('rework_execution_count', '-')} | {r.get('rework_interaction_count', '-')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="deepseek")
    parser.add_argument("--task", action="append", choices=L2_TASKS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--profile", default="oracle")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)

    tasks = tuple(args.task) if args.task else L2_TASKS
    seeds = tuple(args.seed) if args.seed else (0, 1)

    if args.run:
        res = run_l2_batch(variant=args.variant, tasks=tasks, seeds=seeds, profile=args.profile, force=args.force)
        print(json.dumps({"ran": res}, ensure_ascii=False, indent=2))
    if args.report or not args.run:
        rep = build_l2_report(variant=args.variant, tasks=tasks, seeds=seeds, profile=args.profile)
        out_dir = ROOT / "runs" / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "l2_pilot_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (out_dir / "l2_pilot_report.md").write_text(render_l2_markdown(rep), encoding="utf-8")
        print(f"wrote {out_dir / 'l2_pilot_report.json'}")
        print(f"wrote {out_dir / 'l2_pilot_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
