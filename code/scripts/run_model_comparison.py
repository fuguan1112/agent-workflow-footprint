"""Prepare and run the small cross-model comparison on the existing 8 L1 tasks.

Baseline: the existing deepseek-flash pilot-s0-oracle runs (one per task).
Comparison arm: deepseek-v4-pro as the executor model, keeping the planner
(deepseek-chat), seed, oracle tool profile, scripted_user lenient gate policy,
and per-task limits identical. Output runs are named l1-<task>-modelcmp-v4pro-s0-oracle
and are intentionally excluded from the l1-*-pilot-s*-* S6 matrix pattern.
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

from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.orchestrator import run_episode  # noqa: E402
from run_s6_matrix import LIMITS_BY_TASK, TASKS  # noqa: E402

VARIANTS: dict[str, dict[str, str]] = {
    "v4pro": {
        "agent_model": "deepseek-v4-pro",
        "label": "DeepSeek-V4-Pro",
    },
}
PLANNER_MODEL = "deepseek-chat"
SEED = 0
PROFILE = "oracle"


def episode_id(task_id: str, variant: str) -> str:
    return f"{task_id}-modelcmp-{variant}-s{SEED}-{PROFILE}"


def episode_path(task_id: str, variant: str) -> Path:
    return ROOT / "episodes" / f"{episode_id(task_id, variant)}.yaml"


def build_episode(task_id: str, variant: str) -> dict[str, Any]:
    spec = VARIANTS[variant]
    task_path = ROOT / "tasks" / task_id / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK.get(task_id, task.get("budget") or {}))
    limits.pop("max_usd", None)
    return {
        "episode_id": episode_id(task_id, variant),
        "task": f"tasks/{task_id}/task.json",
        "agent": {
            "kind": "openai",
            "model": spec["agent_model"],
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "stream": True,
        },
        "planner": {
            "enabled": True,
            "provider": "deepseek",
            "model": PLANNER_MODEL,
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "timeout_s": 120,
            "stream": True,
        },
        "tool_profile": PROFILE,
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task.get("tools") or []),
        "seed": SEED,
        "parallelism": 1,
    }


def ensure_episode(task_id: str, variant: str, force: bool = False) -> Path:
    path = episode_path(task_id, variant)
    if path.exists() and not force:
        return path
    spec = build_episode(task_id, variant)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_dir_path(task_id: str, variant: str) -> Path:
    return ROOT / "runs" / episode_id(task_id, variant)


def run_variant(variant: str, tasks: list[str] | None = None, force: bool = False) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    results: list[dict[str, Any]] = []
    for task_id in TASKS:
        if tasks and task_id not in tasks:
            continue
        path = ensure_episode(task_id, variant)
        run_dir = run_dir_path(task_id, variant)
        if (run_dir / "eval.json").is_file() and not force:
            results.append({"run_id": episode_id(task_id, variant), "action": "skipped-existing"})
            print(f"[skip] {episode_id(task_id, variant)}", flush=True)
            continue
        print(f"[run] {episode_id(task_id, variant)}", flush=True)
        result = run_episode(path, runs_dir=ROOT / "runs", force=force)
        evaluation = result.get("eval") or {}
        record = {
            "run_id": episode_id(task_id, variant),
            "action": "ran",
            "eval_status": evaluation.get("status"),
            "score": evaluation.get("score"),
            "tokens": result.get("tokens"),
        }
        results.append(record)
        print(f"[done] {episode_id(task_id, variant)} status={record['eval_status']} score={record['score']} tokens={record['tokens']}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="v4pro")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    tasks = args.task or list(TASKS)
    if args.generate_only:
        paths = [str(ensure_episode(task_id, args.variant)) for task_id in tasks]
        print(json.dumps({"generated": paths}, ensure_ascii=False, indent=2))
        return 0
    results = run_variant(args.variant, tasks=tasks, force=args.force)
    print(json.dumps({"variant": args.variant, "results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
