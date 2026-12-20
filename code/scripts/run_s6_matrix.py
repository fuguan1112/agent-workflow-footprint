"""Run the S6 L1 main matrix (deepseek-flash, seed 0 and 1, oracle/pool20).

The seed-0 arm is the already completed 16-run pilot matrix; this script
creates/runs the missing seed-1 arm (16 runs) and verifies the S6 artifact
contract for all 32 runs. Use --generate-only to only write episode configs.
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

from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.orchestrator import run_episode  # noqa: E402

TASKS = [
    "l1-penguins-001",
    "l1-iris-001",
    "l1-wine-001",
    "l1-gapminder-001",
    "l1-swe-001",
    "l1-swe-002",
    "l1-swe-003",
    "l1-swe-004",
]
PROFILES = ("oracle", "pool20")
SEEDS = (0, 1)
AGENT_MODEL = "deepseek-flash"
PLANNER_MODEL = "deepseek-chat"

LIMITS_BY_TASK = {
    "l1-penguins-001": {"max_steps": 80, "max_tool_calls": 100, "max_tokens": 1200000},
    "l1-iris-001": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000},
    "l1-wine-001": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000},
    "l1-gapminder-001": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000},
    "l1-swe-001": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 400000},
    "l1-swe-002": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 400000},
    "l1-swe-003": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 400000},
    "l1-swe-004": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 400000},
}

ARTIFACTS = ("eval.json", "run_meta.json", "workflow.json", "load.csv")


def episode_id(task_id: str, seed: int, profile: str) -> str:
    return f"{task_id}-pilot-s{seed}-{profile}"


def episode_path(task_id: str, seed: int, profile: str) -> Path:
    return ROOT / "episodes" / f"{episode_id(task_id, seed, profile)}.yaml"


def build_episode(task_id: str, seed: int, profile: str) -> dict[str, Any]:
    task_path = ROOT / "tasks" / task_id / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK.get(task_id, task.get("budget") or {}))
    limits.pop("max_usd", None)
    return {
        "episode_id": episode_id(task_id, seed, profile),
        "task": f"tasks/{task_id}/task.json",
        "agent": {
            "kind": "openai",
            "model": AGENT_MODEL,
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
        "tool_profile": profile,
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task.get("tools") or []),
        "seed": seed,
        "parallelism": 1,
    }


def ensure_episode(task_id: str, seed: int, profile: str, force: bool = False) -> Path:
    path = episode_path(task_id, seed, profile)
    if path.exists() and not force:
        return path
    spec = build_episode(task_id, seed, profile)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def matrix_slots(seeds: tuple[int, ...] = SEEDS) -> list[dict[str, Any]]:
    return [
        {"task_id": task, "seed": seed, "profile": profile}
        for task in TASKS
        for seed in seeds
        for profile in PROFILES
    ]


def run_dir_path(task_id: str, seed: int, profile: str, runs_root: Path | None = None) -> Path:
    root = runs_root or (ROOT / "runs")
    return root / episode_id(task_id, seed, profile)


def artifacts_complete(run_dir: Path) -> bool:
    if not run_dir.is_dir():
        return False
    for name in ARTIFACTS:
        path = run_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            return False
    return True


def artifact_status(task_id: str, seed: int, profile: str, runs_root: Path | None = None) -> dict[str, Any]:
    run_dir = run_dir_path(task_id, seed, profile, runs_root)
    present = {name: (run_dir / name).is_file() for name in ARTIFACTS}
    complete = artifacts_complete(run_dir)
    eval_status = None
    if (run_dir / "eval.json").is_file():
        try:
            ev = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
            eval_status = ev.get("status")
        except json.JSONDecodeError:
            eval_status = "unparseable"
    return {"run_id": episode_id(task_id, seed, profile), "complete": complete, "present": present, "eval_status": eval_status}


def run_seed(seed: int, force: bool = False, tasks: list[str] | None = None) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    results = []
    for slot in matrix_slots((seed,)):
        if tasks and slot["task_id"] not in tasks:
            continue
        path = ensure_episode(slot["task_id"], seed, slot["profile"])
        run_dir = run_dir_path(slot["task_id"], seed, slot["profile"])
        if artifacts_complete(run_dir) and not force:
            results.append({"run_id": episode_id(slot["task_id"], seed, slot["profile"]), "action": "skipped-existing"})
            continue
        result = run_episode(path, runs_dir=ROOT / "runs", force=force)
        results.append({
            "run_id": result.get("run_meta", {}).get("episode_id") or episode_id(slot["task_id"], seed, slot["profile"]),
            "action": "ran",
            "eval_status": (result.get("eval") or {}).get("status"),
            "score": (result.get("eval") or {}).get("score"),
        })
    return results


def summary_rows(seeds: tuple[int, ...] = SEEDS, runs_root: Path | None = None) -> list[dict[str, Any]]:
    return [artifact_status(s["task_id"], s["seed"], s["profile"], runs_root) for s in matrix_slots(seeds)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--seed", type=int, action="append", choices=(0, 1))
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(args.seed) if args.seed else SEEDS

    if args.generate_only or args.status:
        if not args.status:
            for seed in seeds:
                for task in args.task or TASKS:
                    for profile in PROFILES:
                        ensure_episode(task, seed, profile, force=args.force)
        rows = summary_rows(seeds)
        payload = {"rows": rows, "complete": sum(1 for r in rows if r["complete"]), "total": len(rows)}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if all(r["complete"] for r in rows) else 1

    all_results = []
    for seed in seeds:
        all_results.extend(run_seed(seed, force=args.force, tasks=args.task))
    rows = summary_rows(seeds)
    payload = {"results": all_results, "rows": rows, "complete": sum(1 for r in rows if r["complete"]), "total": len(rows)}
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if all(r["complete"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
