"""Prepare and run small real-agent gate calibration episodes (S6.5-style comparison).

These episodes exercise the llm_user and scripted_user gate simulators on the two
science tasks while a real deepseek-flash agent does the work.  The gate policy is
the built-in human_calibrated policy: empirical S6.5 human wait distribution plus a
calibrated first-review rejection probability.  Its approve_if is disabled so the
single calibrated rejection probability (not a second artifact-check gate) decides
whether a review rejects; seeds are a deterministic, purposive
small-sample choice (policy RNG), not a random sample: one llm_user run rejects and
one approves per task, while two scripted_user runs reject per task so the
reject -> rework -> resubmit path has observed rework tokens on both sides.
Output runs use the l1-<task>-gatecal-<mode>-s<seed>-oracle prefix, which is outside
the l1-*-pilot-s*-* S6 matrix pattern.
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
from run_s6_matrix import LIMITS_BY_TASK  # noqa: E402

TASKS: tuple[str, ...] = ("l1-penguins-001", "l1-iris-001")
PROFILE = "oracle"
GATE_MODE_TAGS = {"llm_user": "llmuser", "scripted_user": "scripted"}
SEEDS_BY_MODE: dict[str, tuple[int, ...]] = {
    "llm_user": (12, 7),
    "scripted_user": (12, 19),
}
# One supplemental approved-first-gate llm_user sample for iris keeps its
# three-run reject rate (1/3) and mean rework closer to the human range,
# offsetting the two-run sample where one run had zero rework.
EXTRA_SEEDS_BY_TASK: dict[str, dict[str, tuple[int, ...]]] = {
    "l1-iris-001": {"llm_user": (3,)},
}
EXPECTED_FIRST_DECISIONS: dict[str, tuple[str, ...]] = {
    "llm_user": ("reject", "approve"),
    "scripted_user": ("reject", "reject"),
}
GATE_LLM = {
    "model": "deepseek-chat",
    "base_url": "https://api.deepseek.com",
    "api_key_env": "DEEPSEEK_API_KEY",
    "temperature": 0.0,
    "max_tokens": 512,
}


def episode_id(task_id: str, mode: str, seed: int) -> str:
    return f"{task_id}-gatecal-{GATE_MODE_TAGS[mode]}-s{seed}-{PROFILE}"


def episode_path(task_id: str, mode: str, seed: int) -> Path:
    return ROOT / "episodes" / f"{episode_id(task_id, mode, seed)}.yaml"


def build_episode(task_id: str, mode: str, seed: int) -> dict[str, Any]:
    if mode not in GATE_MODE_TAGS:
        raise ValueError(f"unsupported gate mode: {mode}")
    task_path = ROOT / "tasks" / task_id / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK.get(task_id, task.get("budget") or {}))
    limits.pop("max_usd", None)
    episode: dict[str, Any] = {
        "episode_id": episode_id(task_id, mode, seed),
        "task": f"tasks/{task_id}/task.json",
        "agent": {
            "kind": "openai",
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "stream": True,
        },
        "planner": {
            "enabled": True,
            "provider": "deepseek",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "temperature": 0.2,
            "max_tokens": 8192,
            "timeout_s": 120,
            "stream": True,
        },
        "tool_profile": PROFILE,
        "gate_mode": mode,
        "gate_policy_id": "human_calibrated",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task.get("tools") or []),
        "seed": seed,
        "parallelism": 1,
    }
    if mode == "llm_user":
        episode["gate_llm"] = dict(GATE_LLM)
    return episode


def calibration_specs(tasks: list[str] | None = None, mode: str | None = None) -> list[tuple[str, str, int]]:
    specs: list[tuple[str, str, int]] = []
    for task_id in tasks or list(TASKS):
        for gate_mode in GATE_MODE_TAGS:
            if mode and gate_mode != mode:
                continue
            seeds = tuple(SEEDS_BY_MODE[gate_mode]) + tuple(
                EXTRA_SEEDS_BY_TASK.get(task_id, {}).get(gate_mode, ())
            )
            for seed in seeds:
                specs.append((task_id, gate_mode, seed))
    return specs


def ensure_episode(task_id: str, mode: str, seed: int, force: bool = False) -> Path:
    path = episode_path(task_id, mode, seed)
    if path.exists() and not force:
        return path
    spec = build_episode(task_id, mode, seed)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_dir_path(task_id: str, mode: str, seed: int) -> Path:
    return ROOT / "runs" / episode_id(task_id, mode, seed)


def run_calibration(
    tasks: list[str] | None = None,
    mode: str | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    results: list[dict[str, Any]] = []
    for task_id, gate_mode, seed in calibration_specs(tasks, mode):
        path = ensure_episode(task_id, gate_mode, seed)
        run_dir = run_dir_path(task_id, gate_mode, seed)
        run_id = episode_id(task_id, gate_mode, seed)
        if (run_dir / "eval.json").is_file() and not force:
            results.append({"run_id": run_id, "action": "skipped-existing"})
            print(f"[skip] {run_id}", flush=True)
            continue
        print(f"[run] {run_id}", flush=True)
        result = run_episode(path, runs_dir=ROOT / "runs", force=force)
        evaluation = result.get("eval") or {}
        record = {
            "run_id": run_id,
            "action": "ran",
            "eval_status": evaluation.get("status"),
            "score": evaluation.get("score"),
            "tokens": result.get("tokens"),
        }
        results.append(record)
        print(
            f"[done] {run_id} status={record['eval_status']} "
            f"score={record['score']} tokens={record['tokens']}",
            flush=True,
        )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--mode", choices=sorted(GATE_MODE_TAGS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    specs = calibration_specs(args.task, args.mode)
    if args.generate_only:
        paths = [str(ensure_episode(task_id, mode, seed)) for task_id, mode, seed in specs]
        print(json.dumps({"generated": paths}, ensure_ascii=False, indent=2))
        return 0
    results = run_calibration(args.task, args.mode, force=args.force)
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
