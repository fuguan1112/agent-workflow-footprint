"""Generate episode configs for the S6.5 human-gate calibration.

Default grid: 2 research tasks x 2 anonymous approvers x 3 trials = 12
episodes. Agent and planner use the real deepseek models, gate_mode is human,
and the tool profile is oracle. This script only writes configs; it does not
run episodes or call models.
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

from runner.config import ROOT  # noqa: E402
from runner.contracts import validate_episode  # noqa: E402
from runner.human_gate import validate_operator_id  # noqa: E402

TASKS = ("l1-penguins-001", "l1-iris-001")
APPROVERS = ("H1", "H2")
TRIALS = (1, 2, 3)
AGENT_MODEL = "deepseek-flash"
PLANNER_MODEL = "deepseek-chat"
LIMITS_BY_TASK = {
    "l1-penguins-001": {"max_steps": 80, "max_tool_calls": 100, "max_tokens": 1200000},
    "l1-iris-001": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000},
}


def episode_id(task_id: str, approver: str, trial: int) -> str:
    return f"{task_id}-s65-{approver}-{trial:02d}"


def episode_path(
    task_id: str, approver: str, trial: int, out_dir: str | Path | None = None
) -> Path:
    base = Path(out_dir) if out_dir is not None else ROOT / "episodes"
    return base / f"{episode_id(task_id, approver, trial)}.yaml"


def build_episode(task_id: str, approver: str, trial: int) -> dict[str, Any]:
    if task_id not in LIMITS_BY_TASK:
        raise ValueError(f"unsupported S6.5 task: {task_id}")
    operator = validate_operator_id(approver)
    if not isinstance(trial, int) or isinstance(trial, bool) or trial < 1:
        raise ValueError("trial must be a positive integer")
    task_path = ROOT / "tasks" / task_id / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK[task_id])
    limits.pop("max_usd", None)
    return {
        "episode_id": episode_id(task_id, operator, trial),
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
        "tool_profile": "oracle",
        "gate_mode": "human",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task.get("tools") or []),
        "seed": 0,
        "parallelism": 1,
    }


def generate(
    tasks: tuple[str, ...] | list[str] | None = None,
    approvers: tuple[str, ...] | list[str] | None = None,
    trials: int = 3,
    out_dir: str | Path | None = None,
    force: bool = False,
) -> list[Path]:
    task_list = tuple(tasks) if tasks is not None else TASKS
    approver_list = tuple(approvers) if approvers is not None else APPROVERS
    if not task_list:
        raise ValueError("at least one task is required")
    if not approver_list:
        raise ValueError("at least one approver is required")
    if not isinstance(trials, int) or isinstance(trials, bool) or trials < 1:
        raise ValueError("trials must be a positive integer")
    paths: list[Path] = []
    for task_id in task_list:
        for approver in approver_list:
            for trial in range(1, trials + 1):
                path = episode_path(task_id, approver, trial, out_dir)
                if path.exists() and not force:
                    paths.append(path)
                    continue
                spec = build_episode(task_id, approver, trial)
                validate_episode(spec, source=path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=TASKS, default=None,
                        help="repeatable; default is all S6.5 tasks")
    parser.add_argument("--approver", action="append", default=None,
                        help="repeatable anonymous approver id; default H1 and H2")
    parser.add_argument("--trials", type=int, default=3, help="number of trials per task/approver")
    parser.add_argument("--out-dir", default=None, help="default: code/episodes")
    parser.add_argument("--force", action="store_true", help="overwrite existing configs")
    args = parser.parse_args(argv)
    try:
        paths = generate(
            tasks=args.task,
            approvers=args.approver,
            trials=int(args.trials),
            out_dir=args.out_dir,
            force=bool(args.force),
        )
    except ValueError as exc:
        parser.error(str(exc))
    for path in paths:
        print(path)
    print(f"{len(paths)} S6.5 episode configs ready; run them one at a time with watch_human_gate.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
