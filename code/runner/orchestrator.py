"""Episode orchestrator: task -> agent loop -> tools -> trace -> eval."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from .agent import make_agent
from .config import ROOT, load_config, load_json
from .episode import Observation
from .eval import Evaluator
from .observe import TraceWriter, env_hash
from .tools import ToolRuntime


def _copy_initial(source: Path, target: Path) -> None:
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return
    for path in source.rglob("*"):
        if path.is_file():
            rel = path.relative_to(source)
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)


def _abs(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def run_episode(episode_path: str | Path, runs_dir: str | Path = ROOT / "runs", force: bool = False) -> dict[str, Any]:
    episode = load_config(_abs(episode_path))
    task = load_json(_abs(episode["task"]))

    episode_id = str(episode["episode_id"])
    run_dir = _abs(runs_dir) / episode_id
    if run_dir.exists():
        if not force:
            raise FileExistsError(f"{run_dir} exists; pass --force to rerun")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    workspace = run_dir / "workspace"
    _copy_initial(_abs(task["initial_state"]["source"]), workspace)

    trace = TraceWriter(run_dir, episode_id)
    ehash = env_hash()
    tools = ToolRuntime(workspace)
    plan_track = bool(task.get("plan_track", False))
    agent = make_agent(episode["agent"], tools.list_tools(), ROOT, plan_track=plan_track)

    limits = {**task.get("budget", {}), **episode.get("limits", {})}
    max_steps = int(limits.get("max_steps", 8))
    max_tool_calls = int(limits.get("max_tool_calls", 8))
    max_tokens = int(limits.get("max_tokens", 0) or 0)

    plan: dict[str, Any] | None = None
    plan_written = False
    step = 0
    tool_calls = 0
    tokens = 0
    status = "running"
    last_node: str | None = None

    trace.write({
        "type": "episode_start",
        "task_id": task["task_id"],
        "agent_kind": episode["agent"].get("kind", "scripted"),
        "env_hash": ehash,
        "measurement_location": "local_baremetal",
    })

    obs = Observation(kind="task", content=task["prompt"])

    while step < max_steps:
        step += 1
        t0 = time.perf_counter()
        action = agent.act(obs)
        agent_wall_ms = round((time.perf_counter() - t0) * 1000, 3)
        if action.usage:
            tokens += int(action.usage.get("total_tokens", 0) or 0)
        if max_tokens and tokens > max_tokens:
            trace.write({
                "type": "budget_exhausted", "step_id": step,
                "node_id": f"b{step}", "payload": {"tokens": tokens, "max_tokens": max_tokens},
                "status": "budget_exhausted",
            })
            status = "budget_exhausted"
            break

        if action.kind == "plan":
            if not plan_track:
                raise RuntimeError("agent returned a plan but task.plan_track is false")
            if step != 1:
                raise RuntimeError("plan must be the first action")
            plan = {
                "plan_id": f"{episode_id}-plan",
                "task_id": task["task_id"],
                "steps": action.steps,
                "edges": [[i, i + 1] for i in range(len(action.steps) - 1)],
                "source": "agent",
            }
            (run_dir / "plan.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            plan_written = True
            trace.write({
                "type": "plan", "step_id": step, "node_id": "plan-1",
                "payload": action.steps, "latency_ms": agent_wall_ms, "status": "ok",
            })
            last_node = "plan-1"
            obs = Observation(kind="plan_ack", content="plan recorded")
            continue

        if action.kind == "submit":
            trace.write({
                "type": "submit", "step_id": step, "node_id": f"n{step}",
                "parent_id": last_node, "payload": action.answer,
                "latency_ms": action.latency_ms if action.latency_ms is not None else agent_wall_ms,
                "status": "ok",
            })
            status = "submitted"
            break

        if action.kind == "tool_call":
            if plan_track and not plan_written:
                raise RuntimeError("plan_track requires a plan before the first tool call")
            if tool_calls >= max_tool_calls:
                status = "budget_exhausted"
                break

            if action.model:
                trace.write({
                    "type": "llm_call", "step_id": step, "node_id": f"l{step}",
                    "model": action.model, "latency_ms": action.latency_ms,
                    "usage": action.usage, "flops_est": None, "flops_method": None,
                    "status": "ok",
                })

            tool_calls += 1
            obs = tools.call(action.tool or "", action.args)
            trace.write({
                "type": "tool_call",
                "step_id": step,
                "node_id": f"n{step}",
                "parent_id": last_node,
                "tool": action.tool,
                "args": action.args,
                "status": obs.status,
                "latency_ms": obs.latency_ms,
                "bytes_in": obs.bytes_in,
                "bytes_out": obs.bytes_out,
                "cpu_pct": obs.cpu_pct,
                "rss_mb": obs.rss_mb,
                "gpu_mem_mb": obs.gpu_mem_mb,
                "exec_mode": "local_deterministic",
                "measurement_location": "local_baremetal",
                "env_hash": ehash,
                "error": obs.error,
                "content_len": len(obs.content),
                "content_preview": obs.content[:500],
            })
            last_node = f"n{step}"
            if obs.status != "ok":
                status = "tool_error"
                break
            obs = Observation(kind="tool_result", content=obs.content, error=obs.error)
            continue

        raise RuntimeError(f"unknown action kind: {action.kind!r}")

    if status == "running":
        status = "budget_exhausted" if step >= max_steps else "no_submit"

    evaluation = Evaluator(task.get("success_check", []), workspace).run()
    evaluation.update({
        "task_id": task["task_id"],
        "episode_id": episode_id,
        "plan_present": (run_dir / "plan.json").exists(),
        "status_detail": status,
    })
    (run_dir / "eval.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    meta = {
        "episode_id": episode_id,
        "task_id": task["task_id"],
        "host_id": "win-local",
        "host_role": "measurement",
        "measurement_location": "local_baremetal",
        "env_hash": ehash,
        "agent": episode["agent"],
        "limits": limits,
        "steps": step,
        "tool_calls": tool_calls,
        "tokens": tokens,
        "plan_present": plan_written,
        "status": status,
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    trace.write({
        "type": "episode_end", "status": status,
        "eval_status": evaluation["status"], "score": evaluation["score"],
    })

    return {
        "run_dir": str(run_dir),
        "status": status,
        "eval": evaluation,
        "steps": step,
        "tool_calls": tool_calls,
        "tokens": tokens,
    }
