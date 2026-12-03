"""Episode orchestrator: task -> agent loop -> tools -> trace -> eval."""

from __future__ import annotations

import hashlib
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


def _sha16(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *{f"COM{i}" for i in range(1, 10)},
    *{f"LPT{i}" for i in range(1, 10)},
}


def _validate_episode_id(value: Any) -> str:
    """Reject separators, traversal and Windows device names before path use."""
    episode_id = str(value).strip()
    if not episode_id or episode_id in {".", ".."}:
        raise ValueError("episode_id must be a plain name")
    if any(ord(ch) < 32 for ch in episode_id):
        raise ValueError("episode_id contains control characters")
    if any(ch in episode_id for ch in '\\/:*?"<>|'):
        raise ValueError("episode_id contains a path separator or reserved character")
    if episode_id.endswith((" ", ".")):
        raise ValueError("episode_id must not end with a space or dot")
    if episode_id.split(".")[0].upper() in _RESERVED_NAMES:
        raise ValueError("episode_id is a reserved Windows device name")
    return episode_id


def run_episode(episode_path: str | Path, runs_dir: str | Path = ROOT / "runs", force: bool = False) -> dict[str, Any]:
    episode = load_config(_abs(episode_path))
    task = load_json(_abs(episode["task"]))

    episode_id = _validate_episode_id(episode["episode_id"])
    runs_root = _abs(runs_dir).resolve()
    run_dir = (runs_root / episode_id).resolve()
    if run_dir.parent != runs_root:
        raise ValueError("episode_id escapes the runs directory")
    if run_dir.exists():
        if not force:
            raise FileExistsError(f"{run_dir} exists; pass --force to rerun")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    workspace = run_dir / "workspace"
    initial_source = _abs(task["initial_state"]["source"])
    _copy_initial(initial_source, workspace)

    trace = TraceWriter(run_dir, episode_id)
    ehash = env_hash()
    seed = int(episode.get("seed", task.get("seed", 0)) or 0)
    agent_cfg = episode.get("agent", {})
    model = agent_cfg.get("model")
    model_version = agent_cfg.get("model_version")
    task_hash = _sha16(task)
    episode_hash = _sha16(episode)

    # task.json 是工具白名单的来源；episode.tools 只做一致性检查，不再被忽略。
    requested = task.get("tools")
    episode_tools = episode.get("tools")
    if requested is None:
        requested = episode_tools
    if requested is None:
        requested = []
    if episode_tools is not None and task.get("tools") is not None and set(episode_tools) != set(task.get("tools")):
        raise ValueError("task.tools and episode.tools differ")
    requested = list(dict.fromkeys(str(x) for x in requested))

    permissions = episode.get("permissions") or task.get("permissions") or {}
    tools = ToolRuntime(
        workspace,
        allowed=requested,
        initial_source=initial_source,
        permissions=permissions,
    )
    start_snapshot = tools.snapshot()
    plan_track = bool(task.get("plan_track", False))

    limits = {**task.get("budget", {}), **episode.get("limits", {})}
    max_steps = int(limits.get("max_steps", 8))
    max_tool_calls = int(limits.get("max_tool_calls", 8))
    max_tokens = int(limits.get("max_tokens", 0) or 0)
    max_usd = float(limits.get("max_usd", 0) or 0)

    pricing = episode.get("pricing") or task.get("pricing") or {}
    input_price = float(pricing.get("input_per_1m", 0) or 0)
    output_price = float(pricing.get("output_per_1m", 0) or 0)
    pricing_known = bool(pricing) and (input_price > 0 or output_price > 0)
    budget_enforced = not (max_usd > 0 and not pricing_known)

    plan: dict[str, Any] | None = None
    plan_written = False
    step = 0
    tool_calls = 0
    tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0
    status = "running"
    last_node: str | None = None
    error: dict[str, Any] | None = None

    trace.write({
        "type": "episode_start",
        "task_id": task["task_id"],
        "agent_kind": episode["agent"].get("kind", "scripted"),
        "model": model,
        "model_version": model_version,
        "seed": seed,
        "task_hash": task_hash,
        "episode_hash": episode_hash,
        "tools": requested,
        "tool_versions": tools.tool_versions(),
        "env_hash": ehash,
        "measurement_location": "local_baremetal",
    })
    if max_usd > 0 and not pricing_known:
        trace.write({
            "type": "budget_unenforced", "step_id": 0, "node_id": "budget",
            "payload": {"max_usd": max_usd, "reason": "no_pricing"},
            "status": "ok",
        })

    obs = Observation(kind="task", content=task["prompt"])

    try:
        agent = make_agent(episode["agent"], tools.list_tools(), ROOT, plan_track=plan_track)
        while step < max_steps:
            step += 1
            t0 = time.perf_counter()
            action = agent.act(obs)
            agent_wall_ms = round((time.perf_counter() - t0) * 1000, 3)

            usage = action.usage or {}
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
            prompt_tokens += pt
            completion_tokens += ct
            if action.usage:
                tokens += int(usage.get("total_tokens", 0) or (pt + ct))
            if pricing_known:
                cost_usd += pt / 1_000_000 * input_price + ct / 1_000_000 * output_price

            if max_tokens and tokens > max_tokens:
                trace.write({
                    "type": "budget_exhausted", "step_id": step,
                    "node_id": f"b{step}", "payload": {"reason": "token_limit", "tokens": tokens, "max_tokens": max_tokens},
                    "status": "budget_exhausted",
                })
                status = "budget_exhausted"
                break

            if max_usd > 0 and pricing_known and cost_usd >= max_usd:
                trace.write({
                    "type": "budget_exhausted", "step_id": step,
                    "node_id": f"b{step}", "payload": {"reason": "usd_limit", "cost_usd": round(cost_usd, 6), "max_usd": max_usd},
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
                    trace.write({
                        "type": "budget_exhausted", "step_id": step,
                        "node_id": f"b{step}", "payload": {"reason": "tool_call_limit", "tool_calls": tool_calls, "max_tool_calls": max_tool_calls},
                        "status": "budget_exhausted",
                    })
                    status = "budget_exhausted"
                    break

                if action.model:
                    trace.write({
                        "type": "llm_call", "step_id": step, "node_id": f"l{step}",
                        "model": action.model, "latency_ms": action.latency_ms,
                        "usage": action.usage, "flops_est": None, "flops_method": None,
                        "cost_usd": round(cost_usd, 6) if pricing_known else None,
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
                    "resource_scope": obs.resource_scope,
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
    except Exception as exc:  # noqa: BLE001 - a failed episode is still evidence
        error = {"error_class": type(exc).__name__, "error_message": str(exc)}
        status = "error"
        trace.write({
            "type": "error", "step_id": step, "node_id": f"b{step}",
            "error_class": error["error_class"], "message": error["error_message"],
            "status": "error",
        })

    if status == "running":
        if step >= max_steps:
            trace.write({
                "type": "budget_exhausted", "step_id": step,
                "node_id": f"b{step}", "payload": {"reason": "step_limit", "steps": step, "max_steps": max_steps},
                "status": "budget_exhausted",
            })
            status = "budget_exhausted"
        else:
            status = "no_submit"

    if error is not None:
        evaluation: dict[str, Any] = {
            "status": "error",
            "score": 0.0,
            "checks": [],
            "error": f"{error['error_class']}: {error['error_message']}",
            "duration_ms": 0.0,
        }
    else:
        try:
            evaluation = Evaluator(task.get("success_check", []), workspace).run()
        except Exception as exc:  # noqa: BLE001 - keep the trace even if the checker breaks
            error = {"error_class": type(exc).__name__, "error_message": str(exc)}
            status = "error"
            evaluation = {
                "status": "error",
                "score": 0.0,
                "checks": [],
                "error": f"{error['error_class']}: {error['error_message']}",
                "duration_ms": 0.0,
            }

    evaluation.update({
        "task_id": task["task_id"],
        "episode_id": episode_id,
        "plan_present": (run_dir / "plan.json").exists(),
        "status_detail": status,
    })
    (run_dir / "eval.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    end_snapshot = tools.snapshot()
    meta = {
        "episode_id": episode_id,
        "task_id": task["task_id"],
        "seed": seed,
        "task_hash": task_hash,
        "episode_hash": episode_hash,
        "host_id": "win-local",
        "host_role": "measurement",
        "measurement_location": "local_baremetal",
        "env_hash": ehash,
        "model": model,
        "model_version": model_version,
        "model_version_note": "null = provider did not expose an immutable build id",
        "temperature": agent_cfg.get("temperature"),
        "tool_versions": tools.tool_versions(),
        "agent": episode["agent"],
        "tools": requested,
        "limits": limits,
        "steps": step,
        "tool_calls": tool_calls,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6) if pricing_known else None,
        "pricing": pricing if pricing_known else None,
        "budget_enforced": budget_enforced,
        "plan_present": plan_written,
        "workspace_start": start_snapshot,
        "workspace_end": end_snapshot,
        "resource_measurement": {
            "cpu": "process cpu_time delta / wall time, percent of one core",
            "rss": "process RSS",
            "gpu_mem": "process if NVML exposes it, else device-wide",
        },
        "status": status,
        "error": error,
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    trace.write({
        "type": "episode_end", "status": status,
        "eval_status": evaluation["status"], "score": evaluation["score"],
        "error_class": error["error_class"] if error else None,
    })

    return {
        "run_dir": str(run_dir),
        "status": status,
        "eval": evaluation,
        "steps": step,
        "tool_calls": tool_calls,
        "tokens": tokens,
        "cost_usd": round(cost_usd, 6) if pricing_known else None,
        "error": error,
    }
