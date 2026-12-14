"""Episode orchestrator: task -> agent loop -> tools -> trace -> eval."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from .agent import make_agent, tool_schemas
from .alignment import classify_outcome, compute_alignment, failure_summary, footprint_summary
from .config import ROOT, load_config, load_json
from .contracts import validate_episode, validate_task
from .episode import Action, Observation
from .eval import Evaluator
from .metrics import network_rtt_stats, stage_summary
from .observe import TraceWriter, env_hash
from .planner import Planner
from .provenance import git_commit_info
from .service_registry import ServiceRegistry, preflight_services
from .tools import ToolRuntime, build_registry, extract_initial_archive, snapshot_dir
from .tool_pool import MOCK_MANIFESTS, PROFILES, resolve_profile
from .user_simulator import summarize_gate_events

# Fallback only: task.budget and episode.limits should set an explicit budget.
# These defaults match the common B1 task size instead of silently truncating a
# long run at the old 8-step/8-call values.
DEFAULT_LIMITS: dict[str, Any] = {
    "max_steps": 20,
    "max_tool_calls": 25,
    "max_tokens": 0,
    "max_usd": 0.0,
}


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
    extract_initial_archive(target)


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
    if any(ch in episode_id for ch in '\\\\/:*?"<>|'):
        raise ValueError("episode_id contains a path separator or reserved character")
    if episode_id.endswith((" ", ".")):
        raise ValueError("episode_id must not end with a space or dot")
    if len(episode_id) > 100:
        raise ValueError("episode_id must be at most 100 characters")
    if episode_id.split(".")[0].upper() in _RESERVED_NAMES:
        raise ValueError("episode_id is a reserved Windows device name")
    return episode_id


def _unset_limit(value: Any) -> bool:
    """A limit of None or 0 means "not configured" for budget keys."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float)) and value == 0


def _merge_limits(
    task_budget: dict[str, Any] | None,
    episode_limits: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """task.budget is the ceiling; episode.limits may only tighten it.

    Missing values are filled from the other side and numeric values take the
    smaller of the two.  The chosen source of every key is recorded so a run
    can be audited without re-reading both configs.
    """
    merged: dict[str, Any] = dict(task_budget or {})
    sources: dict[str, str] = {key: "task" for key in merged}
    for key, value in (episode_limits or {}).items():
        if key not in merged:
            merged[key] = value
            sources[key] = "episode"
        elif _unset_limit(merged[key]):
            merged[key] = value
            sources[key] = "episode"
        elif _unset_limit(value):
            sources[key] = "task"
        elif isinstance(merged[key], (int, float)) and isinstance(value, (int, float)):
            merged[key] = min(merged[key], value)
            sources[key] = "min(task,episode)"
        else:
            sources[key] = "task"
    return merged, sources


def _host_settings(host_cfg: dict[str, Any]) -> tuple[str, str, str]:
    """Environment override > episode.host > local default."""
    host_id = os.environ.get("RUNNER_HOST_ID") or host_cfg.get("id") or "win-local"
    location = (
        os.environ.get("RUNNER_MEASUREMENT_LOCATION")
        or host_cfg.get("location")
        or "local_baremetal"
    )
    role = host_cfg.get("role") or "measurement"
    return str(host_id), str(location), str(role)


def _int_limit(limits: dict[str, Any], key: str, default: int) -> int:
    value = limits.get(key, default)
    if value is None:
        return default
    return int(value) or default


def _error_class(exc: BaseException) -> str:
    """Map provider stream breaks (IncompleteRead etc.) to one stable class."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, http.client.HTTPException):
            return "stream"
        current = current.__cause__ or current.__context__
    return type(exc).__name__


def run_episode(episode_path: str | Path, runs_dir: str | Path = ROOT / "runs", force: bool = False) -> dict[str, Any]:
    episode = load_config(_abs(episode_path))
    task = load_json(_abs(episode["task"]))
    validate_task(task)
    validate_episode(episode)

    episode_id = _validate_episode_id(episode["episode_id"])

    # task.json is the tool allowlist source; episode.tools only checks
    # consistency. A tool profile deterministically widens the declaration.
    corpus_tools = task.get("tools")
    episode_tools = episode.get("tools")
    if corpus_tools is None:
        corpus_tools = episode_tools
    if corpus_tools is None:
        corpus_tools = []
    tool_profile = str(
        episode.get("tool_profile") or task.get("tool_profile") or "oracle"
    )
    if tool_profile not in PROFILES:
        raise ValueError(f"unknown tool profile: {tool_profile!r}")
    core_tools = list(dict.fromkeys(str(x) for x in corpus_tools))
    requested = resolve_profile(core_tools, tool_profile)
    if task.get("tools") is not None and episode_tools is not None:
        episode_requested = resolve_profile(
            [str(x) for x in episode_tools], tool_profile
        )
        if set(episode_requested) != set(requested):
            raise ValueError("task.tools and episode.tools differ")
    requested = list(dict.fromkeys(requested))
    core_set = set(core_tools)
    distractor_tools = [name for name in requested if name not in core_set]
    profile_target = None if tool_profile == "oracle" else int(tool_profile[4:])
    tool_profile_spec = {
        "profile": tool_profile,
        "target_count": profile_target,
        "core_count": len(core_tools),
        "distractor_count": len(distractor_tools),
        "catalog_size": len(MOCK_MANIFESTS),
        "ordering": "core_then_sorted_distractor_catalog",
        "distractors": distractor_tools,
    }

    runs_root = _abs(runs_dir).resolve()
    run_dir = (runs_root / episode_id).resolve()
    if run_dir.parent != runs_root:
        raise ValueError("episode_id escapes the runs directory")
    preflight: dict[str, Any] = {}
    if run_dir.exists():
        if not force:
            raise FileExistsError(f"{run_dir} exists; pass --force to rerun")
        # Reclaim processes from the previous run before deleting its state.
        preflight = preflight_services(run_dir)
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    services = ServiceRegistry(run_dir / "service_registry.json", run_id=episode_id)

    workspace = run_dir / "workspace"
    initial_source = _abs(task["initial_state"]["source"])

    trace = TraceWriter(run_dir, episode_id)
    ehash = env_hash()
    seed = int(episode.get("seed", task.get("seed", 0)) or 0)
    gate_mode = str(episode.get("gate_mode") or "human")
    gate_policy_id: str | None = episode.get("gate_policy_id")
    gate_policy: dict[str, Any] | None = None
    gate_policy_version: str | None = None
    if gate_mode in {"scripted_user", "llm_user"}:
        from .user_simulator import resolve_policy, validate_policy
        custom_policy = episode.get("gate_policy")
        if custom_policy is not None:
            gate_policy = validate_policy(custom_policy, "episode.gate_policy")
            gate_policy_id = str(gate_policy_id) if gate_policy_id else "custom"
        else:
            gate_policy_id = str(gate_policy_id or "lenient")
            gate_policy = resolve_policy(gate_policy_id)
        gate_policy_version = gate_policy.get("version")
    else:
        gate_policy_id = str(gate_policy_id) if gate_policy_id else None
    gate_actor = "human" if gate_mode == "human" else ("auto" if gate_mode == "auto" else "simulator")
    gate_simulated = gate_mode != "human"
    gate_llm = episode.get("gate_llm") if isinstance(episode.get("gate_llm"), dict) else {}
    gate_options = {
        "mode": gate_mode,
        "policy_id": gate_policy_id,
        "policy": gate_policy,
        "checks": task.get("success_check", []),
        "trace_path": trace.path,
        "run_seed": seed,
        "task_prompt": task.get("prompt", ""),
        "llm_config": gate_llm,
    }
    agent_cfg = episode.get("agent", {})
    model = agent_cfg.get("model")
    configured_model_version = agent_cfg.get("model_version")
    resolved_model_version: str | None = configured_model_version
    task_hash = _sha16(task)
    episode_hash = _sha16(episode)
    host_id, measurement_location, host_role = _host_settings(episode.get("host") or {})
    plan_track = bool(task.get("plan_track", False))
    permissions = episode.get("permissions") or task.get("permissions") or {}

    limits, limits_sources = _merge_limits(task.get("budget"), episode.get("limits"))
    max_steps = _int_limit(limits, "max_steps", int(DEFAULT_LIMITS["max_steps"]))
    max_tool_calls = _int_limit(limits, "max_tool_calls", int(DEFAULT_LIMITS["max_tool_calls"]))
    max_tokens = int(limits.get("max_tokens", 0) or 0)
    max_usd = float(limits.get("max_usd", 0) or 0)
    effective_limits = {
        **limits,
        "max_steps": max_steps,
        "max_tool_calls": max_tool_calls,
        "max_tokens": max_tokens,
        "max_usd": max_usd,
    }
    for key in DEFAULT_LIMITS:
        limits_sources.setdefault(key, "default")

    pricing = episode.get("pricing") or task.get("pricing") or {}
    input_price = float(pricing.get("input_per_1m", 0) or 0)
    output_price = float(pricing.get("output_per_1m", 0) or 0)
    pricing_known = bool(pricing) and (input_price > 0 or output_price > 0)

    tool_options: dict[str, dict[str, Any]] = {}
    for source in (task.get("tool_options"), episode.get("tool_options")):
        if isinstance(source, dict):
            tool_options.update({
                str(name): dict(value)
                for name, value in source.items()
                if isinstance(value, dict)
            })
    registry = build_registry(
        workspace, initial_source, requested, tool_options, service_registry=services,
        gate_options=gate_options,
    )
    tool_versions = registry.tool_versions()
    manifests = registry.manifests()
    schema_list = tool_schemas([dict(manifests[name]) for name in requested])
    tool_schema_json = json.dumps(schema_list, ensure_ascii=False, sort_keys=True)
    tool_schema_sha256 = hashlib.sha256(tool_schema_json.encode("utf-8")).hexdigest()
    schema_chars = len(tool_schema_json)
    schema_tokens_est = int(round(schema_chars / 4))
    (run_dir / "tool_schema.json").write_text(
        tool_schema_json, encoding="utf-8", newline="\n",
    )

    sampling = episode.get("sampling") or {}
    task_planner = task.get("planner") or {}
    episode_planner = episode.get("planner") or {}
    planner_cfg = {
        **(task_planner if isinstance(task_planner, dict) else {}),
        **(episode_planner if isinstance(episode_planner, dict) else {}),
    }
    planner_enabled = bool(planner_cfg.get("enabled", False))
    planner_pricing: dict[str, Any] = {}
    if planner_enabled:
        configured_planner_pricing = planner_cfg.get("pricing")
        if isinstance(configured_planner_pricing, dict) and configured_planner_pricing:
            planner_pricing = configured_planner_pricing
        elif str(planner_cfg.get("model") or "") == str(model or ""):
            planner_pricing = pricing
    planner_input_price = float(planner_pricing.get("input_per_1m", 0) or 0)
    planner_output_price = float(planner_pricing.get("output_per_1m", 0) or 0)
    planner_pricing_known = (
        not planner_enabled
        or (bool(planner_pricing) and (planner_input_price > 0 or planner_output_price > 0))
    )
    cost_complete = pricing_known and planner_pricing_known
    budget_enforced = not (max_usd > 0 and not cost_complete)
    planner_result = None
    external_plan: dict[str, Any] | None = None
    plan_source = "agent"

    plan: dict[str, Any] | None = None
    plan_written = False
    step = 0
    tool_calls = 0
    tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0
    llm_calls = 0
    last_prompt_tokens = 0
    request_ids: list[str] = []
    status = "running"
    budget_reason: str | None = None
    last_node: str | None = None
    error: dict[str, Any] | None = None
    tools: ToolRuntime | None = None
    agent = None
    start_snapshot: dict[str, Any] = {}
    seed_sent = False

    def emit_llm_call(
        action: Any,
        step_no: int,
        parent_id: str | None,
        delta_cost: float | None,
        phase: str = "exec",
    ) -> bool:
        """Write one llm_call per real provider request (plan/tool batch/submit).

        Returns True when the action actually came from a model.  Queued
        tool_calls carry no model and are not separate requests.
        """
        nonlocal llm_calls, cost_usd, resolved_model_version, last_prompt_tokens
        if not getattr(action, "model", None):
            return False
        priced = delta_cost is not None
        llm_calls += 1
        request_id = getattr(action, "request_id", None)
        if request_id:
            request_ids.append(request_id)
        response_model = getattr(action, "response_model", None)
        fingerprint = getattr(action, "system_fingerprint", None)
        version = fingerprint or response_model
        if phase == "exec" and resolved_model_version is None and version:
            resolved_model_version = version
        if priced:
            cost_usd += round(float(delta_cost), 9)
        usage = action.usage or {}
        usage_raw = getattr(action, "usage_raw", None) or usage
        prompt_now = int(usage_raw.get("prompt_tokens") or 0)
        cached = None
        details = usage_raw.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            cached = int(details.get("cached_tokens") or 0)
        elif usage_raw.get("prompt_cache_hit_tokens") is not None:
            cached = int(usage_raw.get("prompt_cache_hit_tokens") or 0)
        cache_miss = None
        if usage_raw.get("prompt_cache_miss_tokens") is not None:
            cache_miss = int(usage_raw.get("prompt_cache_miss_tokens") or 0)
        elif cached is not None:
            cache_miss = max(0, prompt_now - cached)
        context_delta = prompt_now - last_prompt_tokens if prompt_now else None
        if prompt_now:
            last_prompt_tokens = prompt_now
        schema_chars = int(getattr(action, "schema_chars", 0) or 0)
        tools_count = int(getattr(action, "tools_count", 0) or 0)
        trace.write({
            "type": "llm_call",
            "step_id": step_no,
            "node_id": f"l{step_no}",
            "parent_id": parent_id,
            "phase": phase,
            "model": action.model,
            "model_version": version,
            "response_model": response_model,
            "system_fingerprint": fingerprint,
            "request_id": request_id,
            "latency_ms": action.latency_ms,
            "ttft_ms": getattr(action, "ttft_ms", None),
            "usage": usage,
            "usage_raw": usage_raw,
            "prompt_tokens": prompt_now or None,
            "completion_tokens": usage_raw.get("completion_tokens"),
            "total_tokens": usage_raw.get("total_tokens"),
            "cached_tokens": cached,
            "cache_miss_tokens": cache_miss,
            "cache_hit_ratio": (
                round(cached / prompt_now, 4)
                if cached is not None and prompt_now > 0 else None
            ),
            "context_delta_tokens": context_delta,
            "messages": getattr(action, "messages", None),
            "messages_sha256": getattr(action, "messages_sha256", None),
            "request_body_sha256": getattr(action, "request_body_sha256", None),
            "tools_count": tools_count,
            "schema_chars": schema_chars,
            "schema_tokens_est": round(schema_chars / 4) if schema_chars else 0,
            "schema_tokens_method": "chars_div_4_estimated",
            "max_tokens": getattr(action, "max_tokens", None),
            "temperature": getattr(action, "temperature", None),
            "finish_reason": getattr(action, "finish_reason", None),
            "truncated": bool(getattr(action, "truncated", False)),
            "flops_est": None,
            "flops_method": None,
            "cost_usd": round(float(delta_cost), 9) if priced else None,
            "cost_usd_cumulative": round(cost_usd, 9) if priced else None,
            "exec_mode": "provider_api",
            "measurement_location": measurement_location,
            "env_hash": ehash,
            "status": "ok",
        })
        return True

    trace.write({
        "type": "episode_start",
        "task_id": task["task_id"],
        "agent_kind": episode["agent"].get("kind", "scripted"),
        "model": model,
        "model_version": configured_model_version,
        "seed": seed,
        "task_hash": task_hash,
        "episode_hash": episode_hash,
        "host_id": host_id,
        "host_role": host_role,
        "measurement_location": measurement_location,
        "tool_profile": tool_profile,
        "tool_profile_spec": tool_profile_spec,
        "tools_core": core_tools,
        "tools_distractors": distractor_tools,
        "tools": requested,
        "tools_count": len(requested),
        "tool_versions": tool_versions,
        "tool_schema_json": tool_schema_json,
        "tool_schema_sha256": tool_schema_sha256,
        "schema_chars": schema_chars,
        "schema_tokens_est": schema_tokens_est,
        "schema_tokens_method": "chars_div_4_estimated",
        "env_hash": ehash,
        "plan_track": plan_track,
        "gate_mode": gate_mode,
        "gate_actor": gate_actor,
        "gate_policy_id": gate_policy_id,
        "gate_policy_version": gate_policy_version,
        "gate_simulated": gate_simulated,
        "gate_policy": gate_policy,
        "limits": effective_limits,
        "pricing": pricing if pricing_known else None,
        "permissions": permissions,
        "llm_calls": 0,
    })
    if preflight:
        trace.write({
            "type": "service_preflight",
            "checked": preflight.get("checked", 0),
            "alive": preflight.get("alive", []),
            "killed": preflight.get("killed", []),
            "port_release_failed": preflight.get("port_release_failed", []),
            "warnings": preflight.get("warnings", []),
            "status": "warning" if preflight.get("port_release_failed") else "ok",
        })
    if max_usd > 0 and not cost_complete:
        reason = "no_pricing" if not pricing_known else "planner_pricing_missing"
        trace.write({
            "type": "budget_unenforced", "step_id": 0, "node_id": "budget",
            "payload": {"max_usd": max_usd, "reason": reason},
            "status": "ok",
        })

    obs = Observation(kind="task", content=task["prompt"])

    try:
        _copy_initial(initial_source, workspace)
        tools = ToolRuntime(
            workspace,
            allowed=requested,
            initial_source=initial_source,
            permissions=permissions,
            registry=registry,
            sampling=sampling,
            measurement_location=measurement_location,
        )
        start_snapshot = tools.snapshot()

        if planner_enabled:
            planner = Planner(
                planner_cfg,
                tools.list_tools(),
                task_id=task["task_id"],
                episode_id=episode_id,
                prompt=task["prompt"],
                budget=effective_limits,
                pricing=planner_pricing if planner_pricing_known and planner_pricing else None,
            )
            planner_result = planner.plan()
            external_plan = planner_result.plan
            plan = external_plan
            plan_source = "planner"
            (run_dir / "plan.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            plan_written = True
            plan_usage = planner_result.usage or {}
            plan_prompt = int(plan_usage.get("prompt_tokens", 0) or 0)
            plan_completion = int(plan_usage.get("completion_tokens", 0) or 0)
            prompt_tokens += plan_prompt
            completion_tokens += plan_completion
            if planner_result.usage:
                tokens += int(
                    plan_usage.get("total_tokens", 0) or (plan_prompt + plan_completion)
                )
            trace.write({
                "type": "plan",
                "step_id": 0,
                "node_id": "plan-1",
                "phase": "plan",
                "plan_id": plan.get("plan_id"),
                "source": plan.get("source"),
                "planner_provider": planner_cfg.get("provider"),
                "planner_model": planner_cfg.get("model"),
                "payload": [step.get("action") for step in plan.get("steps", [])],
                "edges": plan.get("edges", []),
                "usage": planner_result.usage,
                "latency_ms": planner_result.latency_ms,
                "cost_usd": planner_result.cost_usd if planner_pricing_known else None,
                "parse_retries": planner_result.parse_retries,
                "status": "ok",
            })
            emit_llm_call(
                Action(
                    kind="plan",
                    usage=planner_result.usage,
                    usage_raw=planner_result.usage_raw or planner_result.usage,
                    latency_ms=planner_result.latency_ms,
                    ttft_ms=planner_result.ttft_ms,
                    model=planner_result.model,
                    request_id=planner_result.request_id,
                    response_model=planner_result.response_model,
                    system_fingerprint=planner_result.system_fingerprint,
                    messages=planner_result.messages,
                    messages_sha256=planner_result.messages_sha256,
                    request_body_sha256=planner_result.request_body_sha256,
                    tools_count=planner_result.tools_count,
                    schema_chars=planner_result.schema_chars,
                    max_tokens=planner_result.max_tokens,
                    temperature=planner_result.temperature,
                    finish_reason=planner_result.finish_reason,
                    truncated=planner_result.truncated,
                ),
                0,
                None,
                planner_result.cost_usd if planner_pricing_known else None,
                phase="plan",
            )
            last_node = "plan-1"
            if max_tokens and tokens > max_tokens:
                trace.write({
                    "type": "budget_exhausted", "step_id": 0,
                    "node_id": "b0", "payload": {"reason": "token_limit", "tokens": tokens, "max_tokens": max_tokens},
                    "status": "budget_exhausted",
                })
                status = "budget_exhausted"
                budget_reason = "token_limit"
            elif max_usd > 0 and cost_complete and cost_usd >= max_usd:
                trace.write({
                    "type": "budget_exhausted", "step_id": 0,
                    "node_id": "b0", "payload": {"reason": "usd_limit", "cost_usd": round(cost_usd, 6), "max_usd": max_usd},
                    "status": "budget_exhausted",
                })
                status = "budget_exhausted"
                budget_reason = "usd_limit"

        agent = make_agent(
            episode["agent"], tools.list_tools(), ROOT,
            plan_track=plan_track, seed=seed, external_plan=external_plan,
        )
        open_stages: dict[str, list[tuple[float, int]]] = {}
        while step < max_steps and status == "running":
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
            call_cost = pt / 1_000_000 * input_price + ct / 1_000_000 * output_price

            # Every real API request is traced, including calls that trip a
            # budget limit below; llm_call is the only place token/cost lives.
            emit_llm_call(action, step, last_node, call_cost if pricing_known else None)

            if max_tokens and tokens > max_tokens:
                trace.write({
                    "type": "budget_exhausted", "step_id": step,
                    "node_id": f"b{step}", "payload": {"reason": "token_limit", "tokens": tokens, "max_tokens": max_tokens},
                    "status": "budget_exhausted",
                })
                status = "budget_exhausted"
                budget_reason = "token_limit"
                break

            if max_usd > 0 and cost_complete and cost_usd >= max_usd:
                trace.write({
                    "type": "budget_exhausted", "step_id": step,
                    "node_id": f"b{step}", "payload": {"reason": "usd_limit", "cost_usd": round(cost_usd, 6), "max_usd": max_usd},
                    "status": "budget_exhausted",
                })
                status = "budget_exhausted"
                budget_reason = "usd_limit"
                break

            if action.kind == "plan":
                if not plan_track:
                    raise RuntimeError("agent returned a plan but task.plan_track is false")
                if external_plan is not None:
                    raise RuntimeError("executor tried to replace the planner's plan.json")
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
                if plan_track and not plan_written:
                    raise RuntimeError("plan_track requires plan.json before submit")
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
                    budget_reason = "tool_call_limit"
                    break

                action_args = action.args if isinstance(action.args, dict) else {}
                if action.tool == "gate.request":
                    trace.write({
                        "type": "human_gate_open",
                        "step_id": step,
                        "node_id": f"g{step}",
                        "parent_id": last_node,
                        "gate_id": str(action_args.get("gate_id") or ""),
                        "reason": str(action_args.get("reason") or "")[:500],
                        "timeout_s": action_args.get("timeout_s", 0),
                        "gate_mode": gate_mode,
                        "gate_actor": gate_actor,
                        "gate_policy_id": gate_policy_id,
                        "gate_policy_version": gate_policy_version,
                        "gate_simulated": gate_simulated,
                        "status": "pending",
                    })
                tool_calls += 1
                obs = tools.call(action.tool or "", action.args)
                tool_event = {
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
                    "client_footprint": obs.client_footprint,
                    "server_footprint": obs.server_footprint,
                    "authoritative": bool(obs.meta.get("authoritative", bool(obs.client_footprint))),
                    "network_rtt_ms": obs.network_rtt_ms,
                    "network_path": str(obs.meta.get("network_path") or ("local" if obs.meta.get("exec_mode") in {"local_deterministic", "mcp_stdio", "local_http"} else "remote")),
                    "server_instance": obs.meta.get("server_instance"),
                    "image_digest": obs.meta.get("image_digest"),
                    "remote_base_url": obs.meta.get("remote_base_url"),
                    "http_status": obs.meta.get("http_status"),
                    "server_processing_ms": obs.meta.get("server_processing_ms"),
                    "http_attempts": obs.meta.get("http_attempts") or [],
                    "remote_tool": bool(obs.meta.get("remote_tool", False)),
                    "exec_mode": str(obs.meta.get("exec_mode") or "local_deterministic"),
                    "measurement_location": measurement_location,
                    "failure_origin": obs.failure_origin,
                    "retryable": obs.retryable,
                    "attempt": obs.attempt,
                    "retry_count": obs.retry_count,
                    "idempotency_key": obs.idempotency_key,
                    "env_hash": ehash,
                    "error": obs.error,
                    "content_len": len(obs.content),
                    "content_preview": obs.content[:500],
                }
                if action.tool == "gate.request":
                    for key in (
                        "gate_id", "gate_mode", "gate_actor", "gate_policy_id",
                        "gate_policy_version", "gate_simulated", "gate_decision",
                        "gate_wait_ms", "gate_reject_reason",
                        "revision_count_after_reject", "gate_decision_file",
                        "gate_source", "planned_delay_ms", "request_index",
                        "approve_if_ok", "prompt_sha256", "llm_model",
                        "llm_temperature",
                    ):
                        tool_event[key] = obs.meta.get(key)
                trace.write(tool_event)
                if obs.status == "ok" and action.tool == "stage.mark":
                    try:
                        stage_payload = json.loads(obs.content)
                    except (TypeError, json.JSONDecodeError):
                        stage_payload = {}
                    stage_name = str(stage_payload.get("stage") or "")
                    stage_op = str(
                        stage_payload.get("stage_op")
                        or action_args.get("op")
                        or ""
                    )
                    if stage_name:
                        duration_ms: float | None = None
                        if stage_op == "start":
                            open_stages.setdefault(stage_name, []).append(
                                (time.perf_counter(), step)
                            )
                        elif stage_op == "end":
                            stack = open_stages.get(stage_name) or []
                            if stack:
                                started_at, _ = stack.pop()
                                duration_ms = round(
                                    (time.perf_counter() - started_at) * 1000, 3
                                )
                        trace.write({
                            "type": f"stage_{stage_op}" if stage_op in {"start", "end"} else "stage_mark",
                            "step_id": step,
                            "node_id": f"s{step}",
                            "parent_id": last_node,
                            "stage": stage_name,
                            "note": stage_payload.get("note"),
                            "stage_duration_ms": duration_ms,
                            "payload": stage_payload,
                            "status": "ok",
                        })
                if action.tool == "gate.request":
                    try:
                        gate_payload = json.loads(obs.content) if obs.status == "ok" else {}
                    except (TypeError, json.JSONDecodeError):
                        gate_payload = {}
                    gate_meta = obs.meta if isinstance(obs.meta, dict) else {}
                    gate_wait_ms = gate_payload.get("wait_ms", gate_meta.get("gate_wait_ms"))
                    trace.write({
                        "type": "human_gate_decision",
                        "step_id": step,
                        "node_id": f"g{step}",
                        "parent_id": last_node,
                        "gate_id": str(
                            gate_payload.get("gate_id")
                            or action_args.get("gate_id")
                            or ""
                        ),
                        "decision": gate_payload.get("decision", "error" if obs.status != "ok" else None),
                        "wait_ms": gate_wait_ms,
                        "gate_wait_ms": gate_wait_ms,
                        "planned_delay_ms": gate_payload.get(
                            "planned_delay_ms", gate_meta.get("planned_delay_ms")
                        ),
                        "timed_out": bool(gate_payload.get("timed_out", False)),
                        "by": gate_payload.get("by"),
                        "gate_mode": gate_payload.get("gate_mode", gate_meta.get("gate_mode", gate_mode)),
                        "gate_actor": gate_payload.get("gate_actor", gate_meta.get("gate_actor", gate_actor)),
                        "gate_policy_id": gate_payload.get(
                            "gate_policy_id", gate_meta.get("gate_policy_id", gate_policy_id)
                        ),
                        "gate_policy_version": gate_payload.get(
                            "gate_policy_version", gate_meta.get("gate_policy_version", gate_policy_version)
                        ),
                        "gate_simulated": bool(
                            gate_payload.get("gate_simulated", gate_meta.get("gate_simulated", gate_simulated))
                        ),
                        "gate_reject_reason": gate_payload.get(
                            "gate_reject_reason", gate_meta.get("gate_reject_reason")
                        ),
                        "revision_count_after_reject": gate_payload.get(
                            "revision_count_after_reject",
                            gate_meta.get("revision_count_after_reject"),
                        ),
                        "request_index": gate_payload.get("request_index", gate_meta.get("request_index")),
                        "approve_if_ok": gate_payload.get("approve_if_ok", gate_meta.get("approve_if_ok")),
                        "prompt_sha256": gate_payload.get("prompt_sha256", gate_meta.get("prompt_sha256")),
                        "llm_model": gate_payload.get("llm_model", gate_meta.get("llm_model")),
                        "llm_temperature": gate_payload.get(
                            "llm_temperature", gate_meta.get("llm_temperature")
                        ),
                        "gate_decision_file": gate_payload.get(
                            "gate_decision_file", gate_meta.get("gate_decision_file")
                        ),
                        "gate_source": gate_meta.get("gate_source"),
                        "error": obs.error,
                        "status": obs.status,
                    })
                for item in obs.meta.get("http_attempts") or []:
                    trace.write({
                        "type": "http_attempt",
                        "step_id": step,
                        "node_id": f"h{step}-{item.get('attempt')}",
                        "parent_id": f"n{step}",
                        "tool": action.tool,
                        "http_status": item.get("status"),
                        "attempt": item.get("attempt"),
                        "retry_count": max(0, int(item.get("attempt") or 1) - 1),
                        "network_rtt_ms": item.get("network_rtt_ms"),
                        "server_processing_ms": item.get("server_processing_ms"),
                        "failure_origin": item.get("failure_origin"),
                        "retryable": item.get("retryable"),
                        "idempotency_key": obs.idempotency_key,
                        "status": "ok" if item.get("status") == 200 else "error",
                    })
                last_node = f"n{step}"
                if obs.status != "ok":
                    # A failed tool is an observation, not a dead episode: the
                    # agent gets the error and may repair its call.
                    obs = Observation(
                        kind="tool_error",
                        content=obs.content,
                        error=obs.error,
                        status=obs.status,
                    )
                    continue
                obs = Observation(kind="tool_result", content=obs.content, error=obs.error)
                continue

            raise RuntimeError(f"unknown action kind: {action.kind!r}")
    except Exception as exc:  # noqa: BLE001 - a failed episode is still evidence
        error = {"error_class": _error_class(exc), "error_message": str(exc)}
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
            budget_reason = "step_limit"
        else:
            status = "no_submit"

    if status == "budget_exhausted" and error is None:
        error = {
            "error_class": "budget",
            "error_message": f"budget exhausted: {budget_reason or 'limit'}",
        }
        trace.write({
            "type": "error", "step_id": step, "node_id": f"b{step}",
            "error_class": error["error_class"], "message": error["error_message"],
            "status": "error",
        })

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
            evaluation = Evaluator(
                task.get("success_check", []), workspace,
                trace_path=trace.path, base_url_resolver=tools.base_url if tools is not None else None,
            ).run()
        except Exception as exc:  # noqa: BLE001 - keep the trace even if the checker breaks
            error = {"error_class": _error_class(exc), "error_message": str(exc)}
            status = "error"
            evaluation = {
                "status": "error",
                "score": 0.0,
                "checks": [],
                "error": f"{error['error_class']}: {error['error_message']}",
                "duration_ms": 0.0,
            }

    plan_present = (run_dir / "plan.json").exists()
    trace_events: list[dict[str, Any]] = []
    if trace.path.exists():
        for line in trace.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    trace_events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if planner_result is None:
        plan_cost: float | None = 0.0
    elif planner_pricing_known:
        plan_cost = planner_result.cost_usd
    else:
        plan_cost = None
    exec_cost = (
        round(max(cost_usd - float(plan_cost or 0.0), 0.0), 9)
        if pricing_known else None
    )
    alignment = compute_alignment(plan, trace_events)
    outcome = classify_outcome(str(evaluation.get("status") or "error"), plan_present, alignment)
    tool_call_events = [event for event in trace_events if event.get("type") == "tool_call"]
    remote_events = [event for event in tool_call_events if event.get("remote_tool")]
    network_paths = sorted({
        str(event.get("network_path")) for event in tool_call_events
        if event.get("network_path")
    })
    rtt_stats = network_rtt_stats(tool_call_events)
    stage_stats = stage_summary(trace_events)
    gate_summary = summarize_gate_events(
        trace_events,
        gate_mode=gate_mode,
        gate_policy_id=gate_policy_id,
        gate_simulated=gate_simulated,
        gate_actor=gate_actor,
    )
    evaluation.update({
        "task_id": task["task_id"],
        "episode_id": episode_id,
        "plan_present": plan_present,
        "plan_source": plan_source,
        "status_detail": status,
        "plan_alignment": alignment,
        **outcome,
        "footprint_summary": footprint_summary(trace_events),
        "failure_summary": failure_summary(trace_events),
        "remote_tool_calls": len(remote_events),
        "remote_server_footprint_null": sum(
            1 for event in remote_events if event.get("server_footprint") is None
        ),
        "network_paths": network_paths,
        "network_rtt_ms": None if rtt_stats is None else rtt_stats["p50"],
        "network_rtt_stats": rtt_stats,
        "stage_summary": stage_stats,
        "gate_mode": gate_summary["gate_mode"],
        "gate_policy_id": gate_summary["gate_policy_id"],
        "gate_actor": gate_summary["gate_actor"],
        "gate_simulated": gate_summary["gate_simulated"],
        "gate_wait_ms": gate_summary["gate_wait_ms"],
        "gate_decision": gate_summary["gate_decision"],
        "gate_reject_reason": gate_summary["gate_reject_reason"],
        "rejection_count": gate_summary["rejection_count"],
        "revision_count_after_reject": gate_summary["revision_count_after_reject"],
        "rework_tokens": gate_summary["rework_tokens"],
        "rework_llm_calls": gate_summary["rework_llm_calls"],
        "rework_tool_calls": gate_summary["rework_tool_calls"],
        "gate_summary": gate_summary,
        "cost": {
            "plan_usd": round(float(plan_cost), 9) if plan_cost is not None else None,
            "exec_usd": exec_cost,
            "total_usd": round(cost_usd, 9) if cost_complete else None,
            "complete": cost_complete,
        },
    })
    (run_dir / "eval.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    seed_sent = bool(getattr(agent, "seed_sent", False)) if agent is not None else False
    end_snapshot = tools.snapshot() if tools is not None else snapshot_dir(workspace)
    registry.close()
    service_shutdown = {
        "services": services.snapshot(),
        "port_release_failed": services.port_release_failures(),
    }
    trace.write({
        "type": "service_shutdown",
        "services": service_shutdown["services"],
        "port_release_failed": service_shutdown["port_release_failed"],
        "status": "warning" if service_shutdown["port_release_failed"] else "ok",
    })
    git_info = git_commit_info(ROOT)
    meta = {
        "episode_id": episode_id,
        "task_id": task["task_id"],
        "seed": seed,
        "seed_sent": seed_sent,
        "seed_effective": False,
        "seed_note": (
            "seed sent as a sampling hint; the provider does not guarantee "
            "deterministic repetition"
            if seed_sent
            else "no provider request carried a seed; this run is not reproducible via seed"
        ),
        "task_hash": task_hash,
        "episode_hash": episode_hash,
        "host_id": host_id,
        "host_role": host_role,
        "measurement_location": measurement_location,
        "env_hash": ehash,
        "model": model,
        "model_version": resolved_model_version,
        "model_version_note": (
            "from provider system_fingerprint or response.model"
            if resolved_model_version
            else "null = provider did not expose an immutable build id"
        ),
        "request_ids": request_ids,
        "temperature": agent_cfg.get("temperature"),
        "request_config": {
            "stream": bool(agent_cfg.get("stream", False)),
            "temperature": agent_cfg.get("temperature"),
            "max_tokens": agent_cfg.get("max_tokens"),
            "plan_max_tokens": planner_cfg.get("plan_max_tokens") if planner_enabled else None,
            "planner_stream": bool(planner_cfg.get("stream", False)) if planner_enabled else None,
            "planner_temperature": planner_cfg.get("temperature") if planner_enabled else None,
            "planner_max_tokens": planner_cfg.get("max_tokens") if planner_enabled else None,
        },
        "tool_versions": tool_versions,
        "agent": episode["agent"],
        "tools": requested,
        "tool_profile": tool_profile,
        "tool_profile_spec": tool_profile_spec,
        "tools_core": core_tools,
        "tools_distractors": distractor_tools,
        "tools_count": len(requested),
        "tool_schema_sha256": tool_schema_sha256,
        "schema_chars": schema_chars,
        "schema_tokens_est": schema_tokens_est,
        "schema_tokens_method": "chars_div_4_estimated",
        "limits": effective_limits,
        "limits_sources": limits_sources,
        "steps": step,
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": round(cost_usd, 6) if cost_complete else None,
        "pricing": pricing if pricing_known else None,
        "planner_pricing": (
            planner_pricing if planner_enabled and planner_pricing_known else None
        ),
        "cost_usd_complete": cost_complete,
        "budget_enforced": budget_enforced,
        "plan_present": plan_present,
        "workspace_start": start_snapshot,
        "workspace_end": end_snapshot,
        "network_rtt_ms": None if rtt_stats is None else rtt_stats["p50"],
        "network_rtt_stats": rtt_stats,
        "stage_summary": stage_stats,
        "gate_mode": gate_summary["gate_mode"],
        "gate_policy_id": gate_summary["gate_policy_id"],
        "gate_actor": gate_summary["gate_actor"],
        "gate_simulated": gate_summary["gate_simulated"],
        "gate_wait_ms": gate_summary["gate_wait_ms"],
        "gate_decision": gate_summary["gate_decision"],
        "gate_reject_reason": gate_summary["gate_reject_reason"],
        "rejection_count": gate_summary["rejection_count"],
        "revision_count_after_reject": gate_summary["revision_count_after_reject"],
        "rework_tokens": gate_summary["rework_tokens"],
        "rework_llm_calls": gate_summary["rework_llm_calls"],
        "rework_tool_calls": gate_summary["rework_tool_calls"],
        "gate_summary": gate_summary,
        "remote_tool_calls": len(remote_events),
        "remote_server_footprint_null": sum(
            1 for event in remote_events if event.get("server_footprint") is None
        ),
        "network_paths": network_paths,
        "sampling": sampling,
        "sampling_overhead_ms": (
            round(float(getattr(tools, "footprint_overhead_ms", 0.0) or 0.0), 3)
            if tools is not None else None
        ),
        "planner": planner_cfg if planner_enabled else None,
        "plan_source": plan_source,
        "plan_cost_usd": round(float(plan_cost), 9) if plan_cost is not None else None,
        "exec_cost_usd": exec_cost,
        "resource_measurement": {
            "cpu": "process-tree cpu_time delta / wall time, percent of one core",
            "rss": "process-tree RSS peak",
            "system_mem": "host used memory peak",
            "gpu_mem": "process if NVML exposes it, else device-wide; null when unavailable",
            "sampling_hz": "20-50 Hz background thread during each tool call",
            "authoritative_location": "local_baremetal",
        },
        "data_card": {
            "task_source": task.get("source"),
            "license": task.get("license"),
            "contains_personal_data": False,
            "contains_secrets": False,
        },
        "service_preflight": preflight,
        "services": service_shutdown["services"],
        "port_release_failed": service_shutdown["port_release_failed"],
        "git_commit": git_info["git_commit"],
        "git_commit_source": git_info["git_commit_source"],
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
        "llm_calls": llm_calls,
        "tokens": tokens,
        "cost_usd": round(cost_usd, 6) if cost_complete else None,
    })

    return {
        "run_dir": str(run_dir),
        "status": status,
        "eval": evaluation,
        "steps": step,
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "tokens": tokens,
        "cost_usd": round(cost_usd, 6) if cost_complete else None,
        "error": error,
    }
