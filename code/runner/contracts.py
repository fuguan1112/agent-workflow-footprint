"""Contract validation for task.json and episode.yaml.

The runner is deliberately strict about the fields it executes, but permissive
about optional metadata: A-stage v0.1 files and B1 v0.2 files must both load.
Unknown success-check types are rejected instead of silently treated as pass.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .tool_pool import PROFILES
from .user_simulator import GATE_MODES, resolve_policy
from .user_simulator import validate_policy

SUCCESS_CHECK_TYPES = {
    "file_equals",
    "file_sha256",
    "json_equals",
    "file_exists",
    "contains",
    "sql_assert",
    "http_state",
    "trace_assert",
    "pytest",
    "python",
}

SUCCESS_CHECK_REQUIRED: dict[str, tuple[str, ...]] = {
    "file_equals": ("path", "expected"),
    "file_sha256": ("path", "sha256"),
    "json_equals": ("path", "expected"),
    "file_exists": ("path",),
    "contains": ("path", "value"),
    "sql_assert": ("db", "sql", "expected"),
    "http_state": ("base_url", "path"),
    "trace_assert": ("event",),
    "pytest": ("path",),
    "python": ("module",),
}

BUDGET_KEYS = {
    "max_steps",
    "max_tool_calls",
    "max_tokens",
    "max_wall_s",
}

TASK_REQUIRED = ("task_id", "prompt", "tools", "success_check", "budget")
EPISODE_REQUIRED = ("episode_id", "task", "agent", "tools", "limits")
EPISODE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ContractError(ValueError):
    """A task or episode file violates the executable contract."""


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_budget(budget: Any, where: str) -> None:
    _need(isinstance(budget, dict), f"{where}.budget must be an object")
    for key in BUDGET_KEYS:
        if key not in budget:
            continue
        value = budget[key]
        _need(
            isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0,
            f"{where}.budget.{key} must be a non-negative number",
        )




def _check_planner(planner: Any, where: str) -> None:
    if planner is None:
        return
    _need(isinstance(planner, dict), f"{where}.planner must be an object")
    if "enabled" in planner:
        _need(isinstance(planner["enabled"], bool), f"{where}.planner.enabled must be boolean")
    if "stream" in planner:
        _need(isinstance(planner["stream"], bool), f"{where}.planner.stream must be boolean")


def _check_gate(episode: dict[str, Any], where: str) -> None:
    gate_mode = episode.get("gate_mode", "llm_user")
    _need(
        isinstance(gate_mode, str) and gate_mode in GATE_MODES,
        f"{where}.gate_mode must be one of auto/scripted_user/llm_user/human",
    )
    policy_id = episode.get("gate_policy_id")
    if policy_id is not None:
        _need(
            _non_empty_str(policy_id),
            f"{where}.gate_policy_id must be a non-empty string",
        )
    if gate_mode in {"scripted_user", "llm_user"} or policy_id is not None:
        chosen = policy_id or "lenient"
        try:
            resolve_policy(chosen)
        except ValueError as exc:
            raise ContractError(f"{where}.gate_policy_id: {exc}") from exc
    gate_policy = episode.get("gate_policy")
    if gate_policy is not None:
        try:
            validate_policy(gate_policy, f"{where}.gate_policy")
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    gate_llm = episode.get("gate_llm")
    if gate_llm is not None:
        _need(isinstance(gate_llm, dict), f"{where}.gate_llm must be an object")
        for key in ("base_url", "model", "api_key_env"):
            if key in gate_llm:
                _need(
                    _non_empty_str(gate_llm[key]),
                    f"{where}.gate_llm.{key} must be a non-empty string",
                )
        if "temperature" in gate_llm:
            value = gate_llm["temperature"]
            _need(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and 0.0 <= value <= 2.0,
                f"{where}.gate_llm.temperature must be in [0, 2]",
            )
        if "max_tokens" in gate_llm:
            value = gate_llm["max_tokens"]
            _need(
                isinstance(value, int) and not isinstance(value, bool) and value > 0,
                f"{where}.gate_llm.max_tokens must be a positive integer",
            )


def _check_success_check(checks: Any, where: str) -> None:
    _need(isinstance(checks, list), f"{where}.success_check must be an array")
    for index, check in enumerate(checks):
        prefix = f"{where}.success_check[{index}]"
        _need(isinstance(check, dict), f"{prefix} must be an object")
        kind = check.get("type")
        _need(_non_empty_str(kind), f"{prefix}.type must be a non-empty string")
        if kind not in SUCCESS_CHECK_TYPES:
            raise ContractError(
                f"{prefix}.type is unknown: {kind!r}; allowed={sorted(SUCCESS_CHECK_TYPES)}"
            )
        for field in SUCCESS_CHECK_REQUIRED[kind]:
            _need(field in check, f"{prefix}.{field} is required for type={kind}")
        for field in ("path", "db", "base_url", "module"):
            if field in check:
                _need(_non_empty_str(check[field]), f"{prefix}.{field} must be a non-empty string")
        if kind == "file_sha256":
            digest = check.get("sha256")
            _need(
                isinstance(digest, str) and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None,
                f"{prefix}.sha256 must be a 64-character hex digest",
            )
        if kind == "http_state":
            _need(
                any(key in check for key in ("expected", "expected_subset", "expected_status")),
                f"{prefix} needs expected, expected_subset or expected_status",
            )
            if "expected_subset" in check:
                _need(isinstance(check["expected_subset"], dict), f"{prefix}.expected_subset must be an object")
            if "headers" in check:
                _need(isinstance(check["headers"], dict), f"{prefix}.headers must be an object")
        if kind == "trace_assert":
            _need(_non_empty_str(check.get("event")), f"{prefix}.event must be a non-empty string")
            if "where" in check:
                _need(isinstance(check["where"], dict), f"{prefix}.where must be an object")
            for key in ("min_count", "max_count"):
                if key in check:
                    _need(
                        isinstance(check[key], int) and not isinstance(check[key], bool) and check[key] >= 0,
                        f"{prefix}.{key} must be a non-negative integer",
                    )


def validate_task(task: Any, *, source: str | Path | None = None) -> dict[str, Any]:
    """Validate a task object and return it unchanged when valid."""

    where = f"task({source})" if source is not None else "task"
    _need(isinstance(task, dict), f"{where} must be a JSON object")
    for key in TASK_REQUIRED:
        _need(key in task, f"{where}.{key} is required")

    _need(_non_empty_str(task.get("task_id")), f"{where}.task_id must be a non-empty string")
    _need(_non_empty_str(task.get("prompt")), f"{where}.prompt must be a non-empty string")

    version = task.get("version", "0.1")
    _need(_non_empty_str(version), f"{where}.version must be a non-empty string")

    tools = task.get("tools")
    _need(isinstance(tools, list) and bool(tools), f"{where}.tools must be a non-empty array")
    _need(
        all(_non_empty_str(name) for name in tools),
        f"{where}.tools entries must be non-empty strings",
    )
    _need(len(set(tools)) == len(tools), f"{where}.tools must not contain duplicates")

    plan_track = task.get("plan_track", False)
    _need(isinstance(plan_track, bool), f"{where}.plan_track must be a boolean")

    tool_profile = task.get("tool_profile")
    if tool_profile is not None:
        _need(
            tool_profile in PROFILES,
            f"{where}.tool_profile must be one of oracle/pool20/pool40",
        )

    _check_success_check(task.get("success_check"), where)
    _check_budget(task.get("budget"), where)

    initial_state = task.get("initial_state")
    if initial_state is not None:
        _need(isinstance(initial_state, dict), f"{where}.initial_state must be an object")
        if "source" in initial_state:
            _need(
                _non_empty_str(initial_state["source"]),
                f"{where}.initial_state.source must be a non-empty string",
            )

    tool_options = task.get("tool_options")
    if tool_options is not None:
        _need(isinstance(tool_options, dict), f"{where}.tool_options must be an object")
        _need(
            all(isinstance(value, dict) for value in tool_options.values()),
            f"{where}.tool_options values must be objects",
        )

    _check_planner(task.get("planner"), where)

    world = task.get("world")
    if world is not None:
        _need(isinstance(world, dict), f"{where}.world must be an object")
        services = world.get("services")
        if services is not None:
            _need(
                isinstance(services, list) and all(_non_empty_str(s) for s in services),
                f"{where}.world.services must be an array of strings",
            )

    failure_profile = task.get("failure_profile")
    if failure_profile is not None:
        _need(
            failure_profile in {"none", "task_native", "transient", "permanent"},
            f"{where}.failure_profile must be one of none/task_native/transient/permanent",
        )

    return task


def _check_episode_id(episode_id: Any) -> None:
    _need(_non_empty_str(episode_id), "episode.episode_id must be a non-empty string")
    _need(
        bool(EPISODE_ID_RE.fullmatch(episode_id)),
        "episode.episode_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$",
    )
    _need(".." not in episode_id, "episode.episode_id must not contain '..'")


def validate_episode(episode: Any, *, source: str | Path | None = None) -> dict[str, Any]:
    """Validate an episode object and return it unchanged when valid."""

    where = f"episode({source})" if source is not None else "episode"
    _need(isinstance(episode, dict), f"{where} must be a JSON object")
    for key in EPISODE_REQUIRED:
        _need(key in episode, f"{where}.{key} is required")

    _check_episode_id(episode.get("episode_id"))
    _need(_non_empty_str(episode.get("task")), f"{where}.task must be a non-empty string")

    agent = episode.get("agent")
    _need(isinstance(agent, dict), f"{where}.agent must be an object")
    _need(_non_empty_str(agent.get("kind")), f"{where}.agent.kind must be a non-empty string")
    if "stream" in agent:
        _need(isinstance(agent["stream"], bool), f"{where}.agent.stream must be boolean")

    tools = episode.get("tools")
    _need(isinstance(tools, list) and bool(tools), f"{where}.tools must be a non-empty array")
    _need(
        all(_non_empty_str(name) for name in tools),
        f"{where}.tools entries must be non-empty strings",
    )

    tool_profile = episode.get("tool_profile")
    if tool_profile is not None:
        _need(
            tool_profile in PROFILES,
            f"{where}.tool_profile must be one of oracle/pool20/pool40",
        )

    _check_gate(episode, where)

    limits = episode.get("limits")
    _need(isinstance(limits, dict), f"{where}.limits must be an object")
    for key, value in limits.items():
        if key.startswith("max_"):
            _need(
                isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0,
                f"{where}.limits.{key} must be a non-negative number",
            )

    _check_planner(episode.get("planner"), where)

    engine_metrics = episode.get("engine_metrics")
    if engine_metrics is not None:
        _need(isinstance(engine_metrics, dict), f"{where}.engine_metrics must be an object")
        if "enabled" in engine_metrics:
            _need(
                isinstance(engine_metrics["enabled"], bool),
                f"{where}.engine_metrics.enabled must be boolean",
            )
        if "interval_ms" in engine_metrics:
            interval = engine_metrics["interval_ms"]
            _need(
                isinstance(interval, (int, float))
                and not isinstance(interval, bool)
                and interval > 0,
                f"{where}.engine_metrics.interval_ms must be a positive number",
            )
        for key in ("url", "base_url"):
            if key in engine_metrics and engine_metrics[key] is not None:
                _need(
                    _non_empty_str(engine_metrics[key]),
                    f"{where}.engine_metrics.{key} must be a non-empty string",
                )

    tool_options = episode.get("tool_options")
    if tool_options is not None:
        _need(isinstance(tool_options, dict), f"{where}.tool_options must be an object")
        _need(
            all(isinstance(value, dict) for value in tool_options.values()),
            f"{where}.tool_options values must be objects",
        )

    sampling = episode.get("sampling")
    if sampling is not None:
        _need(isinstance(sampling, dict), f"{where}.sampling must be an object")
        if "hz" in sampling:
            hz = sampling["hz"]
            _need(
                isinstance(hz, (int, float)) and not isinstance(hz, bool) and 0 < hz <= 200,
                f"{where}.sampling.hz must be in (0, 200]",
            )

    gate_mode = episode.get("gate_mode", "llm_user")
    _need(
        isinstance(gate_mode, str) and gate_mode in GATE_MODES,
        f"{where}.gate_mode must be one of {'/'.join(GATE_MODES)}",
    )
    gate_policy_id = episode.get("gate_policy_id")
    if gate_mode in {"scripted_user", "llm_user"}:
        if gate_policy_id is None:
            gate_policy_id = "lenient"
        _need(
            _non_empty_str(gate_policy_id),
            f"{where}.gate_policy_id must be a non-empty string",
        )
        try:
            resolve_policy(str(gate_policy_id))
        except ValueError as exc:
            raise ContractError(
                f"{where}.gate_policy_id is invalid: {exc}"
            ) from exc
    elif gate_policy_id is not None:
        _need(
            _non_empty_str(gate_policy_id),
            f"{where}.gate_policy_id must be a non-empty string when provided",
        )
    gate_llm = episode.get("gate_llm")
    if gate_llm is not None:
        _need(isinstance(gate_llm, dict), f"{where}.gate_llm must be an object")
        for key in ("base_url", "model", "api_key_env"):
            if key in gate_llm:
                _need(
                    _non_empty_str(gate_llm[key]),
                    f"{where}.gate_llm.{key} must be a non-empty string",
                )
        if "temperature" in gate_llm:
            value = gate_llm["temperature"]
            _need(
                isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0,
                f"{where}.gate_llm.temperature must be a non-negative number",
            )
        if "max_tokens" in gate_llm:
            value = gate_llm["max_tokens"]
            _need(
                isinstance(value, int) and not isinstance(value, bool) and value > 0,
                f"{where}.gate_llm.max_tokens must be a positive integer",
            )

    return episode
