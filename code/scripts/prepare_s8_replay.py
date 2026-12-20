"""Build the S8 engine-replay bundle from S6 traces and the S5 schema probe.

Reads only the pre-registered S6 run directories and the S5 probe JSON.
Does not read .env, does not use the network, and never regenerates tool
schemas from current runner code: the historical episode_start schema is
validated by sha256 and shipped as-is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard

CODE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "s8_replay_bundle.v1"
EXPECTED_SELECTED = 24
EXPECTED_SWE = 12
EXPECTED_SCIENCE = 12
EXPECTED_STATUS = {"pass": 20, "fail": 2, "error": 2}
EXPECTED_LLM_CALLS = 465
EXPECTED_GROUPS = 12
EXPECTED_REAL_PACE = 4
PROFILES = ("oracle", "pool20", "pool40")
RUN_ID_RE = re.compile(r"^(?P<task>l1-.+?)-pilot-(?P<trial>s\d+)-(?P<profile>oracle|pool20|pool40)$")

SWE_RUN_IDS: tuple[str, ...] = (
    "l1-swe-001-pilot-s0-oracle",
    "l1-swe-001-pilot-s0-pool20",
    "l1-swe-001-pilot-s1-oracle",
    "l1-swe-002-pilot-s0-oracle",
    "l1-swe-002-pilot-s0-pool20",
    "l1-swe-002-pilot-s1-oracle",
    "l1-swe-003-pilot-s0-oracle",
    "l1-swe-003-pilot-s0-pool20",
    "l1-swe-003-pilot-s1-oracle",
    "l1-swe-004-pilot-s0-oracle",
    "l1-swe-004-pilot-s0-pool20",
    "l1-swe-004-pilot-s1-oracle",
)

SCIENCE_RUN_IDS: tuple[str, ...] = (
    "l1-gapminder-001-pilot-s0-oracle",
    "l1-gapminder-001-pilot-s0-pool20",
    "l1-iris-001-pilot-s0-oracle",
    "l1-iris-001-pilot-s0-pool20",
    "l1-iris-001-pilot-s1-oracle",
    "l1-penguins-001-pilot-s0-oracle",
    "l1-penguins-001-pilot-s0-pool20",
    "l1-penguins-001-pilot-s1-pool20",
    "l1-wine-001-pilot-s0-oracle",
    "l1-wine-001-pilot-s0-pool20",
    "l1-wine-001-pilot-s1-oracle",
    "l1-wine-001-pilot-s1-pool20",
)

SELECTED_RUN_IDS: tuple[str, ...] = SWE_RUN_IDS + SCIENCE_RUN_IDS
REAL_PACE_RUN_IDS: tuple[str, ...] = (
    "l1-penguins-001-pilot-s0-oracle",
    "l1-wine-001-pilot-s1-oracle",
    "l1-iris-001-pilot-s0-pool20",
    "l1-swe-002-pilot-s0-pool20",
)
SELECTION_RULES: tuple[str, ...] = (
    "SWE：每题固定 s0-oracle、s0-pool20、s1-oracle（4 题 × 3 = 12 条，全部 pass）。",
    "科研：按预注册清单取 12 条（8 pass + 2 fail + 2 error）：gapminder 取 s0-oracle/s0-pool20；iris 取 s0-oracle/s0-pool20/s1-oracle；penguins 取 s0-oracle/s0-pool20/s1-pool20（其 s1-oracle 为 0 次 llm_call，不可回放）；wine 取 s0-oracle/s0-pool20/s1-oracle/s1-pool20。",
    "评估状态以 eval.json 的 status（pass/fail/error）为准；不按结果临时换样。",
    "真实节奏 4 条固定为：l1-penguins-001-pilot-s0-oracle、l1-wine-001-pilot-s1-oracle、l1-iris-001-pilot-s0-pool20、l1-swe-002-pilot-s0-pool20。",
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_sha256(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_trace_ts(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z")


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_trace_events(path: Path, label: str) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        return [], [f"{label}: cannot read trace.jsonl: {exc}"]
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{label}: trace line {line_no}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(event, dict):
            errors.append(f"{label}: trace line {line_no}: event is not an object")
            continue
        events.append(event)
    return events, errors


def _parse_run_id(run_id: str) -> dict[str, str] | None:
    match = RUN_ID_RE.match(run_id)
    if match is None:
        return None
    task_id = match.group("task")
    return {
        "run_id": run_id,
        "task_id": task_id,
        "trial": match.group("trial"),
        "profile": match.group("profile"),
        "category": "swe" if task_id.startswith("l1-swe-") else "science",
    }


def _inspect_run(
    run_dir: Path, run_id: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    parsed = _parse_run_id(run_id)
    if parsed is None:
        return None, None, [f"{run_id}: run_id does not match required pattern"]
    if not run_dir.is_dir():
        return None, None, [f"{run_id}: run directory missing: {run_dir}"]
    eval_status = "missing"
    eval_path = run_dir / "eval.json"
    try:
        eval_data = _read_json(eval_path)
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{run_id}: cannot read eval.json: {exc}")
    else:
        if isinstance(eval_data, dict) and isinstance(eval_data.get("status"), str):
            eval_status = eval_data["status"]
        else:
            errors.append(f"{run_id}: eval.json has no string status")
    if eval_status not in ("pass", "fail", "error"):
        errors.append(f"{run_id}: unexpected eval status {eval_status!r}")

    events, trace_errors = _read_trace_events(run_dir / "trace.jsonl", run_id)
    errors.extend(trace_errors)
    starts = [event for event in events if event.get("type") == "episode_start"]
    schema_json: Any = None
    schema_sha: Any = None
    schema_list: list[Any] | None = None
    header_tools_count: Any = None
    if not starts:
        errors.append(f"{run_id}: no episode_start event; cannot recover tool schema")
    else:
        if len(starts) > 1:
            errors.append(f"{run_id}: multiple episode_start events ({len(starts)}); using the first")
        start = starts[0]
        schema_json = start.get("tool_schema_json")
        schema_sha = start.get("tool_schema_sha256")
        header_tools_count = start.get("tools_count")
        if not isinstance(schema_json, str) or not schema_json.strip():
            errors.append(f"{run_id}: episode_start missing tool_schema_json string")
        else:
            actual_sha = sha256_text(schema_json)
            if not isinstance(schema_sha, str) or actual_sha != schema_sha:
                errors.append(
                    f"{run_id}: tool_schema_sha256 mismatch (recorded={schema_sha!r}, actual={actual_sha})"
                )
            try:
                parsed_schema = json.loads(schema_json)
            except json.JSONDecodeError as exc:
                errors.append(f"{run_id}: tool_schema_json is not valid JSON: {exc.msg}")
            else:
                if not isinstance(parsed_schema, list):
                    errors.append(f"{run_id}: tool_schema_json must decode to a list")
                else:
                    schema_list = parsed_schema
                    if not _is_int(header_tools_count) or len(parsed_schema) != header_tools_count:
                        errors.append(
                            f"{run_id}: episode_start tools_count={header_tools_count!r} does not match schema length {len(parsed_schema)}"
                        )

    calls: list[dict[str, Any]] = []
    seq_values: list[int] = []
    ts_values: list[datetime] = []
    max_prompt_tokens: int | float | None = None
    for event in events:
        if event.get("type") != "llm_call":
            continue
        phase = event.get("phase")
        seq = event.get("seq")
        step_id = event.get("step_id")
        tools_count = event.get("tools_count")
        schema_chars = event.get("schema_chars")
        messages = event.get("messages")
        messages_sha = event.get("messages_sha256")
        ts = event.get("ts")
        label = f"{run_id} seq={seq!r}"
        if not isinstance(phase, str) or not phase:
            errors.append(f"{label}: missing phase")
            phase = ""
        if not _is_int(seq) or seq < 0:
            errors.append(f"{label}: invalid seq")
            seq_value = -1
        else:
            seq_value = int(seq)
        if not _is_int(tools_count) or tools_count < 0:
            errors.append(f"{label}: invalid tools_count")
            tools_count_value = 0
        else:
            tools_count_value = int(tools_count)
        if not _is_int(schema_chars) or schema_chars < 0:
            errors.append(f"{label}: invalid schema_chars")
            schema_chars_value = 0
        else:
            schema_chars_value = int(schema_chars)
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            errors.append(f"{label}: messages must be a non-empty list of message objects")
            messages_value: list[Any] = []
        else:
            messages_value = messages
        messages_sha_value = messages_sha if isinstance(messages_sha, str) else ""
        if messages_value:
            actual_msgs_sha = json_sha256(messages_value)
            if not isinstance(messages_sha, str) or messages_sha != actual_msgs_sha:
                errors.append(
                    f"{label}: messages_sha256 mismatch (recorded={messages_sha!r}, actual={actual_msgs_sha})"
                )
        elif not isinstance(messages_sha, str):
            errors.append(f"{label}: missing messages_sha256")
        if not isinstance(ts, str) or not ts.strip():
            errors.append(f"{label}: missing llm_call ts")
            ts_value = ""
        else:
            ts_value = ts
            try:
                ts_values.append(parse_trace_ts(ts_value))
            except ValueError:
                errors.append(f"{label}: invalid llm_call ts {ts_value!r}")
        tools_value: list[Any] | None = None
        if tools_count_value > 0:
            if schema_list is None:
                errors.append(f"{label}: tools_count>0 but tool schema is unavailable")
            else:
                tools_value = list(schema_list)
                if len(tools_value) != tools_count_value:
                    errors.append(
                        f"{label}: tools_count={tools_count_value} != episode_start schema length {len(tools_value)}"
                    )
        prompt_tokens = event.get("prompt_tokens")
        if isinstance(prompt_tokens, (int, float)) and not isinstance(prompt_tokens, bool):
            max_prompt_tokens = prompt_tokens if max_prompt_tokens is None else max(max_prompt_tokens, prompt_tokens)
        seq_values.append(seq_value)
        calls.append({
            "run_id": run_id,
            "phase": phase,
            "seq": seq_value,
            "step_id": step_id if _is_int(step_id) else None,
            "ts": ts_value,
            "messages": messages_value,
            "messages_sha256": messages_sha_value,
            "tools_count": tools_count_value,
            "schema_chars": schema_chars_value,
            "tools": tools_value,
        })
    if not calls:
        errors.append(f"{run_id}: no llm_call events in trace.jsonl")
    if len(set(seq_values)) != len(seq_values):
        errors.append(f"{run_id}: duplicate llm_call seq values")
    calls.sort(key=lambda item: item["seq"])
    if len(ts_values) >= 2 and any(b < a for a, b in zip(ts_values, ts_values[1:])):
        errors.append(f"{run_id}: llm_call ts is not non-decreasing in event order")

    detail = {
        **parsed,
        "eval_status": eval_status,
        "llm_calls": len(calls),
        "tools_count": header_tools_count if _is_int(header_tools_count) else None,
        "schema_chars": len(schema_json) if isinstance(schema_json, str) else None,
        "tool_schema_sha256": schema_sha if isinstance(schema_sha, str) else None,
        "max_prompt_tokens": max_prompt_tokens,
    }
    trace = {
        "run_id": run_id,
        "task_id": parsed["task_id"],
        "category": parsed["category"],
        "trial": parsed["trial"],
        "profile": parsed["profile"],
        "eval_status": eval_status,
        "tool_schema_json": schema_json if isinstance(schema_json, str) else "",
        "tool_schema_sha256": schema_sha if isinstance(schema_sha, str) else "",
        "tools_count": header_tools_count if _is_int(header_tools_count) else None,
        "llm_calls": len(calls),
        "calls": calls,
    }
    return trace, detail, errors


def _load_groups(probe_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    try:
        data = _read_json(probe_path)
    except (OSError, json.JSONDecodeError) as exc:
        return [], None, [f"probe: cannot read {probe_path}: {exc}"]
    if not isinstance(data, dict):
        return [], None, ["probe: top-level JSON must be an object"]
    probe_meta = {
        "source_file": probe_path.name,
        "sha256": sha256_text(probe_path.read_text(encoding="utf-8-sig")),
        "generated_at": data.get("generated_at"),
        "model": data.get("model"),
        "schema_max_tokens": data.get("schema_max_tokens"),
    }
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list):
        return [], probe_meta, ["probe: groups must be a list"]
    if len(raw_groups) != EXPECTED_GROUPS:
        errors.append(
            f"probe: expected {EXPECTED_GROUPS} groups, got {len(raw_groups)}"
        )
    groups: list[dict[str, Any]] = []
    task_profiles: dict[str, list[str]] = {}
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_groups):
        if not isinstance(raw, dict):
            errors.append(f"probe group[{index}]: not an object")
            continue
        group_id = raw.get("group_id")
        label = f"probe group {group_id!r}" if isinstance(group_id, str) else f"probe group[{index}]"
        task_id = raw.get("task_id")
        profile = raw.get("profile")
        tools_count = raw.get("tools_count")
        schema_chars = raw.get("schema_chars")
        schema_tokens_est = raw.get("schema_tokens_est")
        messages = raw.get("messages")
        messages_sha = raw.get("messages_sha256")
        schema_json = raw.get("tool_schema_json")
        schema_sha = raw.get("tool_schema_sha256")
        if not isinstance(group_id, str) or not group_id:
            errors.append(f"{label}: missing group_id")
            continue
        if group_id in seen_ids:
            errors.append(f"{label}: duplicate group_id")
        seen_ids.add(group_id)
        if not isinstance(task_id, str) or not task_id:
            errors.append(f"{label}: missing task_id")
            task_id = ""
        if profile not in PROFILES:
            errors.append(f"{label}: invalid profile {profile!r}")
        if not _is_int(tools_count) or tools_count < 0:
            errors.append(f"{label}: invalid tools_count")
            tools_count = 0
        if not _is_int(schema_chars) or schema_chars < 0:
            errors.append(f"{label}: invalid schema_chars")
            schema_chars = 0
        if not isinstance(schema_tokens_est, (int, float)) or isinstance(schema_tokens_est, bool):
            errors.append(f"{label}: invalid schema_tokens_est")
            schema_tokens_est = None
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            errors.append(f"{label}: messages must be a non-empty list of message objects")
            messages = []
        if isinstance(messages_sha, str) and messages:
            if messages_sha != json_sha256(messages):
                errors.append(f"{label}: messages_sha256 mismatch")
        else:
            errors.append(f"{label}: missing messages_sha256")
            messages_sha = ""
        tools_list: list[Any] | None = None
        if not isinstance(schema_json, str) or not schema_json.strip():
            errors.append(f"{label}: missing tool_schema_json string")
            schema_json = ""
        else:
            actual_schema_sha = sha256_text(schema_json)
            if not isinstance(schema_sha, str) or schema_sha != actual_schema_sha:
                errors.append(
                    f"{label}: tool_schema_sha256 mismatch (recorded={schema_sha!r}, actual={actual_schema_sha})"
                )
            try:
                parsed_schema = json.loads(schema_json)
            except json.JSONDecodeError as exc:
                errors.append(f"{label}: tool_schema_json invalid JSON: {exc.msg}")
            else:
                if not isinstance(parsed_schema, list):
                    errors.append(f"{label}: tool_schema_json must decode to a list")
                else:
                    tools_list = parsed_schema
                    if len(parsed_schema) != tools_count:
                        errors.append(
                            f"{label}: tools_count={tools_count} != schema length {len(parsed_schema)}"
                        )
                    if isinstance(schema_json, str) and len(schema_json) != schema_chars:
                        errors.append(
                            f"{label}: schema_chars={schema_chars} != tool_schema_json length {len(schema_json)}"
                        )
        if isinstance(schema_sha, str) and not schema_sha:
            schema_sha = ""
        groups.append({
            "group_id": group_id,
            "task_id": task_id,
            "profile": profile if isinstance(profile, str) else "",
            "tools_count": tools_count,
            "schema_chars": schema_chars,
            "schema_tokens_est": schema_tokens_est,
            "schema_tokens_method": raw.get("schema_tokens_method"),
            "messages": messages,
            "messages_sha256": messages_sha,
            "tools": tools_list,
            "tool_schema_json": schema_json,
            "tool_schema_sha256": schema_sha if isinstance(schema_sha, str) else "",
            "cold_requests": 1,
            "warm_repeats": 3,
        })
        task_profiles.setdefault(task_id, []).append(str(profile))
    if len(groups) != EXPECTED_GROUPS:
        errors.append(f"probe: valid group count expected {EXPECTED_GROUPS}, got {len(groups)}")
    if len(task_profiles) != 4:
        errors.append(f"probe: expected 4 tasks, got {len(task_profiles)}")
    for task_id, profiles in sorted(task_profiles.items()):
        if sorted(profiles) != sorted(PROFILES):
            errors.append(
                f"probe: task {task_id} profiles must be {list(PROFILES)}, got {sorted(profiles)}"
            )
    return groups, probe_meta, errors


def _scan_skipped(runs_dir: Path, selected_ids: set[str]) -> tuple[list[dict[str, Any]], int]:
    candidate_dirs = sorted(
        path
        for path in runs_dir.iterdir()
        if path.is_dir() and RUN_ID_RE.match(path.name) is not None
    ) if runs_dir.is_dir() else []
    skipped: list[dict[str, Any]] = []
    for path in candidate_dirs:
        if path.name in selected_ids:
            continue
        parsed = _parse_run_id(path.name)
        if parsed is None:
            continue
        eval_status: Any = None
        try:
            eval_data = _read_json(path / "eval.json")
            if isinstance(eval_data, dict):
                eval_status = eval_data.get("status")
        except (OSError, json.JSONDecodeError):
            pass
        llm_calls: Any = None
        try:
            events, _ = _read_trace_events(path / "trace.jsonl", path.name)
            llm_calls = sum(1 for event in events if event.get("type") == "llm_call")
        except OSError:
            pass
        if path.name == "l1-penguins-001-pilot-s1-oracle":
            reason = "not selected: 0 llm_call events (not replayable)"
        elif parsed["category"] == "swe" and parsed["trial"] == "s1" and parsed["profile"] == "pool20":
            reason = "not selected: SWE pre-registered sample uses s0-oracle, s0-pool20, s1-oracle"
        else:
            reason = "not selected: outside pre-registered S8 sample (pass/fail/error coverage already present)"
        skipped.append({
            **parsed,
            "eval_status": eval_status,
            "llm_calls": llm_calls,
            "reason": reason,
        })
    return skipped, len(candidate_dirs)


def prepare_bundle(runs_dir: str | Path, probe_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    runs_path = Path(runs_dir)
    probe = Path(probe_path)
    out_path = Path(out_dir)
    errors: list[str] = []
    if not runs_path.is_dir():
        errors.append(f"runs directory missing: {runs_path}")
    traces: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for run_id in SELECTED_RUN_IDS:
        trace, detail, run_errors = _inspect_run(runs_path / run_id, run_id)
        errors.extend(run_errors)
        if detail is not None:
            details.append(detail)
        if trace is not None:
            traces.append(trace)

    groups, probe_meta, group_errors = _load_groups(probe)
    errors.extend(group_errors)
    selected_ids = set(SELECTED_RUN_IDS)
    skipped, candidate_count = _scan_skipped(runs_path, selected_ids) if runs_path.is_dir() else ([], 0)

    status_counts = Counter(str(detail["eval_status"]) for detail in details)
    swe_count = sum(1 for detail in details if detail["category"] == "swe")
    science_count = sum(1 for detail in details if detail["category"] == "science")
    llm_calls = sum(int(detail["llm_calls"]) for detail in details)
    detail_ids = {str(detail["run_id"]) for detail in details}
    real_pace_present = [run_id for run_id in REAL_PACE_RUN_IDS if run_id in detail_ids]
    if len(details) != EXPECTED_SELECTED:
        errors.append(f"selected run count mismatch: expected {EXPECTED_SELECTED}, got {len(details)}")
    if swe_count != EXPECTED_SWE:
        errors.append(f"SWE run count mismatch: expected {EXPECTED_SWE}, got {swe_count}")
    if science_count != EXPECTED_SCIENCE:
        errors.append(f"science run count mismatch: expected {EXPECTED_SCIENCE}, got {science_count}")
    if dict(status_counts) != EXPECTED_STATUS:
        errors.append(
            f"eval status coverage mismatch: expected {EXPECTED_STATUS}, got {dict(sorted(status_counts.items()))}"
        )
    if llm_calls != EXPECTED_LLM_CALLS:
        errors.append(f"llm_call count mismatch: expected {EXPECTED_LLM_CALLS}, got {llm_calls}")
    if len(groups) != EXPECTED_GROUPS:
        errors.append(f"group count mismatch: expected {EXPECTED_GROUPS}, got {len(groups)}")
    if len(real_pace_present) != EXPECTED_REAL_PACE:
        errors.append(
            f"real-pace run count mismatch: expected {EXPECTED_REAL_PACE}, got {len(real_pace_present)}"
        )
    if len(traces) != len(SELECTED_RUN_IDS):
        errors.append(f"trace record count mismatch: expected {len(SELECTED_RUN_IDS)}, got {len(traces)}")

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "complete": not errors,
        "selected_runs": len(details),
        "swe": swe_count,
        "science": science_count,
        "status_counts": dict(sorted(status_counts.items())),
        "llm_calls": llm_calls,
        "groups": len(groups),
        "real_pace_runs": len(real_pace_present),
        "real_pace_run_ids": list(REAL_PACE_RUN_IDS),
        "selected_run_ids": list(SELECTED_RUN_IDS),
        "selected_run_details": details,
        "group_ids": [group["group_id"] for group in groups],
        "probe": probe_meta,
        "selection_rules": list(SELECTION_RULES),
        "candidate_runs": candidate_count,
        "skipped_runs": skipped,
        "files": {},
        "errors": errors,
    }
    out_path.mkdir(parents=True, exist_ok=True)
    traces_file = out_path / "traces.jsonl"
    groups_file = out_path / "groups.jsonl"
    if errors:
        traces_file.unlink(missing_ok=True)
        groups_file.unlink(missing_ok=True)
        (out_path / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
    traces_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in traces)
    groups_text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in groups)
    traces_file.write_text(traces_text, encoding="utf-8", newline="\n")
    groups_file.write_text(groups_text, encoding="utf-8", newline="\n")
    manifest["files"] = {
        "traces.jsonl": {"sha256": sha256_text(traces_text), "lines": len(traces)},
        "groups.jsonl": {"sha256": sha256_text(groups_text), "lines": len(groups)},
    }
    (out_path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _latest_probe(runs_path: Path) -> Path | None:
    calibration = runs_path / "_calibration"
    if not calibration.is_dir():
        return None
    candidates = sorted(
        path for path in calibration.glob("schema_probe_*.json") if not path.name.startswith("_")
    )
    return candidates[-1] if candidates else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir", default=str(CODE_ROOT / "runs"), help="S6 runs root (default: code/runs)"
    )
    parser.add_argument(
        "--probe", default=None, help="S5 schema probe JSON (default: latest schema_probe_*.json)"
    )
    parser.add_argument(
        "--out",
        default=str(CODE_ROOT / "runs" / "_s8" / "replay_bundle"),
        help="bundle output directory",
    )
    args = parser.parse_args(argv)
    runs_path = Path(args.runs_dir)
    probe_path = Path(args.probe) if args.probe else _latest_probe(runs_path)
    if probe_path is None:
        print("ERROR: no S5 schema probe found; pass --probe explicitly", file=sys.stderr)
        return 2
    manifest = prepare_bundle(runs_path, probe_path, Path(args.out))
    out_path = Path(args.out)
    print(f"wrote {out_path / 'manifest.json'}")
    print(
        f"selected_runs={manifest['selected_runs']} swe={manifest['swe']} science={manifest['science']} "
        f"status_counts={manifest['status_counts']} llm_calls={manifest['llm_calls']} "
        f"groups={manifest['groups']} real_pace_runs={manifest['real_pace_runs']} "
        f"errors={len(manifest['errors'])}"
    )
    if manifest["errors"]:
        for error in manifest["errors"][:100]:
            print(f"ERROR: {error}", file=sys.stderr)
        if len(manifest["errors"]) > 100:
            print(f"ERROR: ... and {len(manifest['errors']) - 100} more", file=sys.stderr)
        return 1
    print(f"wrote {out_path / 'traces.jsonl'} ({manifest['selected_runs']} traces, {manifest['llm_calls']} llm_calls)")
    print(f"wrote {out_path / 'groups.jsonl'} ({manifest['groups']} groups)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
