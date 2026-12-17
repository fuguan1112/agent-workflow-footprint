"""Audit the nine canonical B1 runs against the B1.4 acceptance checklist.

This script is read-only.  It validates task and episode contracts, checks the
five expected artifacts, inspects plan/trace/evaluation/metadata, and reports
tool coverage, remote-tool labels, authoritative flags and null-versus-zero
footprint fields.  It writes a JSON report under B1验收/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_ROOT.parent
RUNS_ROOT = CODE_ROOT / "runs"
REPORT_PATH = REPO_ROOT / "B1验收" / "验收核对.json"
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from runner.contracts import validate_episode, validate_task  # noqa: E402
from run_layout import resolve_run_dir  # noqa: E402

CANONICAL_EPISODES = [
    "dr-001-deepseek-03",
    "data-reconciliation-002-deepseek-02",
    "data-reconciliation-003-deepseek-01",
    "code-repair-001-deepseek-02",
    "code-repair-002-deepseek-01",
    "code-repair-003-deepseek-02",
    "customer-tickets-001-deepseek-02",
    "customer-tickets-002-deepseek-02",
    "customer-tickets-003-deepseek-01",
]
REQUIRED_RUN_ARTIFACTS = ["plan.json", "trace.jsonl", "eval.json", "run_meta.json"]
REQUIRED_TRACE_TYPES = ["episode_start", "plan", "tool_call", "submit", "episode_end"]
FOOTPRINT_FIELDS = [
    "cpu_ms",
    "cpu_pct",
    "rss_start_mb",
    "rss_peak_mb",
    "system_mem_used_mb",
    "gpu_mem_peak_mb",
    "gpu_util_pct",
    "duration_ms",
]
SECRET_VALUE = os.environ.get("DEEPSEEK_API_KEY", "")
SECRET_MARKERS = ["sk-", "Authorization:"]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_trace(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_values(events: list[dict[str, Any]], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        value = event.get(field)
        key = "null" if value is None else str(value)
        counts[key] = counts.get(key, 0) + 1
    return counts


def audit_one(episode_id: str) -> dict[str, Any]:
    run_dir = resolve_run_dir(RUNS_ROOT, episode_id)
    episode_path = CODE_ROOT / "episodes" / f"{episode_id}.yaml"
    episode = load_json(episode_path)
    task_path = (CODE_ROOT / str(episode["task"])).resolve()
    task = load_json(task_path)

    validation: dict[str, Any] = {"task": "pass", "episode": "pass"}
    try:
        validate_task(task, source=task_path)
    except Exception as exc:  # noqa: BLE001 - report the contract error verbatim
        validation["task"] = f"fail: {exc}"
    try:
        validate_episode(episode, source=episode_path)
    except Exception as exc:  # noqa: BLE001
        validation["episode"] = f"fail: {exc}"

    artifacts = {
        "task.json": task_path.is_file(),
        **{name: (run_dir / name).is_file() for name in REQUIRED_RUN_ARTIFACTS},
    }
    plan = load_json(run_dir / "plan.json") if artifacts["plan.json"] else None
    evaluation = load_json(run_dir / "eval.json") if artifacts["eval.json"] else None
    metadata = load_json(run_dir / "run_meta.json") if artifacts["run_meta.json"] else None
    trace = load_trace(run_dir / "trace.jsonl") if artifacts["trace.jsonl"] else []

    tool_calls = [event for event in trace if event.get("type") == "tool_call"]
    tool_names = sorted({str(event.get("tool")) for event in tool_calls})
    remote_calls = [event for event in tool_calls if event.get("remote_tool") is True]
    local_calls = [event for event in tool_calls if event.get("remote_tool") is not True]

    footprints: list[dict[str, Any]] = []
    for event in tool_calls:
        footprint = event.get("client_footprint")
        if isinstance(footprint, dict):
            footprints.append(footprint)
    null_counts: dict[str, int] = {}
    zero_counts: dict[str, int] = {}
    for field in FOOTPRINT_FIELDS:
        null_counts[field] = sum(1 for footprint in footprints if footprint.get(field) is None)
        zero_counts[field] = sum(1 for footprint in footprints if footprint.get(field) == 0)

    trace_text = (run_dir / "trace.jsonl").read_text(encoding="utf-8") if artifacts["trace.jsonl"] else ""
    plan_text = (run_dir / "plan.json").read_text(encoding="utf-8") if artifacts["plan.json"] else ""
    metadata_text = (
        (run_dir / "run_meta.json").read_text(encoding="utf-8") if artifacts["run_meta.json"] else ""
    )
    texts = (trace_text, plan_text, metadata_text)
    secret_hits = [marker for marker in SECRET_MARKERS if any(marker in text for text in texts)]
    if SECRET_VALUE and len(SECRET_VALUE) >= 8 and any(SECRET_VALUE in text for text in texts):
        secret_hits.append("environment value DEEPSEEK_API_KEY")

    event_counts: dict[str, int] = {}
    for event in trace:
        event_type = str(event.get("type"))
        event_counts[event_type] = event_counts.get(event_type, 0) + 1

    return {
        "episode_id": episode_id,
        "task_id": task.get("task_id"),
        "task_path": str(task_path.relative_to(CODE_ROOT)).replace("\\", "/"),
        "contract_validation": validation,
        "artifacts": artifacts,
        "plan": {
            "present": plan is not None,
            "source": None if plan is None else plan.get("source"),
            "steps": None if plan is None else len(plan.get("steps") or []),
            "edges": None if plan is None else len(plan.get("edges") or []),
        },
        "evaluation": {
            "status": None if evaluation is None else evaluation.get("status"),
            "score": None if evaluation is None else evaluation.get("score"),
            "checks": [] if evaluation is None else [
                {"name": check.get("name"), "passed": check.get("passed")}
                for check in evaluation.get("checks") or []
            ],
            "plan_alignment_present": evaluation is not None and isinstance(
                evaluation.get("plan_alignment"), dict
            ),
            "plan_relation": None if evaluation is None else evaluation.get("plan_relation"),
            "joint_outcome": None if evaluation is None else evaluation.get("joint_outcome"),
        },
        "metadata": {
            "status": None if metadata is None else metadata.get("status"),
            "model": None if metadata is None else metadata.get("model"),
            "limits": None if metadata is None else metadata.get("limits"),
            "tool_versions": None if metadata is None else metadata.get("tool_versions"),
            "measurement_location": None if metadata is None else metadata.get("measurement_location"),
            "seed_effective": None if metadata is None else metadata.get("seed_effective"),
            "sampling": None if metadata is None else metadata.get("sampling"),
            "tool_calls": None if metadata is None else metadata.get("tool_calls"),
            "steps": None if metadata is None else metadata.get("steps"),
            "workspace_end": None if metadata is None else metadata.get("workspace_end"),
        },
        "trace": {
            "events": len(trace),
            "event_counts": event_counts,
            "required_types_present": {name: name in event_counts for name in REQUIRED_TRACE_TYPES},
            "tool_calls": len(tool_calls),
            "tool_names": tool_names,
            "remote_tool_calls": len(remote_calls),
            "remote_authoritative_false": all(event.get("authoritative") is False for event in remote_calls),
            "remote_server_footprint_null": all(
                event.get("server_footprint") is None for event in remote_calls
            ),
            "local_authoritative_true": all(event.get("authoritative") is True for event in local_calls),
            "network_paths": count_values(tool_calls, "network_path"),
            "exec_modes": count_values(tool_calls, "exec_mode"),
        },
        "footprint": {
            "tool_nodes": len(footprints),
            "null_counts": null_counts,
            "zero_counts": zero_counts,
        },
        "secret_marker_hits": secret_hits,
    }


def main() -> int:
    report = {
        "generated_from": str(RUNS_ROOT),
        "episodes": [audit_one(episode_id) for episode_id in CANONICAL_EPISODES],
    }
    all_episodes = report["episodes"]
    tool_names = sorted({name for item in all_episodes for name in item["trace"]["tool_names"]})
    report["summary"] = {
        "episode_count": len(all_episodes),
        "all_contracts_valid": all(
            item["contract_validation"]["task"] == "pass"
            and item["contract_validation"]["episode"] == "pass"
            for item in all_episodes
        ),
        "all_artifacts_present": all(all(item["artifacts"].values()) for item in all_episodes),
        "all_eval_pass": all(item["evaluation"]["status"] == "pass" for item in all_episodes),
        "all_trace_required_types": all(
            all(item["trace"]["required_types_present"].values()) for item in all_episodes
        ),
        "all_plan_alignment_present": all(
            item["evaluation"]["plan_alignment_present"] for item in all_episodes
        ),
        "tool_names": tool_names,
        "mcp_tools_present": {
            "filesystem.mcp": "filesystem.mcp" in tool_names,
            "sqlite.mcp": "sqlite.mcp" in tool_names,
        },
        "remote_tool_episodes": [
            item["episode_id"] for item in all_episodes if item["trace"]["remote_tool_calls"] > 0
        ],
        "remote_authoritative_false": all(
            item["trace"]["remote_authoritative_false"]
            for item in all_episodes
            if item["trace"]["remote_tool_calls"] > 0
        ),
        "remote_server_footprint_null": all(
            item["trace"]["remote_server_footprint_null"]
            for item in all_episodes
            if item["trace"]["remote_tool_calls"] > 0
        ),
        "local_authoritative_true": all(
            item["trace"]["local_authoritative_true"]
            for item in all_episodes
            if item["trace"]["tool_calls"] > 0
        ),
        "gpu_zero_confusion": {
            item["episode_id"]: item["footprint"]["zero_counts"].get("gpu_mem_peak_mb", 0)
            for item in all_episodes
        },
        "secret_marker_hits": {
            item["episode_id"]: item["secret_marker_hits"]
            for item in all_episodes
            if item["secret_marker_hits"]
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report: {REPORT_PATH}")
    return 0 if report["summary"]["all_eval_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
