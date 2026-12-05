"""Audit every B1.4 acceptance repetition run.

The canonical nine-run audit lives in audit_acceptance.py. This script covers
the 27 fresh repetitions under runs/b1.4-acceptance and checks that each run has
the expected artifacts, trace events, tool coverage, remote-tool labels and
authoritative/null footprint fields. It is read-only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_ROOT.parent
BASE = CODE_ROOT / "runs" / "b1.4-acceptance"
REPORT_PATH = REPO_ROOT / "B1验收" / "复跑核对.json"
REQUIRED_ARTIFACTS = ("plan.json", "trace.jsonl", "eval.json", "run_meta.json")
REQUIRED_TRACE_TYPES = ("episode_start", "plan", "tool_call", "submit", "episode_end")
SECRET_VALUE = os.environ.get("DEEPSEEK_API_KEY", "")
SECRET_MARKERS = ("sk-", "Authorization:")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_trace(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def audit_run(
    episode_id: str, repetition: int, task_id: str, run_dir: Path | None = None
) -> dict[str, Any]:
    if run_dir is None:
        run_dir = BASE / f"rep-{repetition}" / episode_id
    artifacts = {name: (run_dir / name).is_file() for name in REQUIRED_ARTIFACTS}
    evaluation = load_json(run_dir / "eval.json") if artifacts["eval.json"] else None
    metadata = load_json(run_dir / "run_meta.json") if artifacts["run_meta.json"] else None
    trace = load_trace(run_dir / "trace.jsonl") if artifacts["trace.jsonl"] else []

    event_types = {event.get("type") for event in trace}
    tool_events = [event for event in trace if event.get("type") == "tool_call"]
    remote_events = [event for event in tool_events if event.get("remote_tool") is True]
    local_events = [event for event in tool_events if event.get("remote_tool") is not True]
    remote_calls = None if evaluation is None else evaluation.get("remote_tool_calls")
    remote_null = None if evaluation is None else evaluation.get("remote_server_footprint_null")

    texts = []
    for name in ("plan.json", "trace.jsonl", "run_meta.json"):
        path = run_dir / name
        if path.is_file():
            texts.append(path.read_text(encoding="utf-8"))
    secret_hits = [marker for marker in SECRET_MARKERS if any(marker in text for text in texts)]
    if SECRET_VALUE and len(SECRET_VALUE) >= 8 and any(SECRET_VALUE in text for text in texts):
        secret_hits.append("DEEPSEEK_API_KEY value")

    checks = {
        "artifacts_present": all(artifacts.values()),
        "eval_pass": evaluation is not None and evaluation.get("status") == "pass",
        "score_one": evaluation is not None and evaluation.get("score") == 1.0,
        "required_trace_events": all(name in event_types for name in REQUIRED_TRACE_TYPES),
        "plan_alignment_present": evaluation is not None and evaluation.get("plan_alignment") is not None,
        "remote_count_matches": remote_calls == len(remote_events),
        "remote_server_footprint_null": remote_null == len(remote_events),
        "remote_not_authoritative": all(
            event.get("authoritative") is False for event in remote_events
        ),
        "local_authoritative": all(
            event.get("authoritative") is True for event in local_events
        ),
        "no_secret_markers": not secret_hits,
    }
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "repetition": repetition,
        "run_status": None if metadata is None else metadata.get("status"),
        "eval_status": None if evaluation is None else evaluation.get("status"),
        "score": None if evaluation is None else evaluation.get("score"),
        "tool_calls": len(tool_events),
        "trace_events": len(trace),
        "tools": sorted({str(event.get("tool")) for event in tool_events}),
        "remote_tool_calls": len(remote_events),
        "local_tool_calls": len(local_events),
        "network_paths": [] if evaluation is None else evaluation.get("network_paths"),
        "artifacts": artifacts,
        "checks": checks,
        "secret_hits": secret_hits,
    }


def main() -> int:
    summary = load_json(BASE / "summary.json")
    episodes: dict[str, Any] = {}
    all_tools: set[str] = set()
    all_checks: list[bool] = []
    for episode_id, item in summary["episodes"].items():
        task_id = item["task_id"]
        runs = [
            audit_run(
                episode_id,
                record["repetition"],
                task_id,
                CODE_ROOT / record["run_dir"] if record.get("run_dir") else None,
            )
            for record in item["repetitions"]
        ]
        for run in runs:
            all_tools.update(run["tools"])
            all_checks.extend(run["checks"].values())
        episodes[episode_id] = {
            "task_id": task_id,
            "runs": runs,
            "all_checks_pass": all(all(run["checks"].values()) for run in runs),
            "tool_union": sorted({tool for run in runs for tool in run["tools"]}),
            "remote_tool_calls": sum(run["remote_tool_calls"] for run in runs),
        }

    report = {
        "source": str((BASE / "summary.json").relative_to(REPO_ROOT)).replace("\\", "/"),
        "run_count": sum(len(item["runs"]) for item in episodes.values()),
        "episode_count": len(episodes),
        "tools": sorted(all_tools),
        "all_checks_pass": all(all_checks),
        "episodes": episodes,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "run_count": report["run_count"],
                "episode_count": report["episode_count"],
                "tools": report["tools"],
                "all_checks_pass": report["all_checks_pass"],
                "report": str(REPORT_PATH),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
