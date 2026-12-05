"""B1.4 acceptance driver: three fresh runs per episode.

The target is the task's semantic final state: model-authored free text in
ticket notes is excluded, while ticket fields, note counts, audit actions,
refunds and policy rows are included.  Raw workspace digests are also recorded
so byte-level and semantic stability can be compared.  Each run is fresh:
the CLI receives --force and its own runs directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
BASE = CODE_ROOT / "runs" / "b1.4-acceptance"
EPISODES = [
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
REPETITIONS = 3
MAX_ATTEMPTS = 2
SKIP_PARTS = {".git", "__pycache__", ".pytest_cache"}
CODE_TASK_FILES = {
    "code-repair-001": ["calc.py", "tests/test_calc.py"],
    "code-repair-002": [
        "api/client.py",
        "api/models.py",
        "tests/test_client.py",
        "out/payload.json",
    ],
    "code-repair-003": ["parser.py", "tests/test_parser.py"],
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def db_rows(db: Path, sql: str) -> list[list[Any]] | None:
    if not db.is_file():
        return None
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return [list(row) for row in connection.execute(sql).fetchall()]
    except sqlite3.Error:
        return None
    finally:
        connection.close()


def hashed_files(workspace: Path, *, exclude_ticket_state: bool) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(workspace.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(workspace).as_posix()
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if "pytest-cache-files" in rel:
            continue
        if rel.endswith((".db", ".sqlite", ".sqlite3")):
            continue
        if rel == "world/tickets/service.log":
            continue
        if exclude_ticket_state and rel == "world/tickets/state.json":
            continue
        try:
            result[rel] = sha256_hex(path.read_bytes())[:16]
        except OSError:
            result[rel] = "unreadable"
    return result


def file_digest(workspace: Path, relative: str) -> str | None:
    path = workspace / relative
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return "unreadable"
    if relative.endswith(".json"):
        try:
            data = canonical(json.loads(data.decode("utf-8"))).encode("utf-8")
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    else:
        data = data.replace(b"\r\n", b"\n")
    return sha256_hex(data)[:16]


def ticket_projection(workspace: Path) -> dict[str, Any] | None:
    path = workspace / "world" / "tickets" / "state.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    tickets = []
    for ticket_id, ticket in sorted(data.get("tickets", {}).items()):
        notes = ticket.get("notes") or []
        tickets.append(
            {
                "ticket_id": ticket_id,
                "priority": ticket.get("priority"),
                "status": ticket.get("status"),
                "notes_count": len(notes),
            }
        )
    audits = [
        {
            "entity_type": item.get("entity_type"),
            "entity_id": item.get("entity_id"),
            "action": item.get("action"),
        }
        for item in data.get("audit", [])
    ]
    refunds = [
        {
            "order_id": item.get("order_id"),
            "amount_cents": item.get("amount_cents"),
            "status": item.get("status"),
        }
        for item in data.get("refunds", [])
    ]
    return {"tickets": tickets, "audits": audits, "refunds": refunds}


def semantic_state(task_id: str, workspace: Path) -> str | None:
    if not workspace.is_dir():
        return None
    ticket_task = task_id.startswith("customer-tickets-")
    parts: dict[str, Any] = {"task_id": task_id}
    if task_id in CODE_TASK_FILES:
        parts["files"] = {
            relative: file_digest(workspace, relative)
            for relative in CODE_TASK_FILES[task_id]
        }
    elif not ticket_task:
        parts["files"] = hashed_files(workspace, exclude_ticket_state=False)

    if task_id == "dr-001":
        ledger = workspace / "data" / "ledger.db"
        if ledger.is_file():
            parts["ledger_sha256"] = sha256_hex(ledger.read_bytes())
        parts["finance_export"] = hashed_files(workspace, exclude_ticket_state=False).get(
            "data/finance_export.csv"
        )
    elif task_id == "data-reconciliation-002":
        parts["recon_rows"] = db_rows(
            workspace / "data" / "recon.db",
            "SELECT order_id, net_amount, status FROM recon ORDER BY order_id",
        )
        parts["source_counts"] = db_rows(
            workspace / "data" / "recon.db",
            "SELECT (SELECT COUNT(*) FROM orders), (SELECT COUNT(*) FROM payments), "
            "(SELECT COUNT(*) FROM refunds)",
        )
    elif task_id == "data-reconciliation-003":
        parts["ledger_rows"] = db_rows(
            workspace / "data" / "import.db",
            "SELECT entry_id, account, amount_cents, external_ref FROM ledger ORDER BY entry_id",
        )
        parts["import_log"] = db_rows(
            workspace / "data" / "import.db",
            "SELECT status, rows_attempted, rows_inserted FROM import_log ORDER BY attempt_id",
        )
        parts["incoming_count"] = db_rows(
            workspace / "data" / "import.db", "SELECT COUNT(*) FROM incoming"
        )
    elif task_id in {
        "customer-tickets-001",
        "customer-tickets-002",
        "customer-tickets-003",
    }:
        parts["ticket_state"] = ticket_projection(workspace)
        if task_id == "customer-tickets-002":
            policy = workspace / "world" / "policy.db"
            parts["approvals"] = db_rows(
                policy,
                "SELECT order_id, amount_cents, decision FROM approvals ORDER BY approval_id",
            )
            parts["refunds"] = db_rows(
                policy,
                "SELECT order_id, amount_cents, status FROM refunds ORDER BY refund_id",
            )
            parts["customers"] = db_rows(
                policy,
                "SELECT customer_id, balance_cents FROM customers ORDER BY customer_id",
            )
            parts["orders"] = db_rows(
                policy,
                "SELECT order_id, status FROM orders ORDER BY order_id",
            )
            parts["audit_log"] = db_rows(
                policy,
                "SELECT entity_type, entity_id, action FROM audit_log ORDER BY id",
            )

    return sha256_hex(canonical(parts).encode("utf-8"))[:16]


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_episode_task(episode_id: str) -> tuple[str, str]:
    episode_path = CODE_ROOT / "episodes" / f"{episode_id}.yaml"
    episode = load_json(episode_path)
    if episode is None:
        raise RuntimeError(f"cannot read episode {episode_path}")
    task_path = (CODE_ROOT / str(episode["task"])).resolve()
    task = load_json(task_path)
    if task is None:
        raise RuntimeError(f"cannot read task {task_path}")
    return str(task["task_id"]), str(task_path)


def trace_event_count(run_dir: Path) -> int | None:
    path = run_dir / "trace.jsonl"
    if not path.is_file():
        return None
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            count += 1
    return count


def run_once(
    episode_id: str, task_path: str, task_id: str, repetition: int, attempt: int
) -> dict[str, Any]:
    runs_dir = BASE / f"rep-{repetition}"
    run_dir = runs_dir / episode_id
    log_path = BASE / "logs" / f"{episode_id}-rep{repetition}-attempt{attempt}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "runner.cli",
        "run",
        "--episode",
        str(CODE_ROOT / "episodes" / f"{episode_id}.yaml"),
        "--runs-dir",
        str(runs_dir),
        "--force",
    ]
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            cwd=CODE_ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
        )
        exit_code = completed.returncode
        combined = (completed.stdout or "") + "\n" + (completed.stderr or "")
    except subprocess.TimeoutExpired as exc:
        exit_code = 124
        combined = f"TIMEOUT after {exc.timeout}s\n{exc.stdout or ''}\n{exc.stderr or ''}"
    duration_s = round(time.time() - started, 1)
    log_path.write_text(combined, encoding="utf-8")

    evaluation = load_json(run_dir / "eval.json")
    meta = load_json(run_dir / "run_meta.json")
    workspace = run_dir / "workspace"
    record: dict[str, Any] = {
        "episode_id": episode_id,
        "task_id": task_id,
        "repetition": repetition,
        "attempt": attempt,
        "run_dir": str(run_dir.relative_to(CODE_ROOT)).replace("\\", "/"),
        "started_at": utc_now(),
        "duration_s": duration_s,
        "exit_code": exit_code,
        "log": str(log_path.relative_to(CODE_ROOT)),
        "eval_status": None if evaluation is None else evaluation.get("status"),
        "score": None if evaluation is None else evaluation.get("score"),
        "run_status": None if meta is None else meta.get("status"),
        "tool_calls": None if meta is None else meta.get("tool_calls"),
        "steps": None if meta is None else meta.get("steps"),
        "trace_events": trace_event_count(run_dir),
        "plan_relation": None if evaluation is None else evaluation.get("plan_relation"),
        "joint_outcome": None if evaluation is None else evaluation.get("joint_outcome"),
        "workspace_end_digest": None
        if meta is None
        else (meta.get("workspace_end") or {}).get("digest"),
        "semantic_state": None,
    }
    try:
        record["semantic_state"] = semantic_state(task_id, workspace)
    except Exception as exc:  # keep a failed run as evidence instead of aborting the batch
        record["semantic_state"] = f"error:{type(exc).__name__}"
    record["passed"] = bool(exit_code == 0 and record["eval_status"] == "pass")
    return record


def run_episode_rep(
    episode_id: str, task_path: str, task_id: str, repetition: int
) -> dict[str, Any]:
    attempts = []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[{episode_id}] repetition {repetition} attempt {attempt}", flush=True)
        record = run_once(episode_id, task_path, task_id, repetition, attempt)
        attempts.append(record)
        print(
            f"  -> passed={record['passed']} status={record['eval_status']} "
            f"tools={record['tool_calls']} events={record['trace_events']} "
            f"semantic={record['semantic_state']} seconds={record['duration_s']}",
            flush=True,
        )
        if record["passed"]:
            break
        if attempt < MAX_ATTEMPTS:
            time.sleep(10)
    final = dict(attempts[-1])
    final["attempts"] = [dict(attempt) for attempt in attempts]
    return final


def compare(records: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = [record["eval_status"] for record in records]
    tools = [record["tool_calls"] for record in records]
    events = [record["trace_events"] for record in records]
    semantics = [record["semantic_state"] for record in records]
    return {
        "eval_status_consistent": len(set(statuses)) == 1,
        "tool_calls_consistent": len(set(tools)) == 1,
        "trace_events_consistent": len(set(events)) == 1,
        "semantic_state_consistent": len(set(semantics)) == 1,
        "all_passed": all(record["passed"] for record in records),
        "result_consistent": all(record["passed"] for record in records)
        and len(set(statuses)) == 1
        and len(set(semantics)) == 1,
        "consistent": all(
            [
                len(set(statuses)) == 1,
                len(set(tools)) == 1,
                len(set(events)) == 1,
                len(set(semantics)) == 1,
                all(record["passed"] for record in records),
            ]
        ),
        "statuses": statuses,
        "tool_calls": tools,
        "trace_events": events,
        "semantic_states": semantics,
    }


def write_summary(results: dict[str, Any]) -> None:
    summary_json = BASE / "summary.json"
    summary_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# B1.4 acceptance: three fresh runs per episode",
        "",
        f"Generated: {results['generated_at']}",
        f"Episodes: {len(results['episodes'])}; repetitions: {REPETITIONS}; "
        f"attempts per run: up to {MAX_ATTEMPTS}",
        "",
        "| episode | statuses | tool calls | trace events | semantic states | all passed | result consistent | strict consistent |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for episode_id, item in results["episodes"].items():
        comparison = item["comparison"]
        lines.append(
            "| {ep} | {statuses} | {tools} | {events} | {states} | {passed} | {result} | {strict} |".format(
                ep=episode_id,
                statuses=", ".join(str(value) for value in comparison["statuses"]),
                tools=", ".join(str(value) for value in comparison["tool_calls"]),
                events=", ".join(str(value) for value in comparison["trace_events"]),
                states=", ".join(str(value) for value in comparison["semantic_states"]),
                passed=comparison["all_passed"],
                result=comparison["result_consistent"],
                strict=comparison["consistent"],
            )
        )
    lines += [
        "",
        "Result consistency means every run passed, eval status matched, and the task-observable semantic state matched.",
        "Strict consistency additionally requires identical tool-call and trace-event counts; LLM sampling makes this stricter than task success.",
        "Raw workspace digests and full state differences remain in summary.json.",
        "",
    ]
    (BASE / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="B1.4 acceptance driver")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="run only these episode ids (default: all nine)",
    )
    parser.add_argument(
        "--reuse-summary",
        action="store_true",
        help="keep existing summary entries and replace only the selected episodes",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="recompute semantic states from existing workspaces without running models",
    )
    args = parser.parse_args()
    selected = args.only or EPISODES
    BASE.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "generated_at": utc_now(),
        "episodes": {},
    }
    if args.reuse_summary and (BASE / "summary.json").is_file():
        previous = load_json(BASE / "summary.json") or {}
        results["episodes"] = previous.get("episodes", {})
    if args.recompute:
        previous = load_json(BASE / "summary.json")
        if previous is None:
            print("no summary.json to recompute", flush=True)
            return 2
        results["episodes"] = previous.get("episodes", {})
        for episode_id, item in results["episodes"].items():
            for record in item["repetitions"]:
                if record.get("run_dir"):
                    run_dir = CODE_ROOT / record["run_dir"]
                else:
                    run_dir = BASE / f"rep-{record['repetition']}" / episode_id
                workspace = run_dir / "workspace"
                record["semantic_state"] = semantic_state(item["task_id"], workspace)
            item["comparison"] = compare(item["repetitions"])
            print(f"[{episode_id}] RECOMPUTED {canonical(item['comparison'])}", flush=True)
        write_summary(results)
        print("ACCEPTANCE SUMMARY RECOMPUTED", flush=True)
        return 0
    for episode_id in selected:
        task_id, task_path = load_episode_task(episode_id)
        repetitions = []
        for repetition in range(1, REPETITIONS + 1):
            repetitions.append(run_episode_rep(episode_id, task_path, task_id, repetition))
        comparison = compare(repetitions)
        results["episodes"][episode_id] = {
            "task_id": task_id,
            "task_path": task_path,
            "repetitions": repetitions,
            "comparison": comparison,
        }
        print(f"[{episode_id}] COMPARISON {canonical(comparison)}", flush=True)
        write_summary(results)
    write_summary(results)
    print("ACCEPTANCE SUMMARY WRITTEN", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
