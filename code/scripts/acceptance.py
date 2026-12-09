"""Acceptance driver: one task family, one fresh run per task.

A family is one of the three B1 task families.  Each invocation accepts exactly
one family and runs each of its tasks once, from a fresh workspace.  This keeps
acceptance cheap enough to run on demand; different families can be accepted in
separate invocations.  Outputs live under runs/<family>/, so the directory name
is the family name rather than a release or batch label.

The target is the task's semantic final state: model-authored free text in
ticket notes is excluded, while ticket fields, note counts, audit actions,
refunds and policy rows are included.  Raw workspace digests are also recorded
so byte-level and semantic stability can be inspected.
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
FAMILIES = {
    "data-reconciliation": [
        "dr-001-deepseek-03",
        "data-reconciliation-002-deepseek-02",
        "data-reconciliation-003-deepseek-01",
    ],
    "code-repair": [
        "code-repair-001-deepseek-02",
        "code-repair-002-deepseek-01",
        "code-repair-003-deepseek-02",
        "code-repair-004-deepseek-01",
        "code-repair-006-deepseek-01",
        "code-repair-008-deepseek-01",
        "code-repair-011-deepseek-01",
        "code-repair-014-deepseek-01",
        "code-repair-018-deepseek-01",
        "code-repair-021-deepseek-01",
        "code-repair-025-deepseek-01",
        "code-repair-029-deepseek-01",
        "code-repair-031-deepseek-01",
    ]
    + [f"code-repair-{number:03d}-deepseek-01" for number in range(101, 119)],
    "customer-tickets": [
        "customer-tickets-001-deepseek-02",
        "customer-tickets-002-deepseek-02",
        "customer-tickets-003-deepseek-01",
    ],
}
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
QUIXBUGS_FILES = {
    "code-repair-004": "bitcount",
    "code-repair-006": "find_first_in_sorted",
    "code-repair-008": "flatten",
    "code-repair-011": "hanoi",
    "code-repair-014": "knapsack",
    "code-repair-018": "lis",
    "code-repair-021": "mergesort",
    "code-repair-025": "possible_change",
    "code-repair-029": "shunting_yard",
    "code-repair-031": "sqrt",
}
CLASSEVAL_FILES = {
    f"code-repair-{number:03d}": ["solution.py", "test_solution.py"]
    for number in range(101, 119)
}
CODE_TASK_FILES.update(
    {
        task_id: [
            f"python_programs/{name}.py",
            f"python_testcases/test_{name}.py",
            f"json_testcases/{name}.json",
            "conftest.py",
            "python_testcases/load_testdata.py",
        ]
        for task_id, name in QUIXBUGS_FILES.items()
    }
)
CODE_TASK_FILES.update(CLASSEVAL_FILES)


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


def run_once(family: str, episode_id: str, task_id: str) -> dict[str, Any]:
    base = CODE_ROOT / "runs" / family
    base.mkdir(parents=True, exist_ok=True)
    run_dir = base / episode_id
    log_path = base / "logs" / f"{episode_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "runner.cli",
        "run",
        "--episode",
        str(CODE_ROOT / "episodes" / f"{episode_id}.yaml"),
        "--runs-dir",
        str(base),
        "--force",
    ]
    started_at = utc_now()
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
        "family": family,
        "episode_id": episode_id,
        "task_id": task_id,
        "run_dir": str(run_dir.relative_to(CODE_ROOT)).replace("\\", "/"),
        "started_at": started_at,
        "duration_s": duration_s,
        "exit_code": exit_code,
        "log": str(log_path.relative_to(CODE_ROOT)).replace("\\", "/"),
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
    except Exception as exc:  # keep a failed run as evidence instead of aborting the family
        record["semantic_state"] = f"error:{type(exc).__name__}"
    record["passed"] = bool(exit_code == 0 and record["eval_status"] == "pass")
    return record


def write_summary(family: str, results: dict[str, Any]) -> None:
    base = CODE_ROOT / "runs" / family
    base.mkdir(parents=True, exist_ok=True)
    (base / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        f"# {family} acceptance: one fresh run per task",
        "",
        f"Generated: {results['generated_at']}",
        f"Family: {family}; tasks: {len(results['episodes'])}; runs per task: 1",
        f"All passed: {results['all_passed']}",
        "",
        "| episode | eval | score | run status | tool calls | trace events | plan relation | joint outcome | semantic state |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for episode_id, record in results["episodes"].items():
        lines.append(
            "| {ep} | {eval} | {score} | {run} | {tools} | {events} | {plan} | {joint} | {sem} |".format(
                ep=episode_id,
                eval=record["eval_status"],
                score=record["score"],
                run=record["run_status"],
                tools=record["tool_calls"],
                events=record["trace_events"],
                plan=record["plan_relation"],
                joint=record["joint_outcome"],
                sem=record["semantic_state"],
            )
        )
    lines += [
        "",
        "Each task is run once from a fresh workspace. This is an acceptance sample, not a strict three-run repeatability test.",
        "Plan relation is descriptive and does not change task pass/fail; task result is eval.status and eval.score.",
        "Raw workspace digests and per-run records remain in summary.json.",
        "",
    ]
    (base / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Accept one task family with one fresh run per task"
    )
    parser.add_argument("family", choices=sorted(FAMILIES))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the selected episodes and output directory; do not run models",
    )
    args = parser.parse_args()
    base = CODE_ROOT / "runs" / args.family
    episodes = FAMILIES[args.family]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "family": args.family,
                    "episodes": episodes,
                    "runs_dir": str(base.relative_to(CODE_ROOT)).replace("\\", "/"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    results: dict[str, Any] = {
        "generated_at": utc_now(),
        "family": args.family,
        "runs_dir": str(base.relative_to(CODE_ROOT)).replace("\\", "/"),
        "episodes": {},
        "all_passed": False,
    }
    for episode_id in episodes:
        task_id, _task_path = load_episode_task(episode_id)
        print(f"[{args.family}] {episode_id} (one run)", flush=True)
        record = run_once(args.family, episode_id, task_id)
        results["episodes"][episode_id] = record
        results["all_passed"] = all(
            item.get("passed") for item in results["episodes"].values()
        )
        write_summary(args.family, results)
        print(
            f"  -> passed={record['passed']} status={record['eval_status']} "
            f"tools={record['tool_calls']} events={record['trace_events']} "
            f"semantic={record['semantic_state']} seconds={record['duration_s']}",
            flush=True,
        )
    write_summary(args.family, results)
    print(
        json.dumps(
            {
                "family": args.family,
                "all_passed": results["all_passed"],
                "episodes": {
                    key: {
                        "eval_status": value["eval_status"],
                        "score": value["score"],
                        "run_status": value["run_status"],
                        "tool_calls": value["tool_calls"],
                        "trace_events": value["trace_events"],
                    }
                    for key, value in results["episodes"].items()
                },
                "summary": str((base / "summary.json").relative_to(CODE_ROOT)).replace("\\", "/"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
