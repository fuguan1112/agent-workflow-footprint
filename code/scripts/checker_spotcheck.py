"""Two-round known-good/known-bad spot check for every checker type.

The evaluator itself is the subject: each checker is asked to pass a fixture it
should accept and to fail a fixture it should reject.  A case that errors is a
mismatch, not a pass.  The report is written outside the throwaway workspace so
it can be kept as acceptance evidence.

Usage:
    .venv/Scripts/python.exe scripts/checker_spotcheck.py [--rounds 2]

Exit code 0 means every case matched its expectation in every round.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))

from runner.eval import Evaluator  # noqa: E402
from runner.ticket_service import TicketWorld  # noqa: E402

ANALYSIS_DIR = CODE_ROOT / "runs" / "analysis"
TEMP_ROOT = CODE_ROOT / "runs" / "_tmp_checker_spotcheck"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_health(base_url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=1.0) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001 - retry until deadline
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f"ticket service did not become healthy: {last_error}")


def _build_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "answer.txt").write_text("hello\n", encoding="utf-8")
    (root / "data.json").write_text(
        json.dumps({"a": 1, "nested": {"b": [1, 2]}}), encoding="utf-8",
    )
    (root / "note.md").write_text("the quick brown fox\n", encoding="utf-8")
    (root / "trace.jsonl").write_text(
        "\n".join([
            json.dumps({"type": "plan_step", "index": 1}),
            json.dumps({"type": "tool_call", "tool": "tickets.api", "remote_tool": True}),
        ]) + "\n",
        encoding="utf-8",
    )
    (root / "test_ok.py").write_text(
        "def test_ok():\n    assert 1 + 1 == 2\n", encoding="utf-8",
    )
    (root / "test_fail.py").write_text(
        "def test_fail():\n    assert 1 + 1 == 3\n", encoding="utf-8",
    )
    (root / "check_ok.py").write_text(
        "import sys\n\nsys.exit(0)\n", encoding="utf-8",
    )
    (root / "check_bad.py").write_text(
        "import sys\n\nsys.exit(3)\n", encoding="utf-8",
    )
    connection = sqlite3.connect(str(root / "data.db"))
    try:
        connection.execute("CREATE TABLE items (name TEXT, qty INTEGER)")
        connection.executemany("INSERT INTO items VALUES (?, ?)", [("alpha", 2), ("beta", 5)])
        connection.commit()
    finally:
        connection.close()


def _cases(base_url: str) -> list[dict[str, Any]]:
    return [
        {"checker": "file_exists", "name": "present", "expect_pass": True,
         "check": {"type": "file_exists", "path": "answer.txt"}},
        {"checker": "file_exists", "name": "missing", "expect_pass": False,
         "check": {"type": "file_exists", "path": "missing.txt"}},
        {"checker": "file_equals", "name": "match", "expect_pass": True,
         "check": {"type": "file_equals", "path": "answer.txt", "expected": "hello"}},
        {"checker": "file_equals", "name": "differs", "expect_pass": False,
         "check": {"type": "file_equals", "path": "answer.txt", "expected": "goodbye"}},
        {"checker": "json_equals", "name": "match", "expect_pass": True,
         "check": {"type": "json_equals", "path": "data.json",
                   "expected": {"a": 1, "nested": {"b": [1, 2]}}}},
        {"checker": "json_equals", "name": "differs", "expect_pass": False,
         "check": {"type": "json_equals", "path": "data.json", "expected": {"a": 2}}},
        {"checker": "contains", "name": "found", "expect_pass": True,
         "check": {"type": "contains", "path": "note.md", "value": "quick"}},
        {"checker": "contains", "name": "absent", "expect_pass": False,
         "check": {"type": "contains", "path": "note.md", "value": "slow"}},
        {"checker": "sql_assert", "name": "match", "expect_pass": True,
         "check": {"type": "sql_assert", "db": "data.db",
                   "sql": "SELECT name FROM items WHERE qty > 3", "expected": [["beta"]]}},
        {"checker": "sql_assert", "name": "differs", "expect_pass": False,
         "check": {"type": "sql_assert", "db": "data.db",
                   "sql": "SELECT name FROM items WHERE qty > 3", "expected": [["alpha"]]}},
        {"checker": "http_state", "name": "match", "expect_pass": True,
         "check": {"type": "http_state", "base_url": base_url, "path": "/tickets/T-1001",
                   "expected_subset": {"ticket_id": "T-1001", "priority": "normal"}}},
        {"checker": "http_state", "name": "differs", "expect_pass": False,
         "check": {"type": "http_state", "base_url": base_url, "path": "/tickets/T-1001",
                   "expected_subset": {"ticket_id": "T-1001", "priority": "urgent"}}},
        {"checker": "trace_assert", "name": "match", "expect_pass": True,
         "check": {"type": "trace_assert", "event": "tool_call",
                   "where": {"remote_tool": True}, "min_count": 1}},
        {"checker": "trace_assert", "name": "count_short", "expect_pass": False,
         "check": {"type": "trace_assert", "event": "tool_call",
                   "where": {"remote_tool": True}, "min_count": 2}},
        {"checker": "pytest", "name": "passing_test", "expect_pass": True,
         "check": {"type": "pytest", "path": "test_ok.py"}},
        {"checker": "pytest", "name": "failing_test", "expect_pass": False,
         "check": {"type": "pytest", "path": "test_fail.py"}},
        {"checker": "python", "name": "exit_zero", "expect_pass": True,
         "check": {"type": "python", "module": "check_ok"}},
        {"checker": "python", "name": "nonzero_exit", "expect_pass": False,
         "check": {"type": "python", "module": "check_bad"}},
    ]


def _run_case(case: dict[str, Any], workspace: Path, trace: Path) -> dict[str, Any]:
    evaluator = Evaluator([case["check"]], workspace, trace_path=trace)
    result = evaluator.run()
    item = (result.get("checks") or [{}])[0]
    actual_pass = bool(item.get("passed"))
    matched = actual_pass is bool(case["expect_pass"])
    return {
        "checker": case["checker"],
        "case": case["name"],
        "expected_pass": bool(case["expect_pass"]),
        "actual_pass": actual_pass,
        "matched": matched,
        "status": result.get("status"),
        "detail": item.get("detail"),
        "error": item.get("error"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Checker known-good/known-bad spot check")
    parser.add_argument("--rounds", type=int, default=2, help="number of identical rounds (default 2)")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be >= 1")

    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    work = TEMP_ROOT / uuid.uuid4().hex
    work.mkdir()
    workspace = work / "workspace"
    _build_workspace(workspace)
    trace = workspace / "trace.jsonl"
    world = work / "world"
    shutil.copytree(CODE_ROOT / "tasks" / "customer-tickets-001" / "initial" / "world", world)

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    service = subprocess.Popen(
        [sys.executable, "-m", "runner.ticket_service", "--world-dir", str(world),
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(CODE_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    started = _now()
    rounds: list[dict[str, Any]] = []
    try:
        _wait_health(base_url)
        # Sanity: TicketWorld must expose the fixture the HTTP cases assume.
        probe = TicketWorld(world)
        assert probe.get_ticket("T-1001")["ticket_id"] == "T-1001"
        for index in range(1, args.rounds + 1):
            results = [_run_case(case, workspace, trace) for case in _cases(base_url)]
            rounds.append({
                "round": index,
                "results": results,
                "mismatched": sum(1 for item in results if not item["matched"]),
            })
    finally:
        service.terminate()
        try:
            service.wait(timeout=5)
        except subprocess.TimeoutExpired:
            service.kill()
            service.wait(timeout=5)
        shutil.rmtree(work, ignore_errors=True)

    flat = [item for round_info in rounds for item in round_info["results"]]
    mismatched = [item for item in flat if not item["matched"]]
    per_case: dict[str, list[bool]] = {}
    for item in flat:
        per_case.setdefault(f"{item['checker']}/{item['case']}", []).append(item["actual_pass"])
    inconsistent = {
        key: values for key, values in per_case.items()
        if len(values) > 1 and len(set(values)) > 1
    }
    report = {
        "started_at": started,
        "finished_at": _now(),
        "rounds_requested": args.rounds,
        "rounds": rounds,
        "summary": {
            "cases_per_round": len(rounds[0]["results"]) if rounds else 0,
            "total_results": len(flat),
            "mismatched": len(mismatched),
            "inconsistent_across_rounds": inconsistent,
        },
        "ok": not mismatched and not inconsistent,
    }
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = ANALYSIS_DIR / f"checker_spotcheck_{stamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(report_path),
        "ok": report["ok"],
        "cases_per_round": report["summary"]["cases_per_round"],
        "mismatched": len(mismatched),
        "inconsistent": len(inconsistent),
    }, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
