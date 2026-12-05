"""Tests for the customer-ticket task fixtures and assertion surfaces."""
from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from runner.contracts import validate_episode, validate_task
from runner.eval import Evaluator
from runner.tools import TicketsApiAdapter


ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
EPISODES = ROOT / "episodes"
TMP = ROOT / "tests" / "_tmp_customer_tickets"


def _load_task(name: str) -> dict:
    return json.loads((TASKS / name / "task.json").read_text(encoding="utf-8"))


class CustomerTicketContractsTest(unittest.TestCase):
    def test_contracts_accept_three_tasks_and_episodes(self) -> None:
        for name in ("customer-tickets-001", "customer-tickets-002", "customer-tickets-003"):
            validate_task(_load_task(name))
            validate_episode(
                json.loads(
                    (EPISODES / f"{name}-deepseek-01.yaml").read_text(encoding="utf-8")
                )
            )

    def test_initial_ticket_worlds(self) -> None:
        one = json.loads(
            (TASKS / "customer-tickets-001" / "initial" / "world" / "tickets" / "state.json")
            .read_text(encoding="utf-8")
        )
        three = json.loads(
            (TASKS / "customer-tickets-003" / "initial" / "world" / "tickets" / "state.json")
            .read_text(encoding="utf-8")
        )
        self.assertEqual(one["tickets"]["T-1001"]["priority"], "normal")
        self.assertEqual(one["tickets"]["T-1001"]["status"], "pending")
        self.assertEqual(three["tickets"]["T-3001"]["priority"], "normal")
        self.assertEqual(three["tickets"]["T-3001"]["status"], "pending")
        self.assertEqual(one["audit"], [])
        self.assertEqual(three["audit"], [])


class CustomerTicketFixtureEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        if TMP.exists():
            shutil.rmtree(TMP)
        TMP.mkdir(parents=True)
        shutil.copytree(
            TASKS / "customer-tickets-001" / "initial",
            TMP / "workspace",
        )
        self.workspace = TMP / "workspace"
        self.adapter = TicketsApiAdapter(
            self.workspace,
            TASKS / "customer-tickets-001" / "initial",
        )

    def tearDown(self) -> None:
        self.adapter.close()
        if TMP.exists():
            shutil.rmtree(TMP, ignore_errors=True)

    def test_patch_makes_task_one_checks_pass(self) -> None:
        self.adapter.call(
            {
                "op": "patch_ticket",
                "ticket_id": "T-1001",
                "priority": "high",
                "status": "open",
                "note": "customer requested callback",
            }
        )
        evaluator = Evaluator(
            _load_task("customer-tickets-001")["success_check"],
            self.workspace,
            base_url_resolver=lambda name: self.adapter.base_url,
        )
        result = evaluator.run()
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual(result["score"], 1.0)

    def test_trace_assertions_match_only_recorded_events(self) -> None:
        trace = TMP / "trace.jsonl"
        trace.write_text(
            "\n".join(
                json.dumps(item)
                for item in (
                    {"type": "http_attempt", "http_status": 429, "tool": "tickets.api"},
                    {"type": "http_attempt", "http_status": 200, "tool": "tickets.api"},
                    {
                        "type": "tool_call",
                        "tool": "tickets.api",
                        "remote_tool": True,
                        "network_path": "local_loopback_twin",
                    },
                )
            )
            + "\n",
            encoding="utf-8",
        )
        trace_checks = [
            item
            for item in _load_task("customer-tickets-003")["success_check"]
            if item["type"] == "trace_assert"
        ]
        evaluator = Evaluator(trace_checks, self.workspace, trace_path=trace)
        result = evaluator.run()
        self.assertEqual(result["status"], "pass", result)
        self.assertEqual(result["score"], 1.0)

        trace.write_text(
            json.dumps({"type": "http_attempt", "http_status": 200}) + "\n",
            encoding="utf-8",
        )
        failed = Evaluator(trace_checks, self.workspace, trace_path=trace).run()
        self.assertEqual(failed["status"], "fail")
        self.assertLess(failed["score"], 1.0)


class CustomerTicketPolicyFixtureTest(unittest.TestCase):
    def test_policy_database_seed(self) -> None:
        import sqlite3

        path = TASKS / "customer-tickets-002" / "initial" / "world" / "policy.db"
        connection = sqlite3.connect(str(path))
        try:
            self.assertEqual(
                connection.execute(
                    "SELECT tier, balance_cents FROM customers WHERE customer_id='C-1'"
                ).fetchone(),
                ("gold", 100000),
            )
            self.assertEqual(
                connection.execute(
                    "SELECT amount_cents, status FROM orders WHERE order_id='O-2001'"
                ).fetchone(),
                (80000, "open"),
            )
            self.assertEqual(
                connection.execute(
                    "SELECT auto_approve_max, max_refund FROM refund_policy WHERE tier='gold'"
                ).fetchone(),
                (10000, 50000),
            )
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM approvals").fetchone()[0], 0
            )
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
