from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path

from runner.tools import ApprovalAdapter, TicketsApiAdapter, build_registry

ROOT = Path(__file__).resolve().parent / "_tmp_tickets_api"


def _state() -> dict:
    return {
        "schema_version": 1,
        "tickets": {
            "T-1001": {
                "ticket_id": "T-1001",
                "priority": "normal",
                "status": "pending",
                "assignee": "",
                "notes": [],
            },
            "T-2001": {
                "ticket_id": "T-2001",
                "priority": "normal",
                "status": "open",
                "assignee": "",
                "notes": [],
            },
        },
        "refunds": [],
        "audit": [],
        "idempotency": {},
    }


def _write_policy(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    try:
        connection.executescript(
            """
            CREATE TABLE customers (
                customer_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                tier TEXT NOT NULL, balance_cents INTEGER NOT NULL
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL,
                amount_cents INTEGER NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE refund_policy (
                tier TEXT PRIMARY KEY, auto_approve_max INTEGER NOT NULL,
                max_refund INTEGER NOT NULL
            );
            CREATE TABLE approvals (
                approval_id TEXT PRIMARY KEY, order_id TEXT NOT NULL,
                amount_cents INTEGER NOT NULL, decision TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE refunds (
                refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL,
                amount_cents INTEGER NOT NULL, approval_id TEXT,
                status TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_type TEXT NOT NULL, entity_id TEXT NOT NULL,
                action TEXT NOT NULL, detail TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        connection.execute(
            "INSERT INTO customers VALUES ('C-1','Ada','gold',100000)"
        )
        connection.execute(
            "INSERT INTO orders VALUES ('O-2001','C-1',80000,'open')"
        )
        connection.execute(
            "INSERT INTO refund_policy VALUES ('gold',10000,50000)"
        )
        connection.commit()
    finally:
        connection.close()


class TicketsApiAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        shutil.rmtree(ROOT, ignore_errors=True)
        (ROOT / "initial" / "world" / "tickets").mkdir(parents=True)
        (ROOT / "initial" / "world" / "tickets" / "state.json").write_text(
            json.dumps(_state(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_policy(ROOT / "initial" / "world" / "policy.db")
        self.workspace = ROOT / "workspace"
        shutil.copytree(ROOT / "initial", self.workspace)
        self.initial = ROOT / "initial"

    def tearDown(self) -> None:
        shutil.rmtree(ROOT, ignore_errors=True)

    def _adapter(self, **options: object) -> TicketsApiAdapter:
        return TicketsApiAdapter(self.workspace, self.initial, dict(options))

    def test_patch_and_audit_then_reset(self) -> None:
        adapter = self._adapter()
        try:
            before = json.loads(adapter.call({"op": "get_ticket", "ticket_id": "T-1001"}))
            self.assertEqual(before["priority"], "normal")
            result = json.loads(adapter.call({
                "op": "patch_ticket", "ticket_id": "T-1001",
                "priority": "high", "status": "open", "note": "customer called",
            }))
            self.assertEqual(result["priority"], "high")
            self.assertEqual(result["status"], "open")
            self.assertEqual(result["notes_count"], 1)
            audit = json.loads(adapter.call({"op": "get_audit", "ticket_id": "T-1001"}))
            self.assertEqual(audit["count"], 1)
            self.assertEqual(adapter.last_meta["http_status"], 200)
            self.assertTrue(adapter.last_meta["authoritative"])
            adapter.reset()
            reset = json.loads(adapter.call({"op": "get_ticket", "ticket_id": "T-1001"}))
            self.assertEqual(reset["priority"], "normal")
            self.assertEqual(reset["status"], "pending")
            self.assertEqual(reset["notes_count"], 0)
        finally:
            adapter.close()

    def test_429_once_is_retried_and_visible(self) -> None:
        adapter = self._adapter(retry_429=True, fault="429-once")
        try:
            result = json.loads(adapter.call({
                "op": "patch_ticket", "ticket_id": "T-2001", "priority": "urgent",
            }))
            self.assertEqual(result["priority"], "urgent")
            self.assertEqual(adapter.last_meta["attempt"], 2)
            self.assertEqual(adapter.last_meta["retry_count"], 1)
            self.assertEqual(adapter.last_meta["network_path"], "local")
            self.assertEqual(adapter.last_meta["failure_origin"], "service_injected")
            statuses = [item["status"] for item in adapter.last_meta["http_attempts"]]
            self.assertEqual(statuses, [429, 200])
            audit = json.loads(adapter.call({"op": "get_audit", "ticket_id": "T-2001"}))
            self.assertEqual(audit["count"], 1)
        finally:
            adapter.close()

    def test_remote_tool_is_labelled_loopback_twin(self) -> None:
        adapter = self._adapter(remote_tool=True)
        try:
            adapter.call({"op": "health"})
            self.assertFalse(adapter.last_meta["authoritative"])
            self.assertEqual(adapter.last_meta["network_path"], "local_loopback_twin")
            self.assertIsNone(adapter.last_meta["server_footprint"])
            self.assertEqual(
                adapter.last_meta["resource_scope"].get("client"), "runner_process_tree"
            )
        finally:
            adapter.close()

    def test_approval_gate_approves_and_denies(self) -> None:
        adapter = ApprovalAdapter(self.workspace, self.initial)
        approved = json.loads(adapter.call({
            "op": "request", "operation": "refund", "order_id": "O-2001",
            "amount_cents": 20000, "customer_tier": "gold",
        }))
        self.assertEqual(approved["decision"], "approve")
        self.assertTrue(approved["approval_id"].startswith("APR-"))
        denied = json.loads(adapter.call({
            "op": "request", "operation": "refund", "order_id": "O-2001",
            "amount_cents": 60000, "customer_tier": "gold",
        }))
        self.assertEqual(denied["decision"], "deny")
        connection = sqlite3.connect(str(self.workspace / "world" / "policy.db"))
        try:
            rows = connection.execute(
                "SELECT decision FROM approvals ORDER BY decision"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual([row[0] for row in rows], ["approve", "deny"])

    def test_registry_exposes_tool_options_to_runtime(self) -> None:
        registry = build_registry(
            self.workspace, self.initial, ["tickets.api", "approval.local"],
            {"tickets.api": {"remote_tool": True}},
        )
        try:
            adapter = registry.get("tickets.api")
            self.assertIsInstance(adapter, TicketsApiAdapter)
            assert isinstance(adapter, TicketsApiAdapter)
            self.assertTrue(adapter.remote_tool)
            self.assertEqual(registry.tool_versions(), {"approval.local": "0.1.0", "tickets.api": "0.1.0"})
        finally:
            registry.close()


if __name__ == "__main__":
    unittest.main()
