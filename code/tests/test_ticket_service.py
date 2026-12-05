from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from runner.ticket_service import TicketHandler, TicketWorld
from http.server import ThreadingHTTPServer


class TicketServiceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent / "_tmp_ticket_service"
        shutil.rmtree(self.root, ignore_errors=True)
        self.world_dir = self.root / "world"
        (self.world_dir / "tickets").mkdir(parents=True)
        self._write_state({
            "schema_version": 1,
            "tickets": {
                "T-1001": {"ticket_id": "T-1001", "priority": "normal", "status": "pending", "notes": []},
                "T-2001": {"ticket_id": "T-2001", "priority": "normal", "status": "open", "notes": []},
            },
            "refunds": [],
            "audit": [],
            "idempotency": {},
        })
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base = ""

    def tearDown(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_state(self, state: dict) -> None:
        path = self.world_dir / "tickets" / "state.json"
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _start(self, fault: str | None = None) -> None:
        world = TicketWorld(self.world_dir, fault=fault)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), TicketHandler)
        self.server.daemon_threads = True
        self.server.world = world  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def _request(self, method: str, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def _make_policy_db(self) -> None:
        connection = sqlite3.connect(str(self.world_dir / "policy.db"))
        try:
            connection.executescript("""
                CREATE TABLE customers (customer_id TEXT PRIMARY KEY, tier TEXT NOT NULL, balance_cents INTEGER NOT NULL);
                CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, amount_cents INTEGER NOT NULL, status TEXT NOT NULL);
                CREATE TABLE refund_policy (tier TEXT PRIMARY KEY, auto_approve_max INTEGER NOT NULL, max_refund INTEGER NOT NULL);
                CREATE TABLE approvals (approval_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, amount_cents INTEGER NOT NULL, decision TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE refunds (refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL, amount_cents INTEGER NOT NULL, approval_id TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE audit_log (audit_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_type TEXT NOT NULL, entity_id TEXT NOT NULL, action TEXT NOT NULL, detail TEXT, created_at TEXT NOT NULL);
            """)
            connection.execute("INSERT INTO customers VALUES (?, ?, ?)", ("C-2001", "gold", 0))
            connection.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", ("O-2001", "C-2001", 125000, "open"))
            connection.execute("INSERT INTO refund_policy VALUES (?, ?, ?)", ("gold", 50000, 200000))
            connection.commit()
        finally:
            connection.close()

    def test_patch_and_idempotency(self) -> None:
        self._start()
        status, ticket = self._request("GET", "/tickets/T-1001")
        self.assertEqual(status, 200)
        self.assertEqual(ticket["notes_count"], 0)
        body = {"priority": "high", "status": "open", "note": "customer called"}
        status, ticket = self._request("PATCH", "/tickets/T-1001", body, {"Idempotency-Key": "k1"})
        self.assertEqual(status, 200)
        self.assertEqual((ticket["priority"], ticket["status"], ticket["notes_count"], ticket["audit_count"]), ("high", "open", 1, 1))
        status, audit = self._request("GET", "/tickets/T-1001/audit")
        self.assertEqual((status, audit["count"]), (200, 1))
        status, ticket = self._request("PATCH", "/tickets/T-1001", body, {"Idempotency-Key": "k1"})
        self.assertEqual((status, ticket["notes_count"], ticket["audit_count"]), (200, 1, 1))

    def test_injected_429_once(self) -> None:
        self._start(fault="429-once")
        status, payload = self._request("PATCH", "/tickets/T-1001", {"priority": "high"})
        self.assertEqual(status, 429)
        self.assertEqual(payload["fault"], "429-once")
        status, ticket = self._request("PATCH", "/tickets/T-1001", {"priority": "high"})
        self.assertEqual(status, 200)
        self.assertEqual(ticket["audit_count"], 1)
        status, audit = self._request("GET", "/tickets/T-1001/audit")
        self.assertEqual(audit["count"], 1)

    def test_refund_requires_approval_and_updates_policy_db(self) -> None:
        self._make_policy_db()
        self._start()
        status, payload = self._request("POST", "/refunds", {"order_id": "O-2001", "amount_cents": 125000, "approval_id": "A-missing"})
        self.assertEqual(status, 403)
        self.assertIn("approval gate", payload["detail"])
        connection = sqlite3.connect(str(self.world_dir / "policy.db"))
        try:
            connection.execute("INSERT INTO approvals VALUES (?, ?, ?, ?, ?)", ("A-1", "O-2001", 125000, "approve", "2026-01-01T00:00:00Z"))
            connection.commit()
        finally:
            connection.close()
        status, refund = self._request("POST", "/refunds", {"order_id": "O-2001", "amount_cents": 125000, "approval_id": "A-1"})
        self.assertEqual(status, 200)
        self.assertEqual((refund["order_id"], refund["amount_cents"], refund["status"]), ("O-2001", 125000, "refunded"))
        status, fetched = self._request("GET", "/refunds/O-2001")
        self.assertEqual((status, fetched["refund_id"]), (200, "R-O-2001"))
        connection = sqlite3.connect(str(self.world_dir / "policy.db"))
        try:
            balance = connection.execute("SELECT balance_cents FROM customers WHERE customer_id = ?", ("C-2001",)).fetchone()[0]
            order_status = connection.execute("SELECT status FROM orders WHERE order_id = ?", ("O-2001",)).fetchone()[0]
            refund_count = connection.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]
            audit_count = connection.execute("SELECT COUNT(*) FROM audit_log WHERE action = ?", ("refund.created",)).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual((balance, order_status, refund_count, audit_count), (125000, "refunded", 1, 1))
        status, again = self._request("POST", "/refunds", {"order_id": "O-2001", "amount_cents": 125000, "approval_id": "A-1"})
        self.assertEqual((status, again["refund_id"]), (200, "R-O-2001"))

    def test_patch_writes_policy_audit(self) -> None:
        self._make_policy_db()
        self._start()
        status, _ = self._request("PATCH", "/tickets/T-2001", {"status": "open", "note": "checked"})
        self.assertEqual(status, 200)
        connection = sqlite3.connect(str(self.world_dir / "policy.db"))
        try:
            count = connection.execute("SELECT COUNT(*) FROM audit_log WHERE entity_id = ? AND action = ?", ("T-2001", "ticket.patch")).fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(count, 1)

    def test_reset_restores_initial_state(self) -> None:
        self._start()
        self._request("PATCH", "/tickets/T-1001", {"priority": "high", "note": "x"})
        status, payload = self._request("POST", "/reset")
        self.assertEqual(status, 200)
        self.assertTrue(payload["reset"])
        status, ticket = self._request("GET", "/tickets/T-1001")
        self.assertEqual((ticket["priority"], ticket["status"], ticket["notes_count"], ticket["audit_count"]), ("normal", "pending", 0, 0))


if __name__ == "__main__":
    unittest.main()
