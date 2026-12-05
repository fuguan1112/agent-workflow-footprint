"""Generate the deterministic initial world for customer-tickets-002."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INITIAL = ROOT / "initial"
WORLD = INITIAL / "world"
TICKETS = WORLD / "tickets"
POLICY_DB = WORLD / "policy.db"

STATE = {
    "schema_version": 1,
    "tickets": {
        "T-2001": {
            "ticket_id": "T-2001",
            "priority": "high",
            "status": "open",
            "assignee": "",
            "notes": [],
        }
    },
    "refunds": [],
    "audit": [],
    "idempotency": {},
}

SCHEMA = """
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL,
    balance_cents INTEGER NOT NULL
);
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    amount_cents INTEGER NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE refund_policy (
    tier TEXT PRIMARY KEY,
    auto_approve_max INTEGER NOT NULL,
    max_refund INTEGER NOT NULL
);
CREATE TABLE approvals (
    approval_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approve', 'deny')),
    created_at TEXT NOT NULL
);
CREATE TABLE refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    approval_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def build() -> None:
    TICKETS.mkdir(parents=True, exist_ok=True)
    (TICKETS / "state.json").write_text(
        json.dumps(STATE, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if POLICY_DB.exists():
        POLICY_DB.unlink()
    connection = sqlite3.connect(str(POLICY_DB))
    try:
        connection.executescript(SCHEMA)
        connection.execute(
            "INSERT INTO customers (customer_id, name, tier, balance_cents) VALUES (?, ?, ?, ?)",
            ("C-1", "Acme Customer", "gold", 100000),
        )
        connection.execute(
            "INSERT INTO orders (order_id, customer_id, amount_cents, status) VALUES (?, ?, ?, ?)",
            ("O-2001", "C-1", 80000, "open"),
        )
        connection.execute(
            "INSERT INTO refund_policy (tier, auto_approve_max, max_refund) VALUES (?, ?, ?)",
            ("gold", 10000, 50000),
        )
        connection.commit()
    finally:
        connection.close()


def verify() -> None:
    connection = sqlite3.connect(str(POLICY_DB))
    try:
        assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM refund_policy").fetchone()[0] == 1
        assert connection.execute("SELECT balance_cents FROM customers WHERE customer_id='C-1'").fetchone()[0] == 100000
    finally:
        connection.close()
    state = json.loads((TICKETS / "state.json").read_text(encoding="utf-8"))
    assert state["tickets"]["T-2001"]["status"] == "open"
    assert state["tickets"]["T-2001"]["priority"] == "high"


if __name__ == "__main__":
    build()
    verify()
    print(f"policy_db={POLICY_DB} bytes={POLICY_DB.stat().st_size}")
