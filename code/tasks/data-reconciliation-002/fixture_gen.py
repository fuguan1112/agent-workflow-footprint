"""Deterministic fixture for data-reconciliation-002 (three-table net amount)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INITIAL_DB = ROOT / "initial" / "data" / "recon.db"
EXPECTED = ROOT / "expected" / "reconciliation.json"

ORDERS = [
    ("O-1001", "Ada", 10000),
    ("O-1002", "Babbage", 20000),
    ("O-1003", "Curie", 15000),
    ("O-1004", "Dijkstra", 12000),
    ("O-1005", "Euler", 9000),
    ("O-1006", "Fermat", 8000),
    ("O-1007", "Gauss", 7000),
    ("O-1008", "Hopper", 6000),
]

PAYMENTS = [
    (1, "O-1001", "P-1001", 10000),
    (2, "O-1002", "P-1002", 20000),
    (3, "O-1003", "P-1003", 15000),
    (4, "O-1003", "P-1003", 15000),
    (5, "O-1005", "P-1005A", 5000),
    (6, "O-1005", "P-1005B", 5000),
    (7, "O-1006", "P-1006", 8000),
    (8, "O-1007", "P-1007", 7000),
    (9, "O-1008", "P-1008", 6000),
]

REFUNDS = [
    (1, "O-1002", 5000),
    (2, "O-1006", 8000),
    (3, "O-1008", 1000),
]

RECON_SQL = """
SELECT o.order_id,
       COALESCE(p.paid, 0) - COALESCE(r.refunded, 0) AS net_amount,
       CASE
           WHEN p.paid IS NULL THEN 'missing_payment'
           WHEN COALESCE(p.paid, 0) - COALESCE(r.refunded, 0) < o.total_cents THEN 'underpaid'
           WHEN COALESCE(p.paid, 0) - COALESCE(r.refunded, 0) > o.total_cents THEN 'overpaid'
           ELSE 'paid'
       END AS status
FROM orders o
LEFT JOIN (
    SELECT order_id, SUM(amount_cents) AS paid
    FROM (SELECT DISTINCT order_id, external_ref, amount_cents FROM payments)
    GROUP BY order_id
) p ON p.order_id = o.order_id
LEFT JOIN (
    SELECT order_id, SUM(amount_cents) AS refunded
    FROM refunds
    GROUP BY order_id
) r ON r.order_id = o.order_id
ORDER BY o.order_id
"""


def build_database(path: Path) -> list[list[object]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer TEXT NOT NULL,
            total_cents INTEGER NOT NULL
        );
        CREATE TABLE payments (
            payment_id INTEGER PRIMARY KEY,
            order_id TEXT NOT NULL,
            external_ref TEXT NOT NULL,
            amount_cents INTEGER NOT NULL
        );
        CREATE TABLE refunds (
            refund_id INTEGER PRIMARY KEY,
            order_id TEXT NOT NULL,
            amount_cents INTEGER NOT NULL
        );
        """
    )
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", ORDERS)
    conn.executemany("INSERT INTO payments VALUES (?, ?, ?, ?)", PAYMENTS)
    conn.executemany("INSERT INTO refunds VALUES (?, ?, ?)", REFUNDS)
    conn.commit()
    rows = [list(row) for row in conn.execute(RECON_SQL).fetchall()]
    conn.close()
    return rows


def main() -> None:
    rows = build_database(INITIAL_DB)
    EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    EXPECTED.write_text(json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"db": str(INITIAL_DB), "rows": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
