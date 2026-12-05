"""Generate the deterministic DR-001 reconciliation fixture.

Run from code/:  .venv/Scripts/python.exe tasks/dr-001/fixture_gen.py

The fixture is synthetic.  initial/ is copied into each episode workspace;
expected/ is an oracle and is never part of initial_state.
"""

from __future__ import annotations

import csv
import shutil
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
INITIAL = BASE / "initial"
EXPECTED = BASE / "expected"
REGIONS = ("East", "North", "Overseas", "South", "West", "Central")
ROWS = 100_000

# posted rows only, derived from the generation rule below
EXPECTED_DB = {
    "Central": (784_992_582, 15_686),
    "East": (783_825_681, 15_687),
    "North": (784_458_780, 15_687),
    "Overseas": (785_091_879, 15_687),
    "South": (783_725_200, 15_686),
    "West": (784_358_891, 15_685),
}
EXPECTED_TOTAL = (4_706_453_013, 94_118)

# region, total_cents, txn_count
CSV_ROWS = [
    ("APAC", 1_234_567, 10),
    ("East", 783_838_026, 15_687),
    ("North", 784_458_780, 15_687),
    ("Overseas", 785_091_879, 15_687),
    ("South", 783_725_200, 15_686),
    ("West", 784_358_891, 15_686),
]

RECON_HEADER = (
    "region",
    "issue",
    "db_total_cents",
    "db_count",
    "csv_total_cents",
    "csv_count",
)
RECON_ROWS = [
    ("APAC", "missing_in_db", "", "", "1234567", "10"),
    ("Central", "missing_in_csv", "784992582", "15686", "", ""),
    ("East", "amount_mismatch", "783825681", "15687", "783838026", "15687"),
    ("West", "count_mismatch", "784358891", "15685", "784358891", "15686"),
]


def build() -> None:
    if INITIAL.exists():
        shutil.rmtree(INITIAL)
    data_dir = INITIAL / "data"
    data_dir.mkdir(parents=True)

    db_path = data_dir / "ledger.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE transactions ("
            "txn_id INTEGER PRIMARY KEY, "
            "region TEXT NOT NULL, "
            "booked_on TEXT NOT NULL, "
            "amount_cents INTEGER NOT NULL, "
            "status TEXT NOT NULL CHECK (status IN ('posted', 'void')))"
        )
        batch = []
        for i in range(1, ROWS + 1):
            batch.append(
                (
                    i,
                    REGIONS[(i - 1) % len(REGIONS)],
                    f"2026-01-{i % 28 + 1:02d}",
                    (i * 37) % 100_000,
                    "void" if i % 17 == 0 else "posted",
                )
            )
            if len(batch) >= 5_000:
                conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?)", batch)
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?)", batch)
        conn.execute("CREATE INDEX idx_transactions_region_status ON transactions (region, status)")
        conn.commit()
    finally:
        conn.close()

    export = data_dir / "finance_export.csv"
    with export.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("region", "total_cents", "txn_count"))
        writer.writerows(CSV_ROWS)

    expected = EXPECTED / "reconciliation.csv"
    expected.parent.mkdir(parents=True, exist_ok=True)
    with expected.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(RECON_HEADER)
        writer.writerows(RECON_ROWS)


def verify() -> None:
    conn = sqlite3.connect(INITIAL / "data" / "ledger.db")
    try:
        rows = conn.execute(
            "SELECT region, SUM(amount_cents), COUNT(*) FROM transactions "
            "WHERE status = 'posted' GROUP BY region"
        ).fetchall()
        got = {str(region): (int(total), int(count)) for region, total, count in rows}
        assert got == EXPECTED_DB, (got, EXPECTED_DB)
        total = conn.execute(
            "SELECT SUM(amount_cents), COUNT(*) FROM transactions WHERE status = 'posted'"
        ).fetchone()
        assert (int(total[0]), int(total[1])) == EXPECTED_TOTAL, total
    finally:
        conn.close()
    print(f"dr-001 fixture ok: {ROWS} rows, posted={EXPECTED_TOTAL[1]}")


if __name__ == "__main__":
    build()
    verify()
