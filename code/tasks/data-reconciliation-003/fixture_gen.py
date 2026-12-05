"""Deterministic fixture for data-reconciliation-003 (unique-constraint retry)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INITIAL_DB = ROOT / "initial" / "data" / "import.db"
EXPECTED = ROOT / "expected" / "import.json"

INCOMING = [
    (1, "A", 1000, "R1"),
    (2, "B", 2000, "R2"),
    (3, "C", 1500, "R1"),
    (4, "D", 3000, "R3"),
    (5, "E", 2500, "R4"),
    (6, "F", 500, "R4"),
]

EXPECTED_LEDGER = [
    [1, "A", 1000, "R1"],
    [2, "B", 2000, "R2"],
    [3, "D", 3000, "R3"],
    [4, "E", 2500, "R4"],
]


def build_database(path: Path) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE incoming (
            row_id INTEGER PRIMARY KEY,
            account TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            external_ref TEXT NOT NULL
        );
        CREATE TABLE ledger (
            entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
            account TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            external_ref TEXT NOT NULL UNIQUE
        );
        CREATE TABLE import_log (
            attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL,
            rows_attempted INTEGER NOT NULL,
            rows_inserted INTEGER NOT NULL,
            error_message TEXT
        );
        """
    )
    conn.executemany("INSERT INTO incoming VALUES (?, ?, ?, ?)", INCOMING)
    conn.commit()
    conn.close()
    return {
        "incoming": [list(row) for row in INCOMING],
        "ledger": EXPECTED_LEDGER,
        "import_log": [["failed", 6, 0, 1], ["succeeded", 6, 4, 0]],
    }


def main() -> None:
    data = build_database(INITIAL_DB)
    EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    EXPECTED.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"db": str(INITIAL_DB), "ledger": EXPECTED_LEDGER}, ensure_ascii=False))


if __name__ == "__main__":
    main()
