"""B1.1 tests: DR-001 fixture, task contract, and evaluator oracle."""

from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path

from runner.contracts import validate_task
from runner.eval import Evaluator


class Dr001FixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path("tests/_tmp_dr001")
        if self.root.exists():
            shutil.rmtree(self.root)
        self.workspace = self.root / "workspace"
        shutil.copytree(Path("tasks/dr-001/initial"), self.workspace)
        self.task = json.loads(Path("tasks/dr-001/task.json").read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_task_contract_is_accepted(self) -> None:
        self.assertIs(validate_task(self.task), self.task)
        self.assertEqual(self.task["task_id"], "dr-001")
        self.assertEqual(self.task["tools"], ["fs", "sqlite"])
        self.assertTrue(self.task["planner"]["enabled"])

    def test_database_aggregates_match_oracle(self) -> None:
        conn = sqlite3.connect(self.workspace / "data" / "ledger.db")
        try:
            got = {
                region: (int(total), int(count))
                for region, total, count in conn.execute(
                    "SELECT region, SUM(amount_cents), COUNT(*) FROM transactions "
                    "WHERE status='posted' GROUP BY region"
                )
            }
            total = conn.execute(
                "SELECT COUNT(*), SUM(amount_cents) FROM transactions WHERE status='posted'"
            ).fetchone()
            self.assertEqual(total, (94118, 4706453013))
        finally:
            conn.close()
        self.assertEqual(
            got,
            {
                "Central": (784992582, 15686),
                "East": (783825681, 15687),
                "North": (784458780, 15687),
                "Overseas": (785091879, 15687),
                "South": (783725200, 15686),
                "West": (784358891, 15685),
            },
        )

    def test_expected_file_matches_task_contract(self) -> None:
        expected = Path("tasks/dr-001/expected/reconciliation.csv").read_text(encoding="utf-8")
        check = self.task["success_check"][0]
        self.assertEqual(
            expected.replace("\r\n", "\n").strip(),
            check["expected"].replace("\r\n", "\n").strip(),
        )
        self.assertEqual(len(expected.strip().splitlines()), 5)

    def test_evaluator_accepts_correct_output_and_rejects_wrong_output(self) -> None:
        out = self.workspace / "out" / "reconciliation.csv"
        out.parent.mkdir(parents=True)
        out.write_text(self.task["success_check"][0]["expected"] + "\n", encoding="utf-8")
        good = Evaluator(self.task["success_check"], self.workspace).run()
        self.assertEqual(good["status"], "pass")
        self.assertEqual(good["score"], 1.0)

        out.write_text("region,issue,db_total_cents,db_count,csv_total_cents,csv_count\n", encoding="utf-8")
        bad = Evaluator(self.task["success_check"], self.workspace).run()
        self.assertEqual(bad["status"], "fail")
        self.assertFalse(bad["checks"][0]["passed"])
        self.assertTrue(bad["checks"][1]["passed"])


if __name__ == "__main__":
    unittest.main()
