"""Integration tests for the four L2 heterogeneous long-horizon tasks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import run_l2_pilot  # noqa: E402
import verify_l2_tasks  # noqa: E402


class L2TasksIntegrationTest(unittest.TestCase):
    def test_all_four_l2_tasks_verify_and_pass_scripted_end_to_end(self) -> None:
        result = verify_l2_tasks.verify_all(CODE_ROOT, run_scripted=True)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["tasks"]), 4)
        for row in result["tasks"]:
            self.assertTrue(row["deterministic"])
            self.assertNotEqual(row["initial_status"], "pass")
            self.assertEqual(row["scripted_status"], "pass")
            self.assertEqual(row["scripted_score"], 1.0)

    def test_l2_pilot_report_renders_before_model_runs(self) -> None:
        rep = run_l2_pilot.build_l2_report()
        self.assertEqual(rep["schema_version"], "l2_pilot_report.v1")
        self.assertEqual(rep["runs_expected"], 8)
        md = run_l2_pilot.render_l2_markdown(rep)
        self.assertIn("l2-sciml-001", md)
        self.assertIn("l2-ops-cycle-001", md)


if __name__ == "__main__":
    unittest.main()
