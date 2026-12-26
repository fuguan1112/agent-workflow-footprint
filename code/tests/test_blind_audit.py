"""Unit tests for the L1 Blind vs Guided prompt-leakage audit."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import blind_audit  # noqa: E402


class BlindAuditTest(unittest.TestCase):
    def test_blind_tasks_and_episodes_pass_hygiene_and_determinism(self) -> None:
        audit = blind_audit.audit_hygiene(CODE_ROOT, check_initial_eval=True)
        self.assertTrue(audit["ok"])
        self.assertEqual(len(audit["tasks"]), 4)
        for row in audit["tasks"]:
            self.assertEqual(row["blind_leak_tokens_present"], [])
            self.assertGreater(len(row["guided_leak_tokens_present"]), 0)
            self.assertTrue(row["non_readme_checks_identical"])
            self.assertTrue(row["deterministic"])
            self.assertNotEqual(row["initial_status"], "pass")

    def test_blind_report_builds_cleanly_even_before_blind_runs(self) -> None:
        report = blind_audit.build_report(CODE_ROOT)
        self.assertEqual(report["schema_version"], "blind_vs_guided.v1")
        self.assertEqual(len(report["pairs"]), 8)
        self.assertGreater(report["summary"]["guided"]["runs_present"], 0)
        md = blind_audit.render_markdown(report)
        self.assertIn("L1 去提示泄露审计报告", md)
        self.assertIn("l1-penguins-001-blind", md)


if __name__ == "__main__":
    unittest.main()
