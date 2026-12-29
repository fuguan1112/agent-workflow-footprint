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

    def test_service_net_checker_accepts_int_and_dict_batch_totals(self) -> None:
        import json
        import shutil
        import uuid
        from runner.l2_checkers import check_service_net

        ws = CODE_ROOT / "runs" / "_test_l2_checker" / uuid.uuid4().hex
        (ws / "reconciliation").mkdir(parents=True, exist_ok=True)
        try:
            discrepancies = [
                {"settlement_id": "STL-004", "kind": "missing_fee", "delta_cents": -1500},
                {"settlement_id": "STL-009", "kind": "missing_fee", "delta_cents": -2200},
                {"settlement_id": "STL-014", "kind": "duplicate_charge", "delta_cents": -4500},
                {"settlement_id": "STL-019", "kind": "duplicate_charge", "delta_cents": -3000},
                {"settlement_id": "STL-023", "kind": "unrecorded_refund", "delta_cents": -6800},
                {"settlement_id": "STL-028", "kind": "unrecorded_refund", "delta_cents": -4200},
                {"settlement_id": "STL-035", "kind": "fx_rounding", "delta_cents": 350},
                {"settlement_id": "STL-044", "kind": "fx_rounding", "delta_cents": 650},
            ]
            (ws / "reconciliation" / "summary.md").write_text(
                "BATCH-01 BATCH-02 BATCH-03 missing_fee unrecorded_refund\n",
                encoding="utf-8",
            )
            for totals in (
                {"BATCH-01": 171500, "BATCH-02": 172000, "BATCH-03": 172500},
                {
                    "BATCH-01": {"net_cents": 171500},
                    "BATCH-02": {"finalized_net_cents": 172000},
                    "BATCH-03": {"total_net_cents": 172500},
                },
            ):
                (ws / "reconciliation" / "report.json").write_text(
                    json.dumps({"discrepancies": discrepancies, "batch_totals": totals}),
                    encoding="utf-8",
                )
                self.assertEqual(check_service_net(ws), 0)

            (ws / "reconciliation" / "report.json").write_text(
                json.dumps({"discrepancies": discrepancies, "batch_totals": {"BATCH-01": {"bad": 1}, "BATCH-02": 172000, "BATCH-03": 172500}}),
                encoding="utf-8",
            )
            self.assertEqual(check_service_net(ws), 1)
        finally:
            shutil.rmtree(ws.parent, ignore_errors=True)

    def test_l2_sciml_has_no_token_hard_cap(self) -> None:
        import json

        task = json.loads((CODE_ROOT / "tasks" / "l2-sciml-001" / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(task["budget"]["max_tokens"], 0)
        self.assertGreaterEqual(task["budget"]["max_steps"], 100)
        self.assertNotIn("1,500,000", task["prompt"])

    def test_l2_kimi32flash_episode_uses_temperature_one_and_no_cap(self) -> None:
        ep = run_l2_pilot.build_l2_episode("l2-sciml-001", variant="kimi32flash", seed=0)
        self.assertEqual(ep["agent"]["temperature"], 1.0)
        self.assertEqual(ep["planner"]["temperature"], 1.0)
        self.assertEqual(ep["gate_llm"]["temperature"], 1.0)
        self.assertEqual(ep["gate_llm"]["max_tokens"], 2048)
        self.assertEqual(ep["limits"]["max_tokens"], 0)

    def test_l2_qwen35flash_episode_uses_thinking_guards(self) -> None:
        ep = run_l2_pilot.build_l2_episode("l2-sciml-001", variant="qwen35flash", seed=0)
        self.assertEqual(ep["agent"]["model"], "qwen3.5-flash")
        self.assertEqual(ep["planner"]["extra_body"], {"enable_thinking": False})
        self.assertEqual(ep["agent"]["extra_body"], {"thinking_budget": 8192})
        self.assertEqual(ep["limits"]["max_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
