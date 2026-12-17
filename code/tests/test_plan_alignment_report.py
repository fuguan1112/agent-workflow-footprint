"""Tests for the descriptive plan-alignment report."""

from __future__ import annotations

import json
import importlib.util
import shutil
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "report_plan_alignment", ROOT / "scripts" / "report_plan_alignment.py",
)
assert spec is not None and spec.loader is not None
report_plan_alignment = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = report_plan_alignment
spec.loader.exec_module(report_plan_alignment)
attribution_reasons = report_plan_alignment.attribution_reasons
build_report = report_plan_alignment.build_report
collect_runs = report_plan_alignment.collect_runs
render_markdown = report_plan_alignment.render_markdown

TEMP_ROOT = ROOT / "runs" / "_tmp_plan_alignment"


def _eval(episode_id: str, relation: str, **alignment) -> dict:
    return {
        "episode_id": episode_id,
        "status": "pass",
        "task_outcome": "pass",
        "plan_alignment": {"plan_relation": relation, **alignment},
        "joint_outcome": "success_and_followed" if relation == "aligned" else "success_but_diverged",
    }


class PlanAlignmentReportTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = TEMP_ROOT / uuid.uuid4().hex
        self.root.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def write(self, relative: str, payload: dict) -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_attribution_reasons_cover_each_signal(self) -> None:
        reasons = attribution_reasons({
            "plan_relation": "diverged",
            "unplanned_tool_calls": 2,
            "unmatched_plan_steps": 1,
            "order_violations": 1,
            "nodes": {"plan_only": 1, "exec_only": 2},
            "edges": {"plan_only": 1, "exec_only": 0},
        })
        self.assertEqual(reasons, [
            "extra_tool_calls", "skipped_plan_steps", "order_violation",
            "plan_shape_missing", "unplanned_nodes",
        ])
        self.assertEqual(attribution_reasons({"plan_relation": "diverged"}), ["other_divergence"])

    def test_collects_family_and_standalone_runs_only(self) -> None:
        self.write("code-repair/ep-a/eval.json", _eval("ep-a", "diverged", unplanned_tool_calls=1))
        self.write("fs-001-deepseek-01/eval.json", _eval("fs-001-deepseek-01", "not_applicable"))
        self.write("analysis/plan_alignment.json", {"not": "a run"})
        rows = collect_runs(self.root)
        self.assertEqual(len(rows), 2)
        by_id = {row["episode_id"]: row for row in rows}
        self.assertEqual(by_id["ep-a"]["family"], "code-repair")
        self.assertEqual(by_id["fs-001-deepseek-01"]["family"], "standalone")
        self.assertEqual(by_id["ep-a"]["attribution_reasons"], ["extra_tool_calls"])

    def test_report_groups_and_renders(self) -> None:
        self.write("code-repair/ep-a/eval.json", _eval("ep-a", "diverged", unplanned_tool_calls=1))
        self.write("code-repair/ep-b/eval.json", _eval("ep-b", "aligned"))
        report = build_report(collect_runs(self.root))
        self.assertEqual(report["summary"]["runs"], 2)
        self.assertEqual(report["summary"]["plan_relation"]["diverged"], 1)
        self.assertEqual(report["summary"]["by_family"]["code-repair"]["diverged"], 1)
        markdown = render_markdown(report)
        self.assertIn("ep-a", markdown)
        self.assertIn("extra_tool_calls", markdown)


if __name__ == "__main__":
    unittest.main()
