"""Tests for the S9 Go/No-Go checker."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s9_go_nogo_script", ROOT / "scripts" / "s9_go_nogo.py")
assert spec is not None and spec.loader is not None
s9 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = s9
spec.loader.exec_module(s9)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def row(run_id: str, status: str, *, diverged: bool = True, coverage: float = 1.0, depth_ratio: float = 4.0,
        order: int = 0, rework: dict | None = None, gate_simulated: bool = True,
        gate_decision: str | None = "approve", gate_wait_ms: float | None = 10.0,
        gate_mode: str = "scripted_user") -> dict:
    return {
        "run_id": run_id, "status": status, "plan_relation": "diverged" if diverged else "aligned",
        "plan_coverage": coverage, "depth_ratio": depth_ratio, "order_violations": order,
        "rework_reasons": rework or {}, "gate_simulated": gate_simulated,
        "gate_decision": gate_decision, "gate_wait_ms": gate_wait_ms, "gate_mode": gate_mode,
    }


class S9HelpersTest(unittest.TestCase):
    def test_workflow_signal_passes_and_separates_errors(self) -> None:
        report = {"rows": [
            row("r1", "pass"),
            row("r2", "fail", rework={"tool_error": 1}),
            row("r3", "pass", rework={"repeated_validation": 2}),
            row("r4", "pass", diverged=False, rework={"tool_error": 1, "repeated_execution": 1}),
            row("r5", "error", diverged=False, gate_wait_ms=None, gate_decision=None),
        ]}
        result = s9.analyze_workflow(report)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["valid_runs"], 4)
        self.assertEqual(result["error_runs"], 1)
        self.assertEqual(result["deviation_runs"], 3)
        self.assertEqual(result["deviation_ratio"], 0.75)
        self.assertEqual(result["rework_total"], 5)
        self.assertEqual(len(result["rework_counts"]), 3)
        self.assertEqual(result["gate_nonzero_wait_runs"], 4)

    def test_workflow_signal_fails_without_enough_rework_classes(self) -> None:
        report = {"rows": [row("r1", "pass", gate_wait_ms=0.0), row("r2", "pass", diverged=False, gate_wait_ms=0.0)]}
        result = s9.analyze_workflow(report)
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["rework_classes_ge_3"])
        self.assertFalse(result["checks"]["nonzero_simulated_gate_wait"])

    def test_calibration_signal(self) -> None:
        calibration = {"summary": {"rows": [
            {"size": 0, "tools_count": 0, "schema_chars": 0, "cold_prompt_tokens": 80, "prompt_tokens": [80, 80], "cached_tokens": [0, 0], "cold_ttft_ms": 300.0, "warm_ttft_ms": 250.0},
            {"size": 5, "tools_count": 5, "schema_chars": 2000, "cold_prompt_tokens": 900, "prompt_tokens": [900, 900], "cached_tokens": [0, 500], "cold_ttft_ms": 300.0, "warm_ttft_ms": 280.0},
            {"size": 40, "tools_count": 40, "schema_chars": 10000, "cold_prompt_tokens": 3200, "prompt_tokens": [3200, 3200], "cached_tokens": [0, 3000], "cold_ttft_ms": 300.0, "warm_ttft_ms": 280.0},
        ]}}
        result = s9.analyze_calibration(calibration)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["prompt_40_to_0_ratio"], 40.0)
        self.assertEqual(result["warm_cache_hit_ratios_by_size"], {"5": 0.5556, "40": 0.9375})

    def test_separation_tool_utilization_and_decision(self) -> None:
        report = {
            "summary": {
                "by_profile": {
                    "oracle": {"pass_rate_overall": 1.0, "tokens_mean_success": 100.0, "goodput_success_per_million_tokens": 10.0},
                    "pool20": {"pass_rate_overall": 0.5, "tokens_mean_success": 200.0, "goodput_success_per_million_tokens": 2.5},
                },
                "tool_profile_stats": {
                    "oracle": {"runs": 1, "tool_calls": 10, "distractor_tool_calls": 0, "distractor_call_ratio": 0.0, "invalid_tool_calls": 0, "invalid_call_ratio": 0.0, "tools_count_mean": 4.0},
                    "pool20": {"runs": 1, "tool_calls": 100, "distractor_tool_calls": 2, "distractor_call_ratio": 0.02, "invalid_tool_calls": 1, "invalid_call_ratio": 0.01, "tools_count_mean": 20.0},
                },
            },
        }
        probe = {"summary": {"group_count": 12, "warm_cache_hit_all": True, "pool40_within_10pct_vs_s3_prompt_delta": True, "pool40_within_10pct_vs_s3_schema_est": True, "rows": [{"group_id": "g", "task_id": "t", "profile": "pool40", "auto_prompt_tokens": 3000, "none_prompt_tokens": 80, "warm_cache_hit_all": True}]}}
        scripted = {"task_groups": 4, "complete": True, "comparisons": []}
        separation = s9.analyze_separation(report, probe, scripted)
        self.assertEqual(separation["status"], "pass")
        self.assertEqual(separation["declaration_tax"][0]["declaration_tokens"], 2920.0)
        tools = s9.analyze_tool_utilization(report)
        self.assertEqual(tools["status"], "pass_with_warning")
        self.assertTrue(tools["warning"])
        decision = s9.decide({"a": {"status": "pass"}, "b": {"status": "not_checked"}, "c": {"status": "pass_with_warning"}})
        self.assertEqual(decision["decision"], "no_go_for_expansion_pending_checks")
        self.assertEqual(decision["not_checked_criteria"], ["b"])
        self.assertEqual(decision["warning_criteria"], ["c"])


class S9RunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = ROOT / "runs" / "_test_s9_go_nogo"
        shutil.rmtree(self.tmp, ignore_errors=True)
        self.tmp.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_simulated_user_scans_samples_without_human(self) -> None:
        write_json(self.tmp / "l1-x-gate-random-s0" / "run_meta.json", {"gate_mode": "scripted_user", "gate_policy_id": "random", "gate_decision": "reject", "rejection_count": 1})
        write_json(self.tmp / "l1-x-gate-random-s0" / "eval.json", {"status": "fail"})
        write_json(self.tmp / "l1-x-llmuser-lenient-s0" / "run_meta.json", {"gate_mode": "llm_user", "gate_decision": "approve", "rejection_count": 0})
        write_json(self.tmp / "l1-x-llmuser-lenient-s0" / "eval.json", {"status": "pass"})
        report = {"rows": [row("r1", "pass")]}
        result = s9.analyze_simulated_user(report, self.tmp)
        self.assertEqual(result["status"], "not_checked")
        self.assertEqual(result["samples_by_mode"]["scripted_user"]["rejects"], 1)
        self.assertEqual(result["samples_by_mode"]["llm_user"]["runs"], 1)
        self.assertFalse(result["checks"]["human_calibration_s6_5_present"])

    def test_main_writes_deterministic_outputs(self) -> None:
        write_json(self.tmp / "pilot_report.json", {"rows": [row("r1", "pass")]})
        write_json(self.tmp / "cal.json", {"summary": {"rows": [
            {"size": 0, "tools_count": 0, "cold_prompt_tokens": 80, "prompt_tokens": [80, 80], "cached_tokens": [0, 0], "cold_ttft_ms": 300.0, "warm_ttft_ms": 280.0},
            {"size": 40, "tools_count": 40, "cold_prompt_tokens": 3200, "prompt_tokens": [3200, 3200], "cached_tokens": [0, 3000], "cold_ttft_ms": 300.0, "warm_ttft_ms": 280.0},
        ]}})
        write_json(self.tmp / "probe.json", {"summary": {"group_count": 12, "warm_cache_hit_all": True, "pool40_within_10pct_vs_s3_prompt_delta": True, "pool40_within_10pct_vs_s3_schema_est": True, "rows": []}})
        out = self.tmp / "out"
        args = ["--runs-root", str(self.tmp), "--report", str(self.tmp / "pilot_report.json"), "--calibration", str(self.tmp / "cal.json"), "--probe", str(self.tmp / "probe.json"), "--out-dir", str(out)]
        self.assertEqual(s9.main(args), 0)
        first = (out / "s9_go_nogo.json").read_text(encoding="utf-8")
        self.assertEqual(s9.main(args), 0)
        second = (out / "s9_go_nogo.json").read_text(encoding="utf-8")
        self.assertEqual(first, second)
        self.assertIn("S9 Go/No-Go 检查", (out / "s9_go_nogo.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
