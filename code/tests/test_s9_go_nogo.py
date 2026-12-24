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


def full_s8_report() -> dict:
    checks = {name: {"ok": True, "issues": [], "details": {}} for name in s9.S8_ACCEPTANCE_CHECKS}
    return {
        "complete": True,
        "acceptance": {"complete": True, "checks": checks, "failed": [], "not_checked": []},
        "bundle": {"traces_lines": 24, "groups_lines": 12},
        "environment": {
            "gpu": {"devices": ["NVIDIA GeForce RTX 4090"], "driver_version": "570.124.04", "memory_total_mib": 24564},
            "python": "3.12.3",
            "vllm_version": "0.11.0",
            "model_name": "Qwen2.5-7B-Instruct",
            "model_revision": "a" * 40,
            "model_revision_recorded_on_host": False,
            "max_model_len": 32768,
            "max_num_seqs_stage_a": 1,
            "max_num_seqs_stage_c": 8,
            "gpu_memory_utilization": 0.9,
            "enable_prefix_caching_stage_a": True,
            "enable_prefix_caching_stage_c": True,
            "kv_cache_size_tokens": 123776,
            "reset_prefix_cache": {"preflight_ok": True},
            "git": {"commit": "7e163ab"},
        },
        "trace_stage": {
            "summary": {
                "runs_expected": 24,
                "runs_with_results": 24,
                "expected_llm_calls": 465,
                "result_requests": 465,
                "status_counts": {"ok": 457, "skipped_context_overflow": 6, "error": 2, "unknown": 0},
            },
            "runs": [
                {
                    "run_id": "r1",
                    "prefix": {"all": {"prompt_tokens_total": 100, "cached_tokens_total": 60}},
                    "ttft_cold_p50_ms": 40.0,
                    "ttft_warm_p50_ms": 10.0,
                },
                {
                    "run_id": "r2",
                    "prefix": {"all": {"prompt_tokens_total": 300, "cached_tokens_total": 240}},
                    "ttft_cold_p50_ms": None,
                    "ttft_warm_p50_ms": 30.0,
                },
            ],
        },
        "group_stage": {
            "summary": {
                "groups_expected": 12,
                "groups_with_results": 12,
                "expected_requests": 48,
                "result_requests": 48,
            },
            "declaration_tax": [
                {
                    "task_id": "l1-iris-001",
                    "profiles": [
                        {"profile": "oracle", "tools_count": 4, "cold_prompt_tokens": 641, "cold_ttft_ms": 109.748, "warm_ttft_p50_ms": 40.681, "warm_prefix_hit_rate": 0.998},
                        {"profile": "pool20", "tools_count": 20, "cold_prompt_tokens": 1731, "cold_ttft_ms": 208.37, "warm_ttft_p50_ms": 47.821, "warm_prefix_hit_rate": 0.998},
                    ],
                    "deltas_vs_oracle": {
                        "pool20": {
                            "cold_prompt_tokens": {"delta_vs_oracle": 1090.0, "ratio_vs_oracle": 2.7},
                            "cold_ttft_ms": {"delta_vs_oracle": 98.622, "ratio_vs_oracle": 1.899},
                            "warm_ttft_p50_ms": {"delta_vs_oracle": 7.14, "ratio_vs_oracle": 1.176},
                        }
                    },
                }
            ],
        },
        "pace_stage": {
            "summary": {
                "streams_expected": 4,
                "streams_with_results": 4,
                "expected_requests": 92,
                "result_requests": 92,
            },
            "queueing": {
                "observed_queueing": True,
                "waiting": {"available": True, "samples": 339, "positive_samples": 4, "max": 2.0},
                "running": {"available": True, "samples": 339, "positive_samples": 15, "max": 1.0},
                "conclusion": "observed queueing",
                "sampling_interval_ms": 150.0,
            },
        },
    }


class S9HelpersTest(unittest.TestCase):
    def test_workflow_signal_passes_and_separates_errors(self) -> None:
        report = {"rows": [
            row("r1", "pass"),
            row("r2", "fail", rework={"tool_error": 1, "gate_rejection": 1}),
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
        self.assertEqual(result["rework_total"], 6)
        self.assertEqual(len(result["rework_counts"]), 4)
        self.assertEqual(result["rework_by_layer"]["execution"]["count"], 5)
        self.assertEqual(result["rework_by_layer"]["execution"]["classes"], 3)
        self.assertEqual(result["rework_by_layer"]["interaction"]["count"], 1)
        self.assertEqual(result["rework_by_layer"]["interaction"]["classes"], 1)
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

    def test_s8_missing_report_is_not_checked(self) -> None:
        result = s9.analyze_s8_replay(None)
        self.assertEqual(result["status"], "not_checked")
        self.assertFalse(result["checks"]["s8_report_present"])
        self.assertFalse(result["checks"]["s8_acceptance_complete"])
        self.assertEqual(result["reason"], "s8_report_missing")
        self.assertIsNone(result["coverage"]["trace_runs_expected"])
        decision = s9.decide({
            "workflow_signal": {"status": "pass"},
            "simulated_user_credibility": {"status": "pass"},
            "s8_engine_replay": result,
        })
        self.assertEqual(decision["decision"], "no_go_for_expansion_pending_checks")
        self.assertEqual(decision["not_checked_criteria"], ["s8_engine_replay"])
        self.assertEqual(decision["scope_skipped"], ["S8 引擎回放 / 租 GPU（未提供完整报告）"])
        self.assertIn("引擎侧 KV/前缀缓存声明仍未闭合", " ".join(decision["notes"]))

    def test_s8_complete_report_passes_and_removes_skip(self) -> None:
        report = full_s8_report()
        result = s9.analyze_s8_replay(report)
        self.assertEqual(result["status"], "pass")
        self.assertTrue(all(result["checks"].values()))
        self.assertEqual(result["reason"], "ok")
        self.assertEqual(result["coverage"]["trace_runs_expected"], 24)
        self.assertEqual(result["coverage"]["trace_result_requests"], 465)
        self.assertEqual(result["coverage"]["group_result_requests"], 48)
        self.assertEqual(result["coverage"]["pace_result_requests"], 92)
        key = result["key_results"]
        self.assertAlmostEqual(key["trace_prefix_hit_rate"], 0.75)
        self.assertEqual(key["trace_ttft_ms"]["runs_with_cold"], 1)
        self.assertEqual(key["trace_ttft_ms"]["runs_with_warm"], 2)
        self.assertEqual(key["trace_ttft_ms"]["warm_p50_median_across_runs"], 20.0)
        tax = key["declaration_tax"][0]
        self.assertEqual(tax["task_id"], "l1-iris-001")
        self.assertEqual(tax["profiles"]["pool20"]["cold_prompt_tokens"], 1731)
        self.assertEqual(tax["deltas_vs_oracle"]["pool20"]["cold_prompt_tokens_ratio_vs_oracle"], 2.7)
        self.assertTrue(key["pace"]["observed_queueing"])
        self.assertEqual(key["environment"]["gpu_devices"], ["NVIDIA GeForce RTX 4090"])
        self.assertEqual(key["environment"]["kv_cache_size_tokens"], 123776)
        self.assertFalse(key["environment"]["model_revision_recorded_on_host"])
        decision = s9.decide({
            "workflow_signal": {"status": "pass"},
            "simulated_user_credibility": {"status": "pass"},
            "s8_engine_replay": result,
        })
        self.assertEqual(decision["decision"], "go_expand")
        self.assertEqual(decision["scope_skipped"], [])
        self.assertIn("S8 引擎回放报告验收完整并已读取", " ".join(decision["notes"]))

    def test_s8_incomplete_report_fails(self) -> None:
        report = full_s8_report()
        report["complete"] = False
        report["acceptance"]["complete"] = False
        report["acceptance"]["failed"] = ["environment_complete"]
        report["acceptance"]["checks"]["environment_complete"] = {"ok": False, "issues": ["missing model_revision"]}
        result = s9.analyze_s8_replay(report)
        self.assertEqual(result["status"], "fail")
        self.assertFalse(result["checks"]["s8_acceptance_complete"])
        self.assertFalse(result["checks"]["s8_environment_complete"])
        self.assertTrue(result["checks"]["s8_launch_config"])
        self.assertEqual(result["reason"], "s8_acceptance_incomplete")
        self.assertIn("environment_complete", result["note"])
        self.assertEqual(result["coverage"]["acceptance_failed"], ["environment_complete"])
        decision = s9.decide({
            "workflow_signal": {"status": "pass"},
            "simulated_user_credibility": {"status": "pass"},
            "s8_engine_replay": result,
        })
        self.assertEqual(decision["decision"], "no_go_fix_measurement")
        self.assertIn("s8_engine_replay", decision["failed_criteria"])
        self.assertEqual(decision["scope_skipped"], [])
        self.assertIn("验收未通过", " ".join(decision["notes"]))

    def test_simulated_user_fail_records_s6_5_scope_closure(self) -> None:
        decision = s9.decide({
            "workflow_signal": {"status": "pass"},
            "simulated_user_credibility": {"status": "fail"},
            "s8_engine_replay": {"status": "pass"},
        })
        self.assertEqual(decision["decision"], "go_expand")
        self.assertEqual(decision["failed_criteria"], [])
        self.assertEqual(
            [item["criterion"] for item in decision["known_limitations"]],
            ["simulated_user_credibility"],
        )
        joined = " ".join(decision["notes"])
        self.assertIn("S6.5 12 条人工门矩阵已补齐并验收", joined)
        self.assertIn("人均 rework_tokens=0", joined)
        self.assertIn("不扩展到新任务族", joined)

    def test_other_blocking_failure_still_blocks(self) -> None:
        decision = s9.decide({
            "workflow_signal": {"status": "fail"},
            "simulated_user_credibility": {"status": "fail"},
            "s8_engine_replay": {"status": "pass"},
        })
        self.assertEqual(decision["decision"], "no_go_fix_measurement")
        self.assertEqual(decision["failed_criteria"], ["workflow_signal"])
        self.assertEqual(
            [item["criterion"] for item in decision["known_limitations"]],
            ["simulated_user_credibility"],
        )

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

    def test_simulated_user_baseline_excludes_scripted_smoke_agents(self) -> None:
        human_id = "l1-penguins-001-s65-H1-01"
        write_json(self.tmp / human_id / "run_meta.json", {
            "task_id": "l1-penguins-001", "gate_mode": "human", "gate_decision": "approve",
            "rejection_count": 0, "rework_tokens": 0, "agent": {"kind": "openai"}, "llm_calls": 5,
        })
        write_json(self.tmp / human_id / "eval.json", {"status": "pass"})
        write_json(self.tmp / "analysis" / "human_gate_log.json", {
            "runs": [{"run_id": human_id, "gates": [{"gate_id": "pi_review", "decision": "approve"}]}],
            "summary": {"complete": True},
        })
        write_json(self.tmp / "l1-penguins-001-gate-random-s0" / "run_meta.json", {
            "task_id": "l1-penguins-001", "gate_mode": "scripted_user", "gate_decision": "reject",
            "rejection_count": 1, "rework_tokens": 0, "agent": {"kind": "scripted"}, "llm_calls": 0,
        })
        write_json(self.tmp / "l1-penguins-001-gate-random-s0" / "eval.json", {"status": "fail"})
        write_json(self.tmp / "l1-penguins-001-pilot-s0-oracle" / "run_meta.json", {
            "task_id": "l1-penguins-001", "gate_mode": "scripted_user", "gate_decision": "approve",
            "rejection_count": 0, "rework_tokens": 0, "agent": {"kind": "openai"}, "llm_calls": 10,
        })
        write_json(self.tmp / "l1-penguins-001-pilot-s0-oracle" / "eval.json", {"status": "pass"})
        result = s9.analyze_simulated_user({"rows": []}, self.tmp)
        scripted = [c for c in result["comparisons"] if c["baseline_mode"] == "scripted_user"][0]
        self.assertEqual(scripted["human_runs"], 1)
        self.assertEqual(scripted["baseline_runs"], 1)
        self.assertEqual(scripted["baseline_scripted_agent_runs_excluded"], 1)
        self.assertEqual(result["samples_by_mode"]["scripted_user"]["runs"], 2)
        self.assertEqual(result["samples_by_mode"]["scripted_user"]["real_agent_runs"], 1)
        self.assertEqual(result["samples_by_mode"]["human"]["real_agent_runs"], 1)

    def test_simulated_user_recomputes_edit_rework_from_trace(self) -> None:
        human_id = "l1-iris-001-s65-H1-01"
        write_json(self.tmp / human_id / "run_meta.json", {
            "task_id": "l1-iris-001", "gate_mode": "human", "gate_decision": "approve",
            "rejection_count": 0, "rework_tokens": 0, "agent": {"kind": "openai"}, "llm_calls": 5,
        })
        write_json(self.tmp / human_id / "eval.json", {"status": "pass"})
        events = [
            {"type": "human_gate_open", "gate_id": "pi_review", "gate_mode": "human"},
            {"type": "human_gate_decision", "gate_id": "pi_review", "decision": "edit"},
            {"type": "llm_call", "total_tokens": 300},
            {"type": "tool_call", "tool": "python.local"},
            {"type": "human_gate_open", "gate_id": "pi_review", "gate_mode": "human"},
            {"type": "human_gate_decision", "gate_id": "pi_review", "decision": "approve"},
        ]
        (self.tmp / human_id / "trace.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8",
        )
        samples = s9._sample_simulated_user_runs(self.tmp)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["rework_tokens"], 300)
        self.assertEqual(samples[0]["rework_llm_calls"], 1)
        self.assertEqual(samples[0]["rework_tool_calls"], 1)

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
        payload = json.loads(first)
        self.assertEqual(payload["criteria"]["s8_engine_replay"]["status"], "not_checked")
        self.assertIn("S8 引擎回放 / 租 GPU（未提供完整报告）", payload["decision"]["scope_skipped"])
        self.assertNotIn("s8_report", payload["inputs"])

    def test_main_reads_s8_report_and_renders_markdown(self) -> None:
        write_json(self.tmp / "pilot_report.json", {"rows": [row("r1", "pass")]})
        write_json(self.tmp / "cal.json", {"summary": {"rows": []}})
        write_json(self.tmp / "probe.json", {"summary": {"group_count": 12, "rows": []}})
        write_json(self.tmp / "analysis" / "s8_replay_report.json", full_s8_report())
        out = self.tmp / "out"
        args = ["--runs-root", str(self.tmp), "--report", str(self.tmp / "pilot_report.json"), "--calibration", str(self.tmp / "cal.json"), "--probe", str(self.tmp / "probe.json"), "--out-dir", str(out)]
        self.assertEqual(s9.main(args), 0)
        payload = json.loads((out / "s9_go_nogo.json").read_text(encoding="utf-8"))
        criterion = payload["criteria"]["s8_engine_replay"]
        self.assertEqual(criterion["status"], "pass")
        self.assertFalse(any("S8" in item for item in payload["decision"]["scope_skipped"]))
        self.assertIn("s8_replay_report.json", payload["inputs"]["s8_report"])
        markdown = (out / "s9_go_nogo.md").read_text(encoding="utf-8")
        self.assertIn("## s8_engine_replay：pass", markdown)
        self.assertIn("S8 报告验收完整", markdown)
        self.assertIn("轨迹 24/24", markdown)


if __name__ == "__main__":
    unittest.main()
