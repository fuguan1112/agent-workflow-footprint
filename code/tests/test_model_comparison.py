from __future__ import annotations

import importlib.util
import shutil
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_cmp = _load("run_model_comparison", CODE_ROOT / "scripts" / "run_model_comparison.py")
cmp = _load("compare_models", CODE_ROOT / "scripts" / "compare_models.py")


class RunModelComparisonTest(unittest.TestCase):
    def test_build_episode_keeps_controls_and_changes_only_executor(self) -> None:
        spec = run_cmp.build_episode("l1-iris-001", "v4pro")
        self.assertEqual(spec["agent"]["model"], "deepseek-v4-pro")
        self.assertEqual(spec["planner"]["model"], "deepseek-chat")
        self.assertEqual(spec["tool_profile"], "oracle")
        self.assertEqual(spec["gate_mode"], "scripted_user")
        self.assertEqual(spec["gate_policy_id"], "lenient")
        self.assertEqual(spec["seed"], 0)
        self.assertEqual(spec["limits"], {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000})
        self.assertNotIn("-pilot-", spec["episode_id"])
        self.assertIn("-modelcmp-v4pro-s0-oracle", spec["episode_id"])

    def test_all_tasks_have_matching_limits(self) -> None:
        for task_id in run_cmp.TASKS:
            spec = run_cmp.build_episode(task_id, "v4pro")
            self.assertEqual(spec["limits"], run_cmp.LIMITS_BY_TASK[task_id])
            self.assertNotIn("max_usd", spec["limits"])


class CompareModelsHelpersTest(unittest.TestCase):
    def test_request_metrics(self) -> None:
        requests = [
            {"phase": "plan", "prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 0, "ttft_ms": 100.0, "latency_ms": 200.0, "tools_count": 0, "schema_tokens_est": 0},
            {"phase": "exec", "prompt_tokens": 300, "completion_tokens": 20, "cached_tokens": 200, "ttft_ms": 300.0, "latency_ms": 400.0, "tools_count": 4, "schema_tokens_est": 459},
        ]
        metrics = cmp._request_metrics(requests)
        self.assertEqual(metrics["request_count"], 2)
        self.assertEqual(metrics["prompt_tokens_total"], 400)
        self.assertEqual(metrics["completion_tokens_total"], 30)
        self.assertEqual(metrics["cache_hit_ratio"], 0.5)
        self.assertEqual(metrics["mean_prompt_tokens"], 200.0)
        self.assertEqual(metrics["max_prompt_tokens"], 300)
        self.assertEqual(metrics["mean_ttft_ms"], 200.0)
        self.assertEqual(metrics["exec_schema_tokens_est"], 459)

    def test_feature_summary_counts_within_twenty_percent(self) -> None:
        pairs = [
            {"task_id": "a", "paired": True, "baseline": {"tokens": 100, "rework_execution_count": 0}, "comparison": {"tokens": 110, "rework_execution_count": 0}},
            {"task_id": "b", "paired": True, "baseline": {"tokens": 200, "rework_execution_count": 1}, "comparison": {"tokens": 400, "rework_execution_count": 2}},
        ]
        summary = cmp._feature_summary(pairs)
        tokens = summary["tokens"]
        self.assertEqual(tokens["n"], 2)
        self.assertEqual(tokens["within_20pct"], 1)
        self.assertEqual(tokens["median_ratio"], 1.55)
        self.assertEqual(tokens["per_task"]["a"]["ratio"], 1.1)
        self.assertEqual(summary["rework_execution_count"]["n"], 1)
        self.assertEqual(summary["rework_execution_count"]["median_ratio"], 2.0)
        self.assertIsNone(summary["rework_execution_count"]["per_task"]["a"]["ratio"])

    def test_aggregate_status_counts(self) -> None:
        pairs = [
            {"task_id": "a", "paired": True, "baseline": {"status": "pass", "tokens": 100, "model": "deepseek-flash", "planner_model": "deepseek-chat"}, "comparison": {"status": "pass", "tokens": 90, "model": "deepseek-v4-pro", "planner_model": "deepseek-chat"}},
            {"task_id": "b", "paired": True, "baseline": {"status": "pass", "tokens": 200, "model": "deepseek-flash", "planner_model": "deepseek-chat"}, "comparison": {"status": "error", "tokens": 50, "model": "deepseek-v4-pro", "planner_model": "deepseek-chat"}},
        ]
        agg = cmp._aggregate(pairs, "comparison")
        self.assertEqual(agg["runs"], 2)
        self.assertEqual(agg["status_counts"], {"pass": 1, "error": 1})
        self.assertEqual(agg["tokens"]["mean"], 70.0)
        self.assertEqual(agg["models"], ["deepseek-v4-pro"])

    def test_build_comparison_reports_missing_runs(self) -> None:
        tmp = CODE_ROOT / "runs" / "_model_cmp_tests" / "missing"
        shutil.rmtree(tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        data = cmp.build_comparison(tmp, "v4pro")
        self.assertFalse(data["complete"])
        self.assertEqual(data["n_pairs"], 0)
        self.assertEqual(len(data["issues"]), 16)
        markdown = cmp.render_markdown(data)
        self.assertIn("deepseek-flash vs DeepSeek-V4-Pro", markdown)
        self.assertIn("配对完成：0 / 8", markdown)

    def test_compare_limits_allows_only_nonbinding_token_cap_caveat(self) -> None:
        base = {"limits": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 800000}, "tokens": 200000}
        cmp_run = {"limits": {"max_steps": 60, "max_tool_calls": 80, "max_tokens": 1000000}, "tokens": 180000}
        issue, caveat = cmp._compare_limits(base, cmp_run)
        self.assertIsNone(issue)
        self.assertIsNotNone(caveat)
        self.assertIn("non-binding", caveat or "")
        hit_cap = dict(cmp_run, tokens=800000)
        issue2, caveat2 = cmp._compare_limits(base, hit_cap)
        self.assertIsNotNone(issue2)
        self.assertIsNone(caveat2)
        step_mismatch = {"limits": {"max_steps": 80, "max_tool_calls": 80, "max_tokens": 800000}, "tokens": 100}
        issue3, _ = cmp._compare_limits(base, step_mismatch)
        self.assertIsNotNone(issue3)

    def test_build_qwen7b_episode_enables_engine_metrics_and_cloud_host(self) -> None:
        spec = run_cmp.build_episode("l1-iris-001", "qwen7b", seed=1)
        self.assertEqual(spec["episode_id"], "l1-iris-001-modelcmp-qwen7b-s1-oracle")
        self.assertEqual(spec["agent"]["model"], "Qwen2.5-7B-Instruct")
        self.assertEqual(spec["planner"]["model"], "Qwen2.5-7B-Instruct")
        self.assertEqual(spec["agent"]["base_url"], "http://127.0.0.1:8000/v1")
        self.assertEqual(spec["engine_metrics"], {"enabled": True, "interval_ms": 150})
        self.assertEqual(spec["host"]["location"], "cloud_vm")

    def test_multi_comparison_and_svg_render(self) -> None:
        tmp = CODE_ROOT / "runs" / "_model_cmp_tests" / "multi"
        shutil.rmtree(tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        data = cmp.build_multi_comparison(tmp, variants=("v4pro", "qwen7b"), seeds=(0, 1))
        self.assertEqual(data["schema_version"], "model_comparison.v2")
        self.assertEqual(data["expected_cells_per_arm"], 16)
        self.assertFalse(data["complete"])
        md = cmp.render_multi_markdown(data)
        self.assertIn("跨家族多模型多 Seed 对比报告（V2）", md)
        svg = cmp.render_multi_svg(data)
        self.assertIn("<svg", svg)

    def test_build_qwen36flash_and_kimi32flash_episodes(self) -> None:
        qwen35_ep = run_cmp.build_episode("l1-iris-001", "qwen35flash", seed=0)
        self.assertEqual(qwen35_ep["agent"]["model"], "qwen3.5-flash")
        self.assertEqual(qwen35_ep["planner"]["extra_body"], {"enable_thinking": False})
        self.assertEqual(qwen35_ep["agent"]["extra_body"], {"thinking_budget": 8192})

        qwen_ep = run_cmp.build_episode("l1-iris-001", "qwen36flash", seed=0)
        self.assertEqual(qwen_ep["agent"]["model"], "qwen3.6-flash")
        self.assertEqual(qwen_ep["agent"]["temperature"], 0.2)
        self.assertEqual(qwen_ep["agent"]["api_key_env"], "QWEN_API_KEY")
        self.assertIn("dashscope.aliyuncs.com", qwen_ep["agent"]["base_url"])
        self.assertEqual(qwen_ep["planner"]["model"], "qwen3.6-flash")

        kimi_ep = run_cmp.build_episode("l1-iris-001", "kimi32flash", seed=0)
        self.assertEqual(kimi_ep["agent"]["model"], "kimi-k3.2-flash")
        self.assertEqual(kimi_ep["agent"]["temperature"], 1.0)
        self.assertEqual(kimi_ep["planner"]["temperature"], 1.0)
        self.assertEqual(kimi_ep["agent"]["api_key_env"], "KIMI_API_KEY")
        self.assertIn("api.moonshot.cn", kimi_ep["agent"]["base_url"])

    def test_multi_comparison_renders_provider_endpoints_and_cross_family(self) -> None:
        tmp = CODE_ROOT / "runs" / "_model_cmp_tests" / "multi_v3"
        shutil.rmtree(tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        data = cmp.build_multi_comparison(tmp, variants=("qwen36flash", "kimi32flash"), seeds=(0,))
        self.assertIn("stability_cross_family", data)
        md = cmp.render_multi_markdown(data)
        self.assertIn("Alibaba DashScope API", md)
        self.assertIn("Moonshot Cloud API", md)


if __name__ == "__main__":
    unittest.main()
