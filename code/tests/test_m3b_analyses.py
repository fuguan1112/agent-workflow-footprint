"""Unit tests for M3-B scripts: tool pool, blind cross-family, plan divergence, and engine coupling."""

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
blind_audit = _load("blind_audit", CODE_ROOT / "scripts" / "blind_audit.py")
tool_pool_mod = _load("analyze_tool_pool", CODE_ROOT / "scripts" / "analyze_tool_pool.py")
div_mod = _load("analyze_plan_divergence", CODE_ROOT / "scripts" / "analyze_plan_divergence.py")
eng_mod = _load("analyze_engine_coupling", CODE_ROOT / "scripts" / "analyze_engine_coupling.py")
bench_mod = _load("run_hitl_kv_benchmark", CODE_ROOT / "scripts" / "run_hitl_kv_benchmark.py")


class M3BBuildersTest(unittest.TestCase):
    def test_flash_pool40_and_qwen_pool20_episode_build(self) -> None:
        ep_flash = run_cmp.build_episode("l1-iris-001", "flash", seed=0, profile="pool40")
        self.assertEqual(ep_flash["episode_id"], "l1-iris-001-modelcmp-flash-s0-pool40")
        self.assertEqual(ep_flash["agent"]["model"], "deepseek-flash")
        self.assertEqual(ep_flash["tool_profile"], "pool40")

        ep_qwen = run_cmp.build_episode("l1-swe-001", "qwen35flash", seed=0, profile="pool20")
        self.assertEqual(ep_qwen["episode_id"], "l1-swe-001-modelcmp-qwen35flash-s0-pool20")
        self.assertEqual(ep_qwen["tool_profile"], "pool20")
        self.assertEqual(ep_qwen["planner"]["extra_body"], {"enable_thinking": False})

        ep_q30 = run_cmp.build_episode("l1-iris-001", "qwen3_30b", seed=0, profile="oracle")
        self.assertEqual(ep_q30["episode_id"], "l1-iris-001-modelcmp-qwen3_30b-s0-oracle")
        self.assertEqual(ep_q30["agent"]["model"], "Qwen3-30B-A3B-Instruct-2507")
        self.assertTrue(ep_q30["engine_metrics"]["enabled"])

    def test_blind_episode_cfg_for_qwen35flash_and_kimi32flash(self) -> None:
        qwen_cfg = blind_audit.build_blind_episode_cfg("l1-iris-001", 0, variant="qwen35flash", code_root=CODE_ROOT)
        self.assertEqual(qwen_cfg["episode_id"], "l1-iris-001-blind-qwen35flash-s0-oracle")
        self.assertEqual(qwen_cfg["task"], "tasks/l1-iris-001-blind/task.json")
        self.assertEqual(qwen_cfg["planner"]["extra_body"], {"enable_thinking": False})

        kimi_cfg = blind_audit.build_blind_episode_cfg("l1-iris-001", 1, variant="kimi32flash", code_root=CODE_ROOT)
        self.assertEqual(kimi_cfg["episode_id"], "l1-iris-001-blind-kimi32flash-s1-oracle")
        self.assertEqual(kimi_cfg["agent"]["temperature"], 1.0)
        self.assertEqual(kimi_cfg["planner"]["temperature"], 1.0)


class M3BOfflineAnalyzersTest(unittest.TestCase):
    def test_tool_pool_empty_runs_renders_clean_markdown_and_svg(self) -> None:
        tmp = CODE_ROOT / "runs" / "_m3b_test_empty"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        rep = tool_pool_mod.build_tool_pool_report(runs_root=tmp, seed=0)
        self.assertEqual(rep["schema_version"], "tool_pool_cross_family.v1")
        self.assertIn("paired_token_delta_pct", rep["families"]["deepseek"]["profiles"]["pool40"])
        rep_multi = tool_pool_mod.build_tool_pool_report(runs_root=tmp, seeds=(0, 1))
        self.assertEqual(rep_multi["families"]["deepseek"]["profiles"]["pool40"]["runs_expected"], 16)
        self.assertEqual(sorted(rep_multi["families"]["deepseek"]["profiles"]["pool40"]["by_seed"].keys()), ["0", "1"])
        md = tool_pool_mod.render_tool_pool_markdown(rep_multi)
        svg = tool_pool_mod.render_tool_pool_svg(rep_multi)
        self.assertIn("DeepSeek-Flash", md)
        self.assertIn("Seed 0 vs. Seed 1", md)
        self.assertIn("<svg", svg)

    def test_plan_divergence_classify_and_empty_render(self) -> None:
        self.assertEqual(div_mod.classify_run_id("code-repair-001-deepseek-02"), "L0-base")
        self.assertEqual(div_mod.classify_run_id("l1-iris-001-pilot-s0-oracle"), "L1-guided-flash")
        self.assertEqual(div_mod.classify_run_id("l1-iris-001-blind-qwen35flash-s0-oracle"), "L1-blind-qwen35flash")
        self.assertEqual(div_mod.classify_run_id("l1-swe-001-modelcmp-flash-s0-pool40"), "L1-pool40-all")
        self.assertEqual(div_mod.classify_run_id("l1-iris-001-pilot-s1-pool20"), "L1-pool20-all")
        self.assertEqual(div_mod.classify_run_id("l1-swe-001-modelcmp-qwen35flash-s1-pool20"), "L1-pool20-all")
        self.assertEqual(div_mod.classify_run_id("l1-swe-001-modelcmp-flash-s1-pool40"), "L1-pool40-all")
        self.assertEqual(div_mod.classify_run_id("l1-swe-001-modelcmp-qwen3_30b-s1-oracle"), "L1-guided-qwen3_30b")
        self.assertEqual(div_mod.classify_run_id("l2-sciml-001-kimi32flash-s1-oracle"), "L2-kimi32flash")
        self.assertIsNone(div_mod.classify_run_id("fs-001-scripted"))

        tmp = CODE_ROOT / "runs" / "_m3b_test_div_empty"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        rep = div_mod.build_plan_divergence_report(runs_root=tmp)
        self.assertEqual(rep["total_classified_runs"], 0)
        self.assertIn("<svg", div_mod.render_plan_divergence_svg(rep))

    def test_engine_coupling_renders_cleanly_on_empty_dir(self) -> None:
        tmp = CODE_ROOT / "runs" / "_m3b_test_eng_empty"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        rep = eng_mod.build_engine_coupling_report(runs_root=tmp)
        self.assertEqual(rep["schema_version"], "engine_load_coupling.v1")
        self.assertIn("normal_req_count", rep["vllm_telemetry"]["qwen7b_l1"])
        self.assertIn("rework_req_count", rep["vllm_telemetry"]["qwen7b_l1"])
        self.assertEqual(len(rep["hitl_kv_simulation"]["policies"]), 5)
        md = eng_mod.render_engine_coupling_markdown(rep)
        self.assertIn("Gate-Aware-Offload", md)
        self.assertIn("<svg", eng_mod.render_vllm_coupling_svg(rep))
        self.assertIn("<svg", eng_mod.render_hitl_kv_svg(rep))
        self.assertIn("<svg", eng_mod.render_hitl_kv_real_vllm_svg(rep))

    def test_hitl_kv_benchmark_helpers(self) -> None:
        p1 = bench_mod.build_session_prefix("hbm_lru", 4, 0, target_prompt_tokens=500)
        p2 = bench_mod.build_session_prefix("hbm_lru", 4, 1, target_prompt_tokens=500)
        self.assertNotEqual(p1, p2)
        parsed = bench_mod.parse_prometheus_metrics(
            "vllm:kv_cache_usage_perc{engine=\"0\"} 0.42\nvllm:num_preemptions_total 3\n"
        )
        self.assertEqual(parsed["kv_cache_usage_perc"], 0.42)
        self.assertEqual(parsed["num_preemptions_total"], 3.0)


if __name__ == "__main__":
    unittest.main()
