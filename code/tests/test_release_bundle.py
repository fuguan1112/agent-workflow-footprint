"""Unit tests for M4 release exporter, reproducibility runner, and engine window sensitivity."""

from __future__ import annotations

import importlib.util
import json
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


exp_mod = _load("export_release_bundle", CODE_ROOT / "scripts" / "export_release_bundle.py")
rep_mod = _load("reproduce_all_reports", CODE_ROOT / "scripts" / "reproduce_all_reports.py")
eng_mod = _load("analyze_engine_coupling", CODE_ROOT / "scripts" / "analyze_engine_coupling.py")


class ReleaseBundleTest(unittest.TestCase):
    def test_sanitize_value_scrubs_secrets_paths_and_emails(self) -> None:
        raw = {
            "path_win": r"D:\dsh-worker\agent-complex-work-workflow-dataset\code\runs\x",
            "path_user": r"C:\Users\alice\secret.txt",
            "path_linux": "/root/autodl-tmp/model",
            "secret": "Authorization: Bearer sk-1234567890abcdef12345",
            "email": "student2025@stu2025.jnu.edu.cn",
        }
        cleaned = exp_mod.sanitize_value(raw)
        blob = json.dumps(cleaned)
        self.assertNotIn("dsh-worker", blob)
        self.assertNotIn("alice", blob)
        self.assertNotIn("autodl", blob)
        self.assertNotIn("sk-1234567890", blob)
        self.assertNotIn("jnu.edu.cn", blob)

    def test_export_release_bundle_and_audit_on_synthetic_run(self) -> None:
        tmp = CODE_ROOT / "runs" / "_m4_release_test"
        shutil.rmtree(tmp, ignore_errors=True)
        runs_dir = tmp / "runs"
        out_dir = tmp / "release_v1"
        rdir = runs_dir / "l1-iris-001-pilot-s0-oracle"
        rdir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)

        (rdir / "eval.json").write_text(json.dumps({
            "task_id": "l1-iris-001",
            "status": "pass",
            "score": 1.0,
            "plan_relation": "diverged",
            "joint_outcome": "success_but_diverged",
            "token_usage": {"total_tokens": 1200, "plan_tokens": 200, "exec_tokens": 1000},
            "gate_mode": "scripted_user",
            "gate_simulated": True,
            "gate_wait_ms": 0,
        }), encoding="utf-8")
        (rdir / "run_meta.json").write_text(json.dumps({
            "task_id": "l1-iris-001",
            "model": "deepseek-flash",
            "tool_profile": "oracle",
            "seed": 0,
            "workspace": r"D:\dsh-worker\should_be_scrubbed",
        }), encoding="utf-8")
        (rdir / "workflow.json").write_text(json.dumps({
            "summary": {"steps": 4, "llm_calls": 2, "tool_calls": 3, "rework_execution_count": 1, "rework_interaction_count": 0},
            "derived": {"rework": {"by_layer": {"execution": {"count": 1}, "interaction": {"count": 0}}}, "extra": {}},
        }), encoding="utf-8")
        (rdir / "requests.json").write_text(json.dumps({
            "requests": [
                {"request_index": 1, "phase": "exec", "model": "deepseek-flash", "prompt_tokens": 500, "completion_tokens": 100, "cached_tokens": 400, "ttft_ms": 200.0, "latency_ms": 500.0, "messages": [{"role": "user", "content": "secret"}]}
            ]
        }), encoding="utf-8")
        (rdir / "tools.json").write_text(json.dumps({
            "tool_calls": [
                {"tool": "python.local", "mock": False, "args": {"n": 1}},
                {"tool": "fs.read", "mock": False, "args": {"n": "two", "nested": {}}},
            ]
        }), encoding="utf-8")
        (rdir / "stages.json").write_text(json.dumps({"stages": [{"stage": "analysis", "duration_ms": 100.0}]}), encoding="utf-8")

        res = exp_mod.export_release_bundle(runs_root=runs_dir, out_dir=out_dir, tasks_root=CODE_ROOT / "tasks")
        self.assertTrue(res["audit"]["ok"])
        self.assertEqual(res["audit"]["secret_leaks"], 0)
        self.assertEqual(res["audit"]["host_path_leaks"], 0)
        self.assertEqual(res["manifest"]["episodes_exported"], 1)
        req_line = (out_dir / "tables" / "requests.jsonl").read_text(encoding="utf-8").strip()
        self.assertNotIn("messages", json.loads(req_line))
        self.assertTrue((out_dir / "interop" / "otel_genai_spans.jsonl").is_file())
        self.assertTrue((out_dir / "interop" / "aiperf_replay_traces.jsonl").is_file())

        hf_card = out_dir / "README.md"
        self.assertTrue(hf_card.is_file())
        hf_text = hf_card.read_text(encoding="utf-8")
        self.assertIn("configs:", hf_text)
        self.assertIn("episodes.parquet", hf_text)

        import pyarrow.parquet as pq  # type: ignore

        for key, fmeta in res["manifest"]["files"].items():
            if fmeta["rows"] > 0:
                self.assertTrue(fmeta["parquet_written"], msg=f"parquet not written for {key}: {fmeta.get('parquet_error')}")
        self.assertEqual(pq.read_table(out_dir / "tables" / "episodes.parquet").num_rows, 1)
        self.assertEqual(pq.read_table(out_dir / "tables" / "tools.parquet").num_rows, 2)

    def test_reproduce_script_declares_expected_artifacts(self) -> None:
        self.assertEqual(len(rep_mod.COMMANDS), 5)
        self.assertEqual(len(rep_mod.EXPECTED_ARTIFACTS), 17)

    def test_engine_coupling_includes_window_sensitivity(self) -> None:
        tmp = CODE_ROOT / "runs" / "_m4_eng_test"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        rep = eng_mod.build_engine_coupling_report(runs_root=tmp)
        ws = rep["hitl_kv_simulation"]["window_sensitivity"]
        self.assertEqual(len(ws), 6)
        self.assertEqual({row["active_window_s"] for row in ws}, {15.0, 25.0, 45.0})


if __name__ == "__main__":
    unittest.main()
