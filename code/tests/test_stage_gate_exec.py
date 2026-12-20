"""Tests for the execution, stage and human-gate tool layer."""

from __future__ import annotations

import json
import shutil
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

from runner.metrics import stage_summary
from runner.orchestrator import run_episode
from runner.tools import ToolRuntime, build_registry

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def working_dir(name: str):
    """Use a workspace-local scratch dir; the DSH sandbox blocks OS temp."""
    path = ROOT / "runs" / "_stage_gate_tests" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class ExecutionToolTest(unittest.TestCase):
    def test_filesystem_mcp_roundtrips_unicode_minus(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["filesystem.mcp"])
            try:
                tools = ToolRuntime(workspace, registry=registry)
                content = "mean body mass: 674.65 g \u2212 reference\n"
                write = tools.call("filesystem.mcp", {
                    "op": "write", "path": "report/report.md", "content": content,
                })
                self.assertEqual(write.status, "ok", write.error)
                read = tools.call("filesystem.mcp", {
                    "op": "read", "path": "report/report.md",
                })
                self.assertEqual(read.status, "ok", read.error)
                self.assertEqual(read.content, content)
            finally:
                registry.close()

    def test_python_inline_writes_workspace_file(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["python.local"])
            tools = ToolRuntime(workspace, registry=registry)
            result = tools.call("python.local", {
                "op": "run",
                "code": (
                    "from pathlib import Path\n"
                    "Path('out').mkdir(exist_ok=True)\n"
                    "Path('out/result.txt').write_text('ok', encoding='utf-8')\n"
                    "print('done')\n"
                ),
            })
            self.assertEqual(result.status, "ok", result.error)
            payload = json.loads(result.content)
            self.assertEqual(payload["exit_code"], 0)
            self.assertIn("done", payload["stdout_tail"])
            self.assertTrue((workspace / "out" / "result.txt").is_file())
            self.assertEqual(result.meta.get("exec_mode"), "local_deterministic")

    def test_python_rejects_both_path_and_code(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["python.local"])
            tools = ToolRuntime(workspace, registry=registry)
            result = tools.call("python.local", {
                "op": "run",
                "path": "main.py",
                "code": "print('x')",
            })
            self.assertEqual(result.status, "error")
            self.assertEqual(result.failure_origin, "policy")
            self.assertIn("exactly one of", result.error or "")

    def test_stage_mark_records_metadata(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["stage.mark"])
            tools = ToolRuntime(workspace, registry=registry)
            result = tools.call("stage.mark", {
                "op": "start", "stage": "experiment", "note": "begin",
            })
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(result.meta.get("stage"), "experiment")
            self.assertEqual(result.meta.get("stage_op"), "start")

    def test_gate_waits_for_decision_file(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["gate.request"], gate_options={"mode": "human"})
            tools = ToolRuntime(workspace, registry=registry)

            def approve() -> None:
                time.sleep(0.2)
                gates = workspace / "gates"
                gates.mkdir(parents=True, exist_ok=True)
                (gates / "g1.json").write_text(
                    json.dumps({"decision": "approve", "by": "test"}),
                    encoding="utf-8",
                )

            thread = threading.Thread(target=approve)
            thread.start()
            try:
                result = tools.call("gate.request", {
                    "op": "request", "gate_id": "g1", "timeout_s": 5,
                })
            finally:
                thread.join(timeout=5)
            self.assertEqual(result.status, "ok", result.error)
            payload = json.loads(result.content)
            self.assertEqual(payload["decision"], "approve")
            self.assertEqual(result.meta.get("gate_decision"), "approve")
            self.assertGreaterEqual(payload["wait_ms"], 100)

    def test_gate_timeout_returns_pending(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            workspace = Path(tmp) / "workspace"
            registry = build_registry(workspace, None, ["gate.request"], gate_options={"mode": "human"})
            tools = ToolRuntime(workspace, registry=registry)
            result = tools.call("gate.request", {
                "op": "request", "gate_id": "missing", "timeout_s": 0,
            })
            self.assertEqual(result.status, "ok", result.error)
            payload = json.loads(result.content)
            self.assertEqual(payload["decision"], "pending")
            self.assertTrue(payload["timed_out"])


class StageSummaryTest(unittest.TestCase):
    def test_pairs_start_and_end_with_duration(self) -> None:
        events = [
            {"type": "stage_start", "seq": 1, "step_id": 2, "ts": "2026-01-01T00:00:00+00:00", "stage": "a", "note": "begin"},
            {"type": "stage_end", "seq": 2, "step_id": 4, "ts": "2026-01-01T00:00:02.500000+00:00", "stage": "a", "stage_duration_ms": 2500.0},
        ]
        summary = stage_summary(events)
        self.assertEqual(summary["count"], 1)
        self.assertEqual(summary["open"], 0)
        self.assertEqual(summary["stages"][0]["duration_ms"], 2500.0)
        self.assertEqual(summary["total_ms"], 2500.0)

    def test_unclosed_stage_is_reported(self) -> None:
        summary = stage_summary([
            {"type": "stage_start", "seq": 1, "step_id": 2, "ts": "2026-01-01T00:00:00+00:00", "stage": "a"},
        ])
        self.assertEqual(summary["open"], 1)
        self.assertFalse(summary["stages"][0]["closed"])


class StageEpisodeTest(unittest.TestCase):
    def test_episode_traces_stage_events_and_summary(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            root = Path(tmp)
            initial = root / "initial"
            initial.mkdir()
            task = {
                "task_id": "stage-test-001",
                "version": "0.1",
                "family": "workflow",
                "prompt": "Mark a stage, run Python, and submit.",
                "initial_state": {"source": str(initial)},
                "tools": ["stage.mark", "python.local"],
                "plan_track": True,
                "success_check": [{"type": "file_exists", "path": "out/result.txt"}],
                "budget": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0, "max_usd": 0.0},
                "source": "synthetic",
                "license": "CC-BY-4.0",
                "state_scope": "episode_local",
                "min_resource_tier": "T0",
            }
            task_path = root / "task.json"
            task_path.write_text(json.dumps(task), encoding="utf-8")
            script = [
                {"type": "plan", "steps": ["start stage", "run python", "end stage", "submit"]},
                {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "experiment"}},
                {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": "from pathlib import Path\nPath('out').mkdir(exist_ok=True)\nPath('out/result.txt').write_text('ok', encoding='utf-8')\n"}},
                {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "experiment"}},
                {"type": "submit", "answer": "done"},
            ]
            script_path = root / "script.json"
            script_path.write_text(json.dumps(script), encoding="utf-8")
            episode = {
                "episode_id": "stage-test-001-scripted",
                "task": str(task_path),
                "agent": {"kind": "scripted", "script": str(script_path)},
                "limits": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0, "max_usd": 0.0},
                "tools": ["stage.mark", "python.local"],
                "tool_profile": "oracle",
                "seed": 0,
                "parallelism": 1,
            }
            episode_path = root / "episode.json"
            episode_path.write_text(json.dumps(episode), encoding="utf-8")
            runs_dir = root / "runs"
            result = run_episode(str(episode_path), runs_dir, force=True)
            self.assertEqual(result["eval"]["status"], "pass", result["eval"].get("checks"))
            run_dir = runs_dir / "stage-test-001-scripted"
            trace = [
                json.loads(line)
                for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len([row for row in trace if row["type"] == "stage_start"]), 1)
            self.assertEqual(len([row for row in trace if row["type"] == "stage_end"]), 1)
            summary = result["eval"]["stage_summary"]
            self.assertEqual(summary["count"], 1)
            self.assertEqual(summary["stages"][0]["stage"], "experiment")
            self.assertIsNotNone(summary["stages"][0]["duration_ms"])


if __name__ == "__main__":
    unittest.main()
