"""Tests for workflow.json / load.csv export and show_workflow."""

from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from runner.orchestrator import run_episode
from runner.planner import Planner
from runner.workflow import LOAD_COLUMNS, build_workflow, load_csv_rows, write_workflow

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "show_workflow_script", ROOT / "scripts" / "show_workflow.py",
)
show_workflow = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(show_workflow)


@contextmanager
def working_dir(name: str):
    path = ROOT / "runs" / "_workflow_tests" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_trace(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(event, ensure_ascii=False) for event in events]
    (run_dir / "trace.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def scripted_events() -> list[dict]:
    return [
        {"ts": "2026-12-15T10:00:00+0800", "seq": 1, "type": "episode_start",
         "episode_id": "synthetic-scripted", "task_id": "synthetic-task",
         "agent_kind": "scripted", "model": None, "tool_profile": "oracle",
         "tools_count": 4, "gate_mode": "scripted_user", "gate_simulated": True},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 2, "type": "plan",
         "node_id": "plan-1", "step_id": 1, "payload": ["start", "run", "gate", "submit"],
         "latency_ms": 0.1, "status": "ok"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 3, "type": "tool_call",
         "node_id": "n2", "step_id": 2, "parent_id": "plan-1", "tool": "stage.mark",
         "args": {"op": "start", "stage": "analysis"}, "latency_ms": 1.0, "status": "ok",
         "retry_count": 0},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 4, "type": "stage_start",
         "node_id": "s3", "step_id": 3, "parent_id": "n2", "stage": "analysis", "status": "ok"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 5, "type": "tool_call",
         "node_id": "n4", "step_id": 4, "parent_id": "n2", "tool": "python.local",
         "args": {"op": "run"}, "latency_ms": 20.0, "status": "ok", "retry_count": 0,
         "client_footprint": {"cpu_ms": 15.0, "rss_peak_mb": 50.0, "system_mem_used_mb": 1000.0}},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 6, "type": "stage_end",
         "node_id": "s5", "step_id": 5, "parent_id": "n4", "stage": "analysis",
         "stage_duration_ms": 20.0, "status": "ok"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 7, "type": "human_gate_open",
         "node_id": "g6", "step_id": 6, "parent_id": "n4", "gate_id": "pi_review",
         "gate_mode": "scripted_user", "gate_actor": "simulator", "gate_simulated": True,
         "status": "pending"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 8, "type": "tool_call",
         "node_id": "n6", "step_id": 6, "parent_id": "n4", "tool": "gate.request",
         "args": {"gate_id": "pi_review"}, "latency_ms": 12.0, "status": "ok",
         "gate_id": "pi_review", "gate_wait_ms": 10.0, "gate_simulated": True,
         "retry_count": 0},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 9, "type": "human_gate_decision",
         "node_id": "g6", "step_id": 6, "parent_id": "n4", "gate_id": "pi_review",
         "decision": "approve", "wait_ms": 10.0, "gate_simulated": True, "status": "ok"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 10, "type": "submit",
         "node_id": "n7", "step_id": 7, "parent_id": "n6", "payload": "done",
         "latency_ms": 0.2, "status": "ok"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 11, "type": "episode_end",
         "status": "submitted", "eval_status": "pass", "score": 1.0},
    ]


def llm_events() -> list[dict]:
    usage = {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300}
    return [
        {"ts": "2026-12-15T10:00:00+0800", "seq": 1, "type": "episode_start",
         "episode_id": "synthetic-llm", "task_id": "synthetic-task",
         "agent_kind": "openai", "model": "deepseek-flash"},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 2, "type": "plan",
         "node_id": "plan-1", "step_id": 0, "latency_ms": 10.0, "status": "ok",
         "planner_model": "deepseek-chat", "usage": usage},
        {"ts": "2026-12-15T10:00:00+0800", "seq": 3, "type": "llm_call",
         "node_id": "l0", "step_id": 0, "parent_id": None, "phase": "plan",
         "model": "deepseek-chat", "latency_ms": 10.0, "status": "ok", "usage": usage},
        {"ts": "2026-12-15T10:00:01+0800", "seq": 4, "type": "llm_call",
         "node_id": "l1", "step_id": 2, "parent_id": "plan-1", "phase": "exec",
         "model": "deepseek-flash", "latency_ms": 50.0, "ttft_ms": 12.0, "status": "ok",
         "prompt_tokens": 80, "completion_tokens": 20, "cached_tokens": 60,
         "total_tokens": 100, "tools_count": 20, "schema_chars": 5901},
        {"ts": "2026-12-15T10:00:01+0800", "seq": 5, "type": "tool_call",
         "node_id": "n1", "step_id": 2, "parent_id": "plan-1", "tool": "filesystem.mcp",
         "args": {"op": "read"}, "latency_ms": 5.0, "status": "ok", "retry_count": 0},
        {"ts": "2026-12-15T10:00:02+0800", "seq": 6, "type": "submit",
         "node_id": "n2", "step_id": 3, "parent_id": "n1", "payload": "done",
         "latency_ms": 1.0, "status": "ok"},
    ]


class WorkflowBuilderTests(unittest.TestCase):
    def test_scripted_graph_gate_rewiring_and_stage_spans(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            write_trace(tmp, scripted_events())
            workflow = build_workflow(tmp)
        nodes = {node["id"]: node for node in workflow["nodes"]}
        self.assertEqual(set(nodes), {"plan-1", "n2", "n4", "n6", "g6", "n7"})
        self.assertEqual(nodes["n4"]["stage"], "analysis")
        self.assertEqual(nodes["g6"]["kind"], "gate_wait")
        self.assertEqual(nodes["g6"]["parent_id"], "n6")
        self.assertEqual(nodes["n6"]["active_ms"], 2.0)
        self.assertEqual(nodes["n7"]["parent_id"], "g6")
        edges = {(edge["from"], edge["to"], edge["type"]) for edge in workflow["edges"]}
        self.assertIn(("n6", "g6", "gate_wait"), edges)
        self.assertIn(("g6", "n7", "parent"), edges)
        self.assertNotIn(("n6", "n7", "parent"), edges)
        derived = workflow["derived"]
        self.assertFalse(derived["has_cycle"])
        self.assertEqual(derived["critical_path"]["node_ids"],
                         ["plan-1", "n2", "n4", "n6", "g6", "n7"])
        self.assertAlmostEqual(derived["critical_path"]["wait_ms"], 10.0)
        self.assertAlmostEqual(derived["critical_path"]["duration_ms"], 33.3)
        self.assertAlmostEqual(derived["gate_wait_ratio"], round(10.0 / 33.3, 4))
        self.assertEqual(derived["stage_spans"][0]["stage"], "analysis")
        self.assertEqual(derived["stage_spans"][0]["duration_ms"], 20.0)
        self.assertEqual(workflow["summary"]["tokens"], 0)
        self.assertEqual(workflow["summary"]["gate_mode"], "scripted_user")
        self.assertTrue(workflow["summary"]["gate_simulated"])

    def test_llm_step_edge_plan_merge_and_token_split(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            write_trace(tmp, llm_events())
            workflow = build_workflow(tmp)
        nodes = {node["id"]: node for node in workflow["nodes"]}
        self.assertEqual(set(nodes), {"plan-1", "l1", "n1", "n2"})
        self.assertEqual(nodes["plan-1"]["model"], "deepseek-chat")
        self.assertEqual(nodes["plan-1"]["total_tokens"], 300)
        self.assertEqual(nodes["l1"]["total_tokens"], 100)
        self.assertEqual(nodes["l1"]["cached_tokens"], 60)
        edges = {(edge["from"], edge["to"], edge["type"]) for edge in workflow["edges"]}
        self.assertIn(("l1", "n1", "step"), edges)
        self.assertEqual(workflow["derived"]["critical_path"]["node_ids"],
                         ["plan-1", "l1", "n1", "n2"])
        summary = workflow["summary"]
        self.assertEqual(summary["plan_tokens"], 300)
        self.assertEqual(summary["exec_tokens"], 100)
        self.assertEqual(summary["tokens"], 400)
        self.assertIsNone(summary["tool_profile"])

    def test_cycle_is_reported_without_longest_path(self) -> None:
        events = [
            {"ts": "2026-12-15T10:00:00+0800", "seq": 1, "type": "plan",
             "node_id": "plan-1", "step_id": 1, "latency_ms": 1.0, "status": "ok"},
            {"ts": "2026-12-15T10:00:00+0800", "seq": 2, "type": "tool_call",
             "node_id": "n2", "step_id": 2, "parent_id": "n3", "tool": "python.local",
             "latency_ms": 1.0, "status": "ok"},
            {"ts": "2026-12-15T10:00:00+0800", "seq": 3, "type": "tool_call",
             "node_id": "n3", "step_id": 3, "parent_id": "n2", "tool": "python.local",
             "latency_ms": 1.0, "status": "ok"},
        ]
        with working_dir(self._testMethodName) as tmp:
            write_trace(tmp, events)
            workflow = build_workflow(tmp)
        derived = workflow["derived"]
        self.assertTrue(derived["has_cycle"])
        self.assertEqual(derived["cycle_count"], 1)
        self.assertIsNone(derived["depth"])
        self.assertEqual(derived["critical_path"]["node_ids"], [])
        self.assertTrue(any("cycle" in warning for warning in workflow["warnings"]))

    def test_missing_trace_and_bad_json_line_warn(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            empty = build_workflow(tmp)
            self.assertIn("trace.jsonl missing", empty["warnings"])
            self.assertEqual(empty["nodes"], [])
            (tmp / "trace.jsonl").write_text("{not json\n" + json.dumps(
                {"seq": 1, "type": "plan", "node_id": "plan-1", "latency_ms": 0.5}) + "\n",
                encoding="utf-8")
            partial = build_workflow(tmp)
        self.assertTrue(any("not valid JSON" in warning for warning in partial["warnings"]))
        self.assertEqual([node["id"] for node in partial["nodes"]], ["plan-1"])

    def test_write_workflow_and_load_csv(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            write_trace(tmp, scripted_events())
            workflow = write_workflow(tmp)
            self.assertTrue((tmp / "workflow.json").is_file())
            self.assertTrue((tmp / "load.csv").is_file())
            loaded = json.loads((tmp / "workflow.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], "workflow.v1")
            rows = load_csv_rows(workflow)
            self.assertEqual(len(rows), len(workflow["nodes"]))
            with (tmp / "load.csv").open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, LOAD_COLUMNS)
                csv_rows = list(reader)
            self.assertEqual(len(csv_rows), len(workflow["nodes"]))
            gate_row = next(row for row in csv_rows if row["node_id"] == "g6")
            self.assertEqual(gate_row["kind"], "gate_wait")
            self.assertEqual(gate_row["gate_simulated"], "true")
            self.assertEqual(gate_row["wait_ms"], "10.0")
            plan_row = next(row for row in csv_rows if row["node_id"] == "plan-1")
            self.assertEqual(plan_row["tool"], "")
            self.assertEqual(plan_row["gate_simulated"], "")


class ShowWorkflowTests(unittest.TestCase):
    def test_text_mermaid_json_and_rebuild(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            write_trace(tmp, scripted_events())
            workflow = show_workflow.load_workflow(tmp)
            text = show_workflow.render_text(workflow)
            self.assertIn("NODES", text)
            self.assertIn("plan-1", text)
            self.assertIn("gate_wait", text)
            self.assertIn("n6 --gate_wait--> g6", text)
            mermaid = show_workflow.render_mermaid(workflow)
            self.assertTrue(mermaid.startswith("flowchart TD"))
            self.assertIn("flowchart TD", mermaid)
            self.assertIn("gate_wait", mermaid)
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = show_workflow.main([str(tmp), "--format", "json"])
            self.assertEqual(code, 0)
            parsed = json.loads(buffer.getvalue())
            self.assertEqual(parsed["schema_version"], "workflow.v1")
            write_workflow(tmp)
            (tmp / "workflow.json").write_text(json.dumps({
                "schema_version": "workflow.v1", "summary": {"episode_id": "cached"},
                "nodes": [], "edges": [],
            }), encoding="utf-8")
            cached = show_workflow.load_workflow(tmp)
            self.assertEqual(cached["summary"]["episode_id"], "cached")

    def test_missing_run_returns_error(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            buffer = io.StringIO()
            with contextlib.redirect_stderr(buffer):
                code = show_workflow.main([str(tmp)])
        self.assertEqual(code, 1)
        self.assertIn("neither workflow.json nor trace.jsonl", buffer.getvalue())


class OrchestratorWorkflowTests(unittest.TestCase):
    def test_run_episode_writes_workflow_and_load(self) -> None:
        with working_dir(self._testMethodName) as tmp:
            initial = tmp / "initial"
            initial.mkdir()
            task = {
                "task_id": "workflow-test-001", "version": "0.1", "family": "workflow",
                "prompt": "Mark a stage, write a file, pass a scripted gate and submit.",
                "initial_state": {"source": str(initial)},
                "tools": ["stage.mark", "python.local", "gate.request"],
                "plan_track": True,
                "success_check": [{"type": "file_exists", "path": "out/result.txt"}],
                "budget": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0},
                "source": "synthetic", "license": "CC-BY-4.0",
                "state_scope": "episode_local", "min_resource_tier": "T0",
            }
            task_path = tmp / "task.json"
            task_path.write_text(json.dumps(task), encoding="utf-8")
            script = [
                {"type": "plan", "steps": ["start", "write", "gate", "end", "submit"]},
                {"type": "tool_call", "tool": "stage.mark", "args": {"op": "start", "stage": "analysis"}},
                {"type": "tool_call", "tool": "python.local", "args": {"op": "run",
                 "code": "from pathlib import Path\nPath('out').mkdir(exist_ok=True)\nPath('out/result.txt').write_text('ok', encoding='utf-8')\n"}},
                {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "pi_review", "timeout_s": 5}},
                {"type": "tool_call", "tool": "stage.mark", "args": {"op": "end", "stage": "analysis"}},
                {"type": "submit", "answer": "done"},
            ]
            script_path = tmp / "script.json"
            script_path.write_text(json.dumps(script), encoding="utf-8")
            episode = {
                "episode_id": "workflow-test-001-scripted",
                "task": str(task_path),
                "agent": {"kind": "scripted", "script": str(script_path)},
                "limits": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0},
                "tools": task["tools"], "seed": 0, "parallelism": 1,
                "gate_mode": "scripted_user", "gate_policy_id": "lenient",
            }
            episode_path = tmp / "episode.json"
            episode_path.write_text(json.dumps(episode), encoding="utf-8")
            runs_dir = tmp / "runs"
            result = run_episode(str(episode_path), runs_dir, force=True)
            self.assertEqual(result["eval"]["status"], "pass", result["eval"].get("checks"))
            run_dir = runs_dir / "workflow-test-001-scripted"
            self.assertTrue((run_dir / "workflow.json").is_file())
            self.assertTrue((run_dir / "load.csv").is_file())
            workflow = json.loads((run_dir / "workflow.json").read_text(encoding="utf-8"))
            self.assertEqual(workflow["summary"]["eval_status"], "pass")
            kinds = workflow["summary"]["kind_counts"]
            self.assertEqual(kinds.get("gate_wait"), 1)
            self.assertEqual(kinds.get("submit"), 1)
            self.assertEqual(workflow["derived"]["stage_spans"][0]["stage"], "analysis")
            self.assertTrue(workflow["summary"]["gate_simulated"])
            self.assertEqual(workflow["summary"]["gate_mode"], "scripted_user")
            gate_node = next(n for n in workflow["nodes"] if n["kind"] == "gate_wait")
            self.assertEqual(gate_node["gate_decision"], "approve")
            self.assertIsNotNone(gate_node["wait_ms"])
            with (run_dir / "load.csv").open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), len(workflow["nodes"]))


class PlannerDefaultTests(unittest.TestCase):
    def test_default_planner_model_is_chat(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            planner = Planner({}, [], task_id="t", episode_id="e", prompt="p", budget={})
        self.assertEqual(planner.model, "deepseek-chat")
        self.assertEqual(planner.max_tokens, 4096)

    def test_explicit_planner_override(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            planner = Planner(
                {"model": "planner-x", "max_tokens": 8192}, [],
                task_id="t", episode_id="e", prompt="p", budget={},
            )
        self.assertEqual(planner.model, "planner-x")
        self.assertEqual(planner.max_tokens, 8192)


if __name__ == "__main__":
    unittest.main()
