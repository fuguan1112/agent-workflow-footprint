"""B1.0 tests: contracts, registry footprint, planner, alignment, evaluator."""

from __future__ import annotations

import json
import shutil
import sqlite3
import unittest
from pathlib import Path
from unittest.mock import patch

from runner.agent import OpenAIAgent
from runner.alignment import compute_alignment
from runner.contracts import ContractError, validate_task
from runner.episode import Action, Observation
from runner.eval import Evaluator
from runner.planner import PlanParseError, PlanResult, normalize_plan
from runner.tools import FS_MANIFEST, ToolRuntime, build_registry


class _DummyAgent:
    def __init__(self, *args, **kwargs):
        self.calls = 0

    def act(self, obs):
        self.calls += 1
        if self.calls == 1:
            return Action(
                kind="tool_call", tool="fs", args={"op": "list", "path": "."},
                usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                latency_ms=1.0, model="fake",
            )
        return Action(
            kind="submit", answer="done",
            usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            latency_ms=1.0, model="fake",
        )


class _FakePlanner:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def plan(self):
        return PlanResult(
            plan=normalize_plan(
                {"steps": [
                    {"id": "s1", "action": "list files", "tool": "fs",
                     "args": {"op": "list", "path": "."}},
                    {"id": "s2", "action": "finish", "tool": None, "args": {}},
                ]},
                task_id="t", plan_id="p", source="fake", allowed_tools={"fs"},
            ),
            content="{}",
            usage={"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            latency_ms=2.0,
            model="fake-planner",
        )


def _task() -> dict:
    return {
        "version": "0.2",
        "task_id": "b1-test",
        "prompt": "list the workspace",
        "tools": ["fs"],
        "success_check": [{"type": "file_exists", "path": "out.txt"}],
        "budget": {"max_steps": 5, "max_tool_calls": 3},
        "plan_track": True,
        "initial_state": {"source": "initial"},
        "planner": {"enabled": True},
    }


class B1ContractTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_b1")
        if self.root.exists():
            shutil.rmtree(self.root)
        (self.root / "initial").mkdir(parents=True)
        (self.root / "initial" / "a.txt").write_text("hello", encoding="utf-8")

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_unknown_check_type_is_rejected(self):
        task = _task()
        task["success_check"] = [{"type": "no_such_check", "path": "x"}]
        with self.assertRaises(ContractError):
            validate_task(task)

    def test_v02_task_is_accepted(self):
        validate_task(_task())

    def test_registry_and_footprint(self):
        registry = build_registry(self.root / "initial", self.root / "initial", ["fs"])
        runtime = ToolRuntime(
            self.root / "initial", allowed=["fs"], registry=registry,
            sampling={"hz": 50}, measurement_location="local_baremetal",
        )
        obs = runtime.call("fs", {"op": "list", "path": "."})
        self.assertEqual(obs.status, "ok")
        self.assertEqual(obs.client_footprint["sampling_hz"], 50)
        self.assertIn("cpu_ms", obs.client_footprint)
        self.assertIn("rss_peak_mb", obs.client_footprint)
        self.assertEqual(obs.meta["authoritative"], True)

    def test_policy_error_has_policy_origin(self):
        runtime = ToolRuntime(
            self.root / "initial", allowed=["fs"],
            permissions={"fs": {"ops": ["list", "read"]}},
        )
        obs = runtime.call("fs", {"op": "write", "path": "x", "content": "x"})
        self.assertEqual(obs.status, "error")
        self.assertEqual(obs.failure_origin, "policy")

    def test_plan_normalization_direction_and_tool_guard(self):
        plan = normalize_plan(
            {"steps": [
                {"id": "s1", "action": "a", "tool": "fs", "args": {"op": "list"}},
                {"id": "s2", "action": "b", "tool": "fs", "args": {"op": "read"},
                 "depends_on": ["s1"]},
            ]},
            task_id="t", plan_id="p", source="fake", allowed_tools={"fs"},
        )
        self.assertEqual(plan["edges"], [["s1", "s2"]])
        with self.assertRaises(PlanParseError):
            normalize_plan(
                {"steps": [{"id": "s1", "action": "a", "tool": "nope"}]},
                task_id="t", plan_id="p", source="fake", allowed_tools={"fs"},
            )

    def test_alignment_node_and_edge_metrics(self):
        plan = {
            "steps": [
                {"id": "s1", "tool": "fs", "args": {"op": "list", "path": "."}},
                {"id": "s2", "tool": "fs", "args": {"op": "read", "path": "a.txt"},
                 "depends_on": ["s1"]},
            ],
            "edges": [["s1", "s2"]],
        }
        events = [
            {"type": "tool_call", "node_id": "n1", "tool": "fs",
             "args": {"op": "list", "path": "."}, "parent_id": None},
            {"type": "tool_call", "node_id": "n2", "tool": "fs",
             "args": {"op": "read", "path": "a.txt"}, "parent_id": "n1"},
        ]
        result = compute_alignment(plan, events)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["nodes"]["f1"], 1.0)
        self.assertEqual(result["edges"]["f1"], 1.0)
        self.assertEqual(result["order_violations"], 0)

    def test_sql_assert_and_python_check(self):
        db = self.root / "initial" / "state.db"
        con = sqlite3.connect(db)
        con.execute("create table t (id integer, name text)")
        con.execute("insert into t values (1, 'a')")
        con.commit()
        con.close()
        checks = [
            {"type": "sql_assert", "db": "state.db", "sql": "select id, name from t",
             "expected": [[1, "a"]]},
            {"type": "python", "module": "compileall", "args": ["."], "timeout_s": 30},
        ]
        result = Evaluator(checks, self.root / "initial").run()
        self.assertEqual(result["status"], "pass", result)

    def test_external_plan_flow_writes_plan_and_phase(self):
        task_path = self.root / "task.json"
        task = _task()
        task["initial_state"] = {"source": str(self.root / "initial")}
        task_path.write_text(json.dumps(task), encoding="utf-8")
        episode = {
            "episode_id": "b1-ext-01",
            "task": str(task_path),
            "agent": {"kind": "openai", "model": "fake"},
            "planner": {"enabled": True, "provider": "fake", "model": "fake-planner"},
            "tools": ["fs"],
            "tool_profile": "oracle",
            "limits": {"max_steps": 4, "max_tool_calls": 2},
        }
        episode_path = self.root / "episode.yaml"
        # JSON is valid YAML; the bundled runtime has no PyYAML.
        episode_path.write_text(json.dumps(episode), encoding="utf-8")
        with patch("runner.orchestrator.Planner", _FakePlanner), patch(
            "runner.orchestrator.make_agent", return_value=_DummyAgent(),
        ):
            from runner.orchestrator import run_episode
            result = run_episode(episode_path, runs_dir=self.root / "runs", force=True)
        run_dir = Path(result["run_dir"])
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["source"], "fake")
        events = [
            json.loads(line) for line in (run_dir / "trace.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()
        ]
        self.assertTrue(any(e.get("phase") == "plan" for e in events if e["type"] == "llm_call"))
        self.assertTrue(any(e["type"] == "plan" and e.get("source") == "fake" for e in events))
        self.assertEqual(result["status"], "submitted")


if __name__ == "__main__":
    unittest.main()
