"""Contract tests for the four fixes: multi-tool queue, allowlist, budget, errors."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from runner.agent import OpenAIAgent
from runner.episode import Action, Observation
from runner.orchestrator import run_episode
from runner.tools import FS_MANIFEST, ToolRuntime


class _FakeOpenAI(OpenAIAgent):
    def __init__(self):
        super().__init__(
            {"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE"},
            [FS_MANIFEST],
            plan_track=True,
        )
        self.posts = 0

    def _post(self, body):
        self.posts += 1
        if self.posts == 1:
            message = {"content": '{"steps": ["list", "read"]}'}
        elif self.posts == 2:
            message = {
                "content": "",
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "fs", "arguments": '{"op": "list", "path": "."}'}},
                    {"id": "call_b", "type": "function", "function": {"name": "fs", "arguments": '{"op": "read", "path": "x"}'}},
                ],
            }
        else:
            message = {"content": "done"}
        return {
            "choices": [{"message": message}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }, 1.0


class _CostAgent:
    def act(self, obs):
        return Action(
            kind="tool_call",
            tool="fs",
            args={"op": "list", "path": "."},
            usage={"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000},
            latency_ms=1.0,
            model="fake",
        )


class MultiToolQueueTest(unittest.TestCase):
    def test_two_tool_calls_are_executed_in_order(self):
        agent = _FakeOpenAI()
        plan = agent.act(Observation(kind="task", content="do it"))
        first = agent.act(Observation(kind="plan_ack"))
        second = agent.act(Observation(kind="tool_result", content="ok"))
        last = agent.act(Observation(kind="tool_result", content="ok"))

        self.assertEqual(plan.kind, "plan")
        self.assertEqual(first.kind, "tool_call")
        self.assertIsNotNone(first.model)
        self.assertEqual(second.kind, "tool_call")
        self.assertIsNone(second.model)  # queued call: no second llm_call
        self.assertEqual(last.kind, "submit")
        self.assertEqual(agent.posts, 3)

        tool_messages = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], ["call_a", "call_b"])


class ToolAllowlistTest(unittest.TestCase):
    def test_empty_allowlist_exposes_nothing_and_rejects_calls(self):
        root = Path("tests/_tmp_allowlist")
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        try:
            runtime = ToolRuntime(root, allowed=[])
            self.assertEqual(runtime.list_tools(), [])
            obs = runtime.call("fs", {"op": "list", "path": "."})
            self.assertEqual(obs.status, "error")
            self.assertIn("not allowed", obs.error)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_unknown_tool_in_allowlist_is_a_config_error(self):
        root = Path("tests/_tmp_allowlist")
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        try:
            with self.assertRaises(ValueError):
                ToolRuntime(root, allowed=["nope"])
        finally:
            shutil.rmtree(root, ignore_errors=True)


def _fixture(
    root: Path,
    tool_calls: int = 2,
    max_tool_calls: int = 1,
    max_steps: int = 5,
    pricing: dict | None = None,
    max_usd: float = 0,
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    initial = root / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "input.txt").write_text("hello", encoding="utf-8")

    script = root / "script.json"
    actions = [
        {"type": "tool_call", "tool": "fs", "args": {"op": "list", "path": "."}},
        {"type": "tool_call", "tool": "fs", "args": {"op": "read", "path": "input.txt"}},
        {"type": "submit", "answer": "done"},
    ][:tool_calls] + [{"type": "submit", "answer": "done"}]
    script.write_text(json.dumps(actions), encoding="utf-8")

    task = root / "task.json"
    task.write_text(json.dumps({
        "task_id": "tmp",
        "prompt": "do it",
        "initial_state": {"source": str(initial)},
        "tools": ["fs"],
        "plan_track": False,
        "success_check": [],
        "budget": {"max_steps": max_steps, "max_tool_calls": max_tool_calls, "max_tokens": 0, "max_usd": 0},
    }), encoding="utf-8")

    episode_data = {
        "episode_id": "tmp-run",
        "task": str(task),
        "agent": {"kind": "scripted", "script": str(script)},
        "limits": {"max_steps": max_steps, "max_tool_calls": max_tool_calls, "max_usd": max_usd},
        "tools": ["fs"],
    }
    if pricing is not None:
        episode_data["pricing"] = pricing
    episode = root / "episode.json"
    episode.write_text(json.dumps(episode_data), encoding="utf-8")
    return episode, root / "runs"


class BudgetAndErrorTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_contracts")
        if self.root.exists():
            shutil.rmtree(self.root)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_tool_call_limit_writes_budget_event(self):
        episode, runs = _fixture(self.root, tool_calls=2, max_tool_calls=1)
        result = run_episode(episode, runs_dir=runs, force=True)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["tool_calls"], 1)
        events = [
            json.loads(line)
            for line in (Path(result["run_dir"]) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        exhausted = [e for e in events if e["type"] == "budget_exhausted"]
        self.assertEqual(exhausted[-1]["payload"]["reason"], "tool_call_limit")

    def test_step_limit_writes_budget_event(self):
        episode, runs = _fixture(self.root, tool_calls=2, max_tool_calls=8, max_steps=1)
        result = run_episode(episode, runs_dir=runs, force=True)
        self.assertEqual(result["status"], "budget_exhausted")
        events = [
            json.loads(line)
            for line in (Path(result["run_dir"]) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        exhausted = [e for e in events if e["type"] == "budget_exhausted"]
        self.assertEqual(exhausted[-1]["payload"]["reason"], "step_limit")

    def test_usd_limit_writes_budget_event(self):
        episode, runs = _fixture(
            self.root, tool_calls=0, max_tool_calls=8, max_steps=5,
            pricing={"input_per_1m": 1.0, "output_per_1m": 0.0}, max_usd=0.5,
        )
        with patch("runner.orchestrator.make_agent", return_value=_CostAgent()):
            result = run_episode(episode, runs_dir=runs, force=True)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["cost_usd"], 1.0)
        events = [
            json.loads(line)
            for line in (Path(result["run_dir"]) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        exhausted = [e for e in events if e["type"] == "budget_exhausted"]
        self.assertEqual(exhausted[-1]["payload"]["reason"], "usd_limit")

    def test_agent_exception_writes_eval_and_meta(self):
        episode, runs = _fixture(self.root, tool_calls=0, max_tool_calls=1)
        with patch("runner.orchestrator.make_agent", side_effect=RuntimeError("boom")):
            result = run_episode(episode, runs_dir=runs, force=True)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["eval"]["status"], "error")
        run_dir = Path(result["run_dir"])
        self.assertTrue((run_dir / "eval.json").exists())
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "error")
        self.assertIn("boom", meta["error"]["error_message"])


if __name__ == "__main__":
    unittest.main()
