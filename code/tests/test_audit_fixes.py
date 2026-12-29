"""Regression tests for the stage-A audit fixes (t4)."""

from __future__ import annotations

import json
import os
import shutil
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import patch

from runner.agent import OpenAIAgent
from runner.episode import Action, Observation
from runner.eval import Evaluator
from runner.orchestrator import run_episode
from runner.tools import FS_MANIFEST, ToolRuntime


def _events(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _fixture(
    root: Path,
    *,
    plan_track: bool = False,
    budget: dict | None = None,
    limits: dict | None = None,
    pricing: dict | None = None,
    success_check: list | None = None,
    agent: dict | None = None,
    script_actions: list | None = None,
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    initial = root / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "input.txt").write_text("hello", encoding="utf-8")

    script = root / "script.json"
    script.write_text(
        json.dumps(script_actions or [{"type": "submit", "answer": "done"}]),
        encoding="utf-8",
    )

    task = root / "task.json"
    task.write_text(json.dumps({
        "task_id": "audit-tmp",
        "prompt": "do it",
        "initial_state": {"source": str(initial)},
        "tools": ["fs"],
        "plan_track": plan_track,
        "success_check": success_check or [],
        "budget": budget or {"max_steps": 6, "max_tool_calls": 6, "max_tokens": 0, "max_usd": 0},
    }), encoding="utf-8")

    episode_data = {
        "episode_id": "audit-run",
        "task": str(task),
        "agent": agent or {"kind": "scripted", "script": str(script)},
        "tools": ["fs"],
        "tool_profile": "oracle",
        "limits": limits or {},
    }
    if pricing is not None:
        episode_data["pricing"] = pricing
    episode = root / "episode.json"
    episode.write_text(json.dumps(episode_data), encoding="utf-8")
    return episode, root / "runs"


class _MetaAgent:
    """Three real model requests: plan, one tool batch, submit."""

    def __init__(self):
        self.calls = 0
        self.seed_sent = True

    def act(self, obs: Observation) -> Action:
        self.calls += 1
        if self.calls == 1:
            return Action(
                kind="plan", steps=["list", "write"],
                usage={"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                latency_ms=5.0, model="fake-model",
                request_id="req-1", response_model="fake-2024-01", system_fingerprint="fp-1",
            )
        if self.calls == 2:
            return Action(
                kind="tool_call", tool="fs", args={"op": "list", "path": "."},
                usage={"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
                latency_ms=6.0, model="fake-model",
                request_id="req-2", response_model="fake-2024-01", system_fingerprint="fp-1",
            )
        return Action(
            kind="submit", answer="done",
            usage={"prompt_tokens": 300, "completion_tokens": 30, "total_tokens": 330},
            latency_ms=7.0, model="fake-model",
            request_id="req-3", response_model="fake-2024-01", system_fingerprint="fp-1",
        )


class _RepairAgent:
    """First tool call fails, second repairs, third submits."""

    def __init__(self):
        self.calls = 0
        self.observations: list[str] = []

    def act(self, obs: Observation) -> Action:
        self.observations.append(obs.kind)
        self.calls += 1
        if self.calls == 1:
            return Action(kind="tool_call", tool="fs", args={"op": "read", "path": "missing.txt"})
        if self.calls == 2:
            return Action(kind="tool_call", tool="fs", args={"op": "write", "path": "out/ok.txt", "content": "fixed"})
        return Action(kind="submit", answer="done")


class _CostAgent:
    def act(self, obs: Observation) -> Action:
        return Action(
            kind="tool_call", tool="fs", args={"op": "list", "path": "."},
            usage={"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000},
            latency_ms=1.0, model="fake",
        )


class LlmCallTraceTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_audit_llm")
        if self.root.exists():
            shutil.rmtree(self.root)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_one_llm_call_per_request_with_token_usage(self):
        episode, runs = _fixture(self.root, plan_track=True)
        with patch("runner.orchestrator.make_agent", return_value=_MetaAgent()):
            result = run_episode(episode, runs_dir=runs, force=True)

        run_dir = Path(result["run_dir"])
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        events = _events(run_dir)
        llm_calls = [e for e in events if e["type"] == "llm_call"]

        self.assertEqual(result["status"], "submitted")
        self.assertEqual(len(llm_calls), 3)
        self.assertEqual([e["step_id"] for e in llm_calls], [1, 2, 3])
        self.assertEqual([e["request_id"] for e in llm_calls], ["req-1", "req-2", "req-3"])
        self.assertTrue(all(e["model_version"] == "fp-1" for e in llm_calls))
        self.assertEqual(meta["llm_calls"], 3)
        self.assertEqual(meta["request_ids"], ["req-1", "req-2", "req-3"])
        self.assertEqual(meta["model_version"], "fp-1")
        self.assertEqual(meta["tokens"], 660)
        self.assertEqual(meta["plan_tokens"], 0)
        self.assertEqual(meta["exec_tokens"], 660)
        self.assertEqual(sum(e["usage"]["total_tokens"] for e in llm_calls), meta["tokens"])

        self.assertEqual([e["total_tokens"] for e in llm_calls], [110, 220, 330])
        self.assertTrue(all("cost_usd" not in e for e in llm_calls))
        self.assertNotIn("cost_usd", meta)
        self.assertNotIn("max_usd", meta["limits"])
        self.assertEqual(result["eval"]["token_usage"], {
            "plan_tokens": 0, "exec_tokens": 660, "total_tokens": 660,
            "prompt_tokens": 600, "completion_tokens": 60,
        })

        start = next(e for e in events if e["type"] == "episode_start")
        end = next(e for e in events if e["type"] == "episode_end")
        self.assertTrue(start["plan_track"])
        self.assertEqual(start["limits"]["max_steps"], 6)
        self.assertNotIn("pricing", start)
        self.assertNotIn("max_usd", start["limits"])
        self.assertEqual(start["llm_calls"], 0)
        self.assertEqual(end["llm_calls"], 3)
        self.assertEqual(end["tokens"], 660)
        self.assertNotIn("cost_usd", end)
        self.assertIsNone(meta["network_rtt_ms"])
        self.assertIsNotNone(meta["sampling_overhead_ms"])
        self.assertGreaterEqual(meta["sampling_overhead_ms"], 0.0)
        self.assertTrue(meta["seed_sent"])
        self.assertFalse(meta["seed_effective"])

    def test_plan_track_submit_without_plan_is_error(self):
        episode, runs = _fixture(self.root, plan_track=True)
        result = run_episode(episode, runs_dir=runs, force=True)
        run_dir = Path(result["run_dir"])

        self.assertEqual(result["status"], "error")
        self.assertIn("plan_track requires plan.json before submit", result["error"]["error_message"])
        self.assertEqual(result["eval"]["status"], "error")
        self.assertFalse((run_dir / "plan.json").exists())
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertFalse(meta["plan_present"])
        self.assertTrue(any(e["type"] == "error" for e in _events(run_dir)))


class LimitsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_audit_limits")
        if self.root.exists():
            shutil.rmtree(self.root)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_task_budget_is_a_ceiling_over_episode_limits(self):
        episode, runs = _fixture(
            self.root,
            budget={"max_steps": 2, "max_tool_calls": 5, "max_tokens": 0, "max_usd": 0},
            limits={"max_steps": 9},
            script_actions=[
                {"type": "tool_call", "tool": "fs", "args": {"op": "list", "path": "."}},
                {"type": "tool_call", "tool": "fs", "args": {"op": "list", "path": "."}},
                {"type": "submit", "answer": "done"},
            ],
        )
        result = run_episode(episode, runs_dir=runs, force=True)
        meta = json.loads((Path(result["run_dir"]) / "run_meta.json").read_text(encoding="utf-8"))
        exhausted = [e for e in _events(Path(result["run_dir"])) if e["type"] == "budget_exhausted"]

        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(meta["limits"]["max_steps"], 2)
        self.assertEqual(meta["limits_sources"]["max_steps"], "min(task,episode)")
        self.assertEqual(exhausted[-1]["payload"]["max_steps"], 2)

    def test_zero_budget_is_unset_and_episode_can_fill_it(self):
        episode, runs = _fixture(
            self.root,
            budget={"max_steps": 5, "max_tool_calls": 5, "max_tokens": 0, "max_usd": 0},
            limits={"max_tokens": 500_000},
        )
        with patch("runner.orchestrator.make_agent", return_value=_CostAgent()):
            result = run_episode(episode, runs_dir=runs, force=True)
        meta = json.loads((Path(result["run_dir"]) / "run_meta.json").read_text(encoding="utf-8"))

        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(meta["limits"]["max_tokens"], 500_000)
        self.assertEqual(meta["limits_sources"]["max_tokens"], "episode")
        self.assertEqual(meta["plan_tokens"], 0)
        self.assertEqual(meta["exec_tokens"], 1_000_000)
        self.assertNotIn("cost_usd", meta)


class ToolAndEvalTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_audit_tool")
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_tool_error_is_fed_back_and_run_continues(self):
        episode, runs = _fixture(
            self.root,
            success_check=[{"type": "file_exists", "path": "out/ok.txt"}],
            budget={"max_steps": 5, "max_tool_calls": 5, "max_tokens": 0, "max_usd": 0},
        )
        agent = _RepairAgent()
        with patch("runner.orchestrator.make_agent", return_value=agent):
            result = run_episode(episode, runs_dir=runs, force=True)

        self.assertEqual(result["status"], "submitted")
        self.assertEqual(result["eval"]["status"], "pass")
        self.assertEqual(agent.observations, ["task", "tool_error", "tool_result"])
        events = _events(Path(result["run_dir"]))
        tool_events = [e for e in events if e["type"] == "tool_call"]
        self.assertEqual([e["status"] for e in tool_events], ["error", "ok"])
        self.assertFalse(any(e["type"] == "error" for e in events))

    def test_schema_validation_rejects_bad_args(self):
        runtime = ToolRuntime(self.root / "ws", allowed=["fs"])
        cases = [
            ({"op": "list"}, "missing required field: path"),
            ({"op": "list", "path": 123}, "field 'path' must be string"),
            ({"op": "delete", "path": "."}, "must be one of"),
            ({"op": "write", "path": "x.txt"}, "content"),
        ]
        for args, needle in cases:
            with self.subTest(args=args):
                obs = runtime.call("fs", args)
                self.assertEqual(obs.status, "error")
                self.assertIn(needle, obs.error)
        self.assertFalse((self.root / "ws" / "x.txt").exists())
        self.assertEqual(runtime.call("fs", {"op": "list", "path": "."}).status, "ok")

    def test_empty_success_check_is_no_checks_not_pass(self):
        workspace = self.root / "empty"
        workspace.mkdir()
        result = Evaluator([], workspace).run()
        self.assertEqual(result["status"], "no_checks")
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["checks"], [])


class AgentProtocolTest(unittest.TestCase):
    def test_plan_request_carries_seed_and_response_metadata(self):
        class CaptureAgent(OpenAIAgent):
            def __init__(self):
                super().__init__({"model": "fake"}, [FS_MANIFEST], plan_track=True, seed=7)
                self.bodies: list[dict] = []

            def _post(self, body):
                self.bodies.append(body)
                return {
                    "id": "req-plan",
                    "model": "fake-2024-01",
                    "system_fingerprint": "fp-9",
                    "choices": [{"message": {"content": '{"steps": ["a", "b"]}'}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }, 3.0

        agent = CaptureAgent()
        action = agent._plan()
        self.assertEqual(agent.bodies[0]["seed"], 7)
        self.assertEqual(agent.bodies[0]["max_tokens"], 500)
        self.assertTrue(agent.seed_sent)
        self.assertEqual(action.request_id, "req-plan")
        self.assertEqual(action.response_model, "fake-2024-01")
        self.assertEqual(action.system_fingerprint, "fp-9")

    def test_tool_loop_sends_max_tokens(self):
        class SubmitAgent(OpenAIAgent):
            def __init__(self):
                super().__init__({"model": "fake"}, [], seed=3)
                self.bodies: list[dict] = []

            def _post(self, body):
                self.bodies.append(body)
                return {"choices": [{"message": {"content": "done"}}], "usage": {}}, 1.0

        agent = SubmitAgent()
        action = agent.act(Observation(kind="task", content="go"))
        self.assertEqual(agent.bodies[0]["max_tokens"], 2048)
        self.assertEqual(agent.bodies[0]["seed"], 3)
        self.assertEqual(action.kind, "submit")

    def test_plan_request_with_tool_calls_is_an_error(self):
        class PlanToolCalls(OpenAIAgent):
            def _post(self, body):
                return {
                    "choices": [{"message": {"content": "", "tool_calls": [{"id": "c1"}]}}],
                    "usage": {},
                }, 1.0

        agent = PlanToolCalls({"model": "fake"}, [FS_MANIFEST], plan_track=True)
        with self.assertRaises(RuntimeError):
            agent._plan()

    def test_post_retries_429_then_succeeds(self):
        error = urllib.error.HTTPError("http://fake", 429, "rate limited", Message(), None)
        ok = _FakeResponse({"choices": [{"message": {"content": "ok"}}], "usage": {}})
        calls: list[object] = []

        def fake_urlopen(request, timeout=None):
            calls.append(request)
            item = error if len(calls) == 1 else ok
            if isinstance(item, Exception):
                raise item
            return item

        agent = OpenAIAgent({"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE_KEY"}, [])
        with patch.dict(os.environ, {"FAKE_KEY": "k"}), \
                patch("runner.agent.urllib.request.urlopen", side_effect=fake_urlopen), \
                patch("runner.agent.time.sleep") as sleeper:
            data, _ = agent._post({"model": "fake"})
        self.assertEqual(len(calls), 2)
        self.assertEqual(data["choices"][0]["message"]["content"], "ok")
        # 429 uses the provider-throttle backoff (Retry-After or 5s base), not the 0.5s transport backoff.
        sleeper.assert_called_once_with(5.0)

    def test_post_gives_up_after_three_attempts(self):
        def always_429(request, timeout=None):
            raise urllib.error.HTTPError("http://fake", 503, "down", Message(), None)

        agent = OpenAIAgent({"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE_KEY"}, [])
        with patch.dict(os.environ, {"FAKE_KEY": "k"}), \
                patch("runner.agent.urllib.request.urlopen", side_effect=always_429), \
                patch("runner.agent.time.sleep") as sleeper:
            with self.assertRaises(urllib.error.HTTPError):
                agent._post({"model": "fake"})
        self.assertEqual([call.args[0] for call in sleeper.call_args_list], [0.5, 1.0])


class _FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class SetupAndHostTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("tests/_tmp_audit_setup")
        if self.root.exists():
            shutil.rmtree(self.root)

    def tearDown(self):
        if self.root.exists():
            shutil.rmtree(self.root)

    def test_setup_failure_still_writes_trace_eval_and_meta(self):
        episode, runs = _fixture(self.root)
        with patch("runner.orchestrator.ToolRuntime", side_effect=ValueError("bogus tools")):
            result = run_episode(episode, runs_dir=runs, force=True)
        run_dir = Path(result["run_dir"])

        self.assertEqual(result["status"], "error")
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "error")
        self.assertIn("bogus tools", meta["error"]["error_message"])
        self.assertEqual(meta["workspace_end"]["files"], 1)
        self.assertEqual(json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))["status"], "error")
        types = [e["type"] for e in _events(run_dir)]
        self.assertEqual(types[0], "episode_start")
        self.assertIn("error", types)

    def test_host_and_location_come_from_environment(self):
        episode, runs = _fixture(self.root)
        with patch.dict(os.environ, {"RUNNER_HOST_ID": "box-7", "RUNNER_MEASUREMENT_LOCATION": "lan"}):
            result = run_episode(episode, runs_dir=runs, force=True)
        run_dir = Path(result["run_dir"])
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        start = next(e for e in _events(run_dir) if e["type"] == "episode_start")

        self.assertEqual(meta["host_id"], "box-7")
        self.assertEqual(meta["measurement_location"], "lan")
        self.assertEqual(start["host_id"], "box-7")

    def test_episode_id_length_is_bounded(self):
        episode, runs = _fixture(self.root)
        data = json.loads(episode.read_text(encoding="utf-8"))
        data["episode_id"] = "a" * 101
        episode.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            run_episode(episode, runs_dir=runs, force=True)


if __name__ == "__main__":
    unittest.main()
