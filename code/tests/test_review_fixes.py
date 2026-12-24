"""Regression tests for the 2026-12-14 review fixes."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from runner.agent import OpenAIAgent, read_sse_completion
from runner.contracts import ContractError, validate_episode, validate_task
from runner.episode import Action
from runner.eval import Evaluator
from runner.orchestrator import run_episode
from runner.planner import Planner, PlanResult, PlannerError, normalize_plan
from runner.tools import FS_MANIFEST, ToolRuntime, build_registry

ROOT = Path(__file__).resolve().parents[1]


class _Scratch(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "tests" / "_tmp_review_fixes" / self._testMethodName
        shutil.rmtree(self.root, ignore_errors=True)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)


def _fixture(
    root: Path,
    *,
    script_actions: list | None = None,
    max_steps: int = 6,
    max_tool_calls: int = 6,
    max_usd: float = 0.0,
    pricing: dict | None = None,
    planner: dict | None = None,
    agent: dict | None = None,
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
        "task_id": "review-task",
        "prompt": "do it",
        "initial_state": {"source": str(initial)},
        "tools": ["fs"],
        "plan_track": False,
        "success_check": [],
        "budget": {
            "max_steps": max_steps,
            "max_tool_calls": max_tool_calls,
            "max_tokens": 0,
            "max_usd": 0,
        },
    }), encoding="utf-8")
    episode_data = {
        "episode_id": "review-run",
        "task": str(task),
        "agent": agent or {"kind": "scripted", "script": str(script)},
        "tools": ["fs"],
        "tool_profile": "oracle",
        "limits": {
            "max_steps": max_steps,
            "max_tool_calls": max_tool_calls,
            "max_usd": max_usd,
        },
    }
    if pricing is not None:
        episode_data["pricing"] = pricing
    if planner is not None:
        episode_data["planner"] = planner
    episode = root / "episode.json"
    episode.write_text(json.dumps(episode_data), encoding="utf-8")
    return episode, root / "runs"


def _events(run_dir: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _planner_class(*, model: str = "planner-model", usage: dict | None = None):
    class FakePlanner:
        instances: list = []

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            FakePlanner.instances.append(self)

        def plan(self):
            return PlanResult(
                plan=normalize_plan(
                    {"steps": [{
                        "id": "s1", "action": "list files", "tool": "fs",
                        "args": {"op": "list", "path": "."},
                    }]},
                    task_id="review-task", plan_id="fake-plan",
                    source="fake", allowed_tools={"fs"},
                ),
                content="{}",
                usage=dict(usage or {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}),
                latency_ms=1.0,
                model=model,
                request_id="plan-req",
                response_model="planner-2026",
                system_fingerprint="fp-plan",
            )

    return FakePlanner


class _SubmitAgent:
    def act(self, obs):
        return Action(
            kind="submit", answer="done",
            usage={"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000},
            latency_ms=1.0, model="agent-model",
        )


class _ZeroUsageAgent:
    def act(self, obs):
        return Action(kind="submit", answer="done", usage={}, latency_ms=1.0, model="agent-model")


class _FakeResponse:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._raw


class PlannerTokenAccountingTest(_Scratch):
    def test_planner_tokens_are_separated_from_exec_tokens(self):
        episode, runs = _fixture(
            self.root / "case",
            planner={"enabled": True, "model": "planner-model"},
        )
        FakePlanner = _planner_class(model="planner-model")
        with patch("runner.orchestrator.Planner", FakePlanner), \
             patch("runner.orchestrator.make_agent", return_value=_SubmitAgent()):
            result = run_episode(episode, runs_dir=runs, force=True)

        run_dir = Path(result["run_dir"])
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        events = _events(run_dir)
        llm_calls = [e for e in events if e["type"] == "llm_call"]
        plans = [e for e in events if e["type"] == "plan"]

        self.assertEqual(result["status"], "submitted")
        self.assertEqual(meta["tokens"], 1030)
        self.assertEqual(meta["plan_tokens"], 30)
        self.assertEqual(meta["exec_tokens"], 1000)
        self.assertEqual(meta["prompt_tokens"], 1020)
        self.assertEqual(meta["completion_tokens"], 10)
        self.assertEqual(meta["llm_calls"], 2)
        self.assertEqual([e["phase"] for e in llm_calls], ["plan", "exec"])
        self.assertEqual([e["usage"]["total_tokens"] for e in llm_calls], [30, 1000])
        self.assertEqual(result["eval"]["token_usage"], {
            "plan_tokens": 30, "exec_tokens": 1000, "total_tokens": 1030,
            "prompt_tokens": 1020, "completion_tokens": 10,
        })
        self.assertTrue(all("cost_usd" not in e for e in llm_calls))
        self.assertNotIn("cost_usd", plans[0])
        self.assertNotIn("cost_usd", meta)
        self.assertNotIn("pricing", meta)
        self.assertNotIn("plan_cost_usd", meta)
        self.assertNotIn("exec_cost_usd", meta)
        self.assertNotIn("pricing", FakePlanner.instances[0].kwargs)
        self.assertEqual(FakePlanner.instances[0].kwargs["budget"], meta["limits"])

    def test_legacy_usd_budget_and_pricing_are_ignored(self):
        episode, runs = _fixture(
            self.root / "case",
            max_usd=0.5,
            pricing={"input_per_1m": 1.0, "output_per_1m": 0.0},
            planner={
                "enabled": True, "model": "planner-model",
                "pricing": {"input_per_1m": 3.0, "output_per_1m": 4.0},
            },
            agent={"kind": "openai", "model": "agent-model"},
        )
        FakePlanner = _planner_class(model="planner-model")
        with patch("runner.orchestrator.Planner", FakePlanner), \
             patch("runner.orchestrator.make_agent", return_value=_ZeroUsageAgent()):
            result = run_episode(episode, runs_dir=runs, force=True)

        meta = json.loads((Path(result["run_dir"]) / "run_meta.json").read_text(encoding="utf-8"))
        events = _events(Path(result["run_dir"]))
        self.assertEqual(result["status"], "submitted")
        self.assertNotIn("max_usd", meta["limits"])
        self.assertNotIn("max_usd", meta["limits_sources"])
        self.assertEqual(meta["plan_tokens"], 30)
        self.assertEqual(meta["exec_tokens"], 0)
        self.assertEqual(meta["tokens"], 30)
        self.assertEqual(meta["prompt_tokens"], 20)
        self.assertEqual(meta["completion_tokens"], 10)
        self.assertEqual(result["eval"]["token_usage"], {
            "plan_tokens": 30, "exec_tokens": 0, "total_tokens": 30,
            "prompt_tokens": 20, "completion_tokens": 10,
        })
        self.assertFalse(any(e["type"] == "budget_unenforced" for e in events))
        self.assertTrue(all("cost_usd" not in e for e in events))
        self.assertNotIn("cost_usd", meta)
        self.assertNotIn("pricing", meta)
        self.assertNotIn("pricing", FakePlanner.instances[0].kwargs)


class RetryOnStreamBreakTest(_Scratch):
    def test_agent_post_retries_incomplete_read(self):
        agent = OpenAIAgent(
            {"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE_REVIEW_KEY"},
            [FS_MANIFEST],
        )
        responses = [http.client.IncompleteRead(b"partial"), _FakeResponse({"id": "ok"})]
        with patch.dict(os.environ, {"FAKE_REVIEW_KEY": "test"}), \
             patch("runner.agent.urllib.request.urlopen", side_effect=responses) as urlopen, \
             patch("runner.agent.time.sleep") as sleep:
            data, latency_ms = agent._post({"model": "fake", "messages": []})
        self.assertEqual(data["id"], "ok")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.5)

    def test_planner_post_retries_incomplete_read(self):
        planner = Planner(
            {"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE_REVIEW_KEY"},
            [], task_id="t", episode_id="e", prompt="p", budget={},
        )
        responses = [
            http.client.IncompleteRead(b"partial"),
            _FakeResponse({"id": "planner-ok"}),
        ]
        with patch.dict(os.environ, {"FAKE_REVIEW_KEY": "test"}), \
             patch("runner.planner.urllib.request.urlopen", side_effect=responses) as urlopen, \
             patch("runner.planner.time.sleep") as sleep:
            data, latency_ms = planner._post([{"role": "user", "content": "hi"}])
        self.assertEqual(data["id"], "planner-ok")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once_with(0.5)

    def test_agent_stream_retries_incomplete_read_and_succeeds(self):
        class _StreamDoneResponse:
            def __init__(self, lines: list[bytes]):
                self._lines = lines

            def __iter__(self):
                return iter(self._lines)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        agent = OpenAIAgent(
            {"model": "fake", "base_url": "http://fake", "api_key_env": "FAKE_REVIEW_KEY"},
            [FS_MANIFEST],
        )
        ok_lines = [
            b'data: {"id":"stream-ok","model":"fake","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}',
            b'data: {"id":"stream-ok","model":"fake","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}',
            b"data: [DONE]",
        ]
        responses = [
            http.client.IncompleteRead(b"partial-1"),
            http.client.IncompleteRead(b"partial-2"),
            http.client.IncompleteRead(b"partial-3"),
            http.client.IncompleteRead(b"partial-4"),
            _StreamDoneResponse(ok_lines),
        ]
        with patch.dict(os.environ, {"FAKE_REVIEW_KEY": "test"}), \
             patch("runner.agent.urllib.request.urlopen", side_effect=responses) as urlopen, \
             patch("runner.agent.time.sleep") as sleep:
            data, _latency = agent._post({"model": "fake", "messages": [], "stream": True})
        self.assertEqual(data["id"], "stream-ok")
        self.assertEqual(urlopen.call_count, 5)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [0.5, 1.0, 2.0, 4.0])

    def test_agent_stream_falls_back_to_non_stream_after_exhaustion(self):
        agent = OpenAIAgent(
            {
                "model": "fake",
                "base_url": "http://fake",
                "api_key_env": "FAKE_REVIEW_KEY",
                "stream_max_attempts": 2,
            },
            [FS_MANIFEST],
        )
        seen_bodies: list[dict] = []

        def fake_urlopen(req, timeout=0):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            if len(seen_bodies) <= 2:
                raise http.client.IncompleteRead(b"partial")
            return _FakeResponse({"id": "fallback-ok", "choices": [{"message": {"content": "ok"}}]})

        with patch.dict(os.environ, {"FAKE_REVIEW_KEY": "test"}), \
             patch("runner.agent.urllib.request.urlopen", side_effect=fake_urlopen), \
             patch("runner.agent.time.sleep"):
            data, _latency = agent._post({
                "model": "fake",
                "messages": [],
                "stream": True,
                "stream_options": {"include_usage": True},
            })
        self.assertEqual(data["id"], "fallback-ok")
        self.assertIsNone(agent.last_ttft_ms)
        self.assertEqual(len(seen_bodies), 3)
        self.assertTrue(seen_bodies[0].get("stream"))
        self.assertNotIn("stream", seen_bodies[2])
        self.assertNotIn("stream_options", seen_bodies[2])

    def test_planner_stream_retries_and_falls_back_to_non_stream(self):
        planner = Planner(
            {
                "model": "fake",
                "base_url": "http://fake",
                "api_key_env": "FAKE_REVIEW_KEY",
                "stream": True,
                "stream_max_attempts": 2,
            },
            [], task_id="t", episode_id="e", prompt="p", budget={},
        )
        seen_bodies: list[dict] = []

        def fake_urlopen(req, timeout=0):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            if len(seen_bodies) <= 2:
                raise http.client.IncompleteRead(b"partial")
            return _FakeResponse({"id": "planner-fallback-ok"})

        with patch.dict(os.environ, {"FAKE_REVIEW_KEY": "test"}), \
             patch("runner.planner.urllib.request.urlopen", side_effect=fake_urlopen), \
             patch("runner.planner.time.sleep"):
            data, _latency = planner._post([{"role": "user", "content": "hi"}])
        self.assertEqual(data["id"], "planner-fallback-ok")
        self.assertIsNone(planner.last_ttft_ms)
        self.assertEqual(len(seen_bodies), 3)
        self.assertTrue(seen_bodies[0].get("stream"))
        self.assertNotIn("stream", seen_bodies[2])
        self.assertNotIn("stream_options", seen_bodies[2])

    def test_read_sse_completion_raises_incomplete_read_on_empty_eof(self):
        class _EmptyStream:
            def __iter__(self):
                return iter([b": keepalive\n"])

        with self.assertRaises(http.client.IncompleteRead):
            read_sse_completion(_EmptyStream(), 0.0)


class StreamErrorClassificationTest(_Scratch):
    def test_planner_incomplete_read_is_classified_as_stream(self):
        episode, runs = _fixture(
            self.root / "case",
            pricing={"input_per_1m": 1.0, "output_per_1m": 2.0},
            planner={"enabled": True, "model": "planner-model"},
            agent={"kind": "openai", "model": "agent-model"},
        )

        class BrokenPlanner:
            def __init__(self, *args, **kwargs):
                pass

            def plan(self):
                try:
                    raise http.client.IncompleteRead(b"")
                except http.client.IncompleteRead as exc:
                    raise PlannerError("planner request failed") from exc

        with patch("runner.orchestrator.Planner", BrokenPlanner):
            result = run_episode(episode, runs_dir=runs, force=True)

        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error"]["error_class"], "stream")
        self.assertEqual(result["eval"]["status"], "error")
        self.assertEqual(result["eval"]["score"], 0.0)
        self.assertIn("planner request failed", result["eval"]["error"])
        run_dir = Path(result["run_dir"])
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["error"]["error_class"], "stream")
        errors = [e for e in _events(run_dir) if e["type"] == "error"]
        self.assertTrue(errors)
        self.assertEqual(errors[-1]["error_class"], "stream")


class BudgetErrorTest(_Scratch):
    def test_budget_exhausted_is_recorded_as_budget_error_and_zero_eval(self):
        episode, runs = _fixture(
            self.root / "case",
            script_actions=[
                {"type": "tool_call", "tool": "fs", "args": {"op": "list", "path": "."}},
                {"type": "tool_call", "tool": "fs", "args": {"op": "list", "path": "."}},
                {"type": "submit", "answer": "done"},
            ],
            max_tool_calls=1,
        )
        result = run_episode(episode, runs_dir=runs, force=True)
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            result["error"],
            {"error_class": "budget", "error_message": "budget exhausted: tool_call_limit"},
        )
        self.assertEqual(result["eval"]["status"], "error")
        self.assertEqual(result["eval"]["score"], 0.0)
        self.assertIn("budget: budget exhausted: tool_call_limit", result["eval"]["error"])
        run_dir = Path(result["run_dir"])
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["error"]["error_class"], "budget")
        events = _events(run_dir)
        self.assertTrue(any(
            e["type"] == "budget_exhausted"
            and (e.get("payload") or {}).get("reason") == "tool_call_limit"
            for e in events
        ))
        self.assertTrue(any(
            e["type"] == "error" and e.get("error_class") == "budget"
            for e in events
        ))


class GateBomTest(_Scratch):
    def test_gate_decision_file_with_bom_is_accepted(self):
        workspace = self.root / "workspace"
        gates = workspace / "gates"
        gates.mkdir(parents=True)
        (gates / "g1.json").write_text(
            json.dumps({"decision": "approve", "by": "bom"}), encoding="utf-8-sig",
        )
        registry = build_registry(workspace, None, ["gate.request"], gate_options={"mode": "human"})
        try:
            tools = ToolRuntime(workspace, registry=registry)
            result = tools.call("gate.request", {
                "op": "request", "gate_id": "g1", "timeout_s": 0,
            })
        finally:
            registry.close()
        self.assertEqual(result.status, "ok", result.error)
        payload = json.loads(result.content)
        self.assertEqual(payload["decision"], "approve")
        self.assertEqual(result.meta.get("gate_decision"), "approve")


class FileSha256Test(_Scratch):
    def test_evaluator_file_sha256_passes_fails_and_reports_missing(self):
        workspace = self.root / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "out.txt").write_bytes(b"hello")
        good = hashlib.sha256(b"hello").hexdigest()

        ok = Evaluator([{"type": "file_sha256", "path": "out.txt", "sha256": good.upper()}], workspace).run()
        self.assertEqual(ok["status"], "pass")
        self.assertEqual(ok["score"], 1.0)
        self.assertEqual(ok["checks"][0]["detail"], "match")

        bad = Evaluator([{"type": "file_sha256", "path": "out.txt", "sha256": "0" * 64}], workspace).run()
        self.assertEqual(bad["status"], "fail")
        self.assertFalse(bad["checks"][0]["passed"])
        self.assertIn("got_sha256=", bad["checks"][0]["detail"])

        missing = Evaluator([{"type": "file_sha256", "path": "nope.txt", "sha256": good}], workspace).run()
        self.assertEqual(missing["status"], "fail")
        self.assertEqual(missing["checks"][0]["detail"], "missing")


def _base_task() -> dict:
    return {
        "version": "0.2",
        "task_id": "review-task",
        "prompt": "do it",
        "tools": ["fs"],
        "success_check": [{"type": "file_exists", "path": "out.txt"}],
        "budget": {"max_steps": 5, "max_tool_calls": 3},
    }


class ContractValidationTest(_Scratch):
    def test_file_sha256_contract_accepts_and_rejects(self):
        digest = "a" * 64
        task = _base_task()
        task["success_check"] = [{"type": "file_sha256", "path": "out.txt", "sha256": digest}]
        validate_task(task)

        bad_checks = [
            {"type": "file_sha256", "path": "out.txt"},
            {"type": "file_sha256", "sha256": digest},
            {"type": "file_sha256", "path": "out.txt", "sha256": "abc"},
            {"type": "file_sha256", "path": "out.txt", "sha256": "g" * 64},
        ]
        for bad in bad_checks:
            task = _base_task()
            task["success_check"] = [bad]
            with self.assertRaises(ContractError):
                validate_task(task)

    def test_legacy_pricing_fields_are_ignored(self):
        episode = {
            "episode_id": "review-01",
            "task": "task.json",
            "agent": {"kind": "scripted"},
            "tools": ["fs"],
            "limits": {},
        }
        validate_episode(episode)

        episode["pricing"] = {"input_per_1m": -1}
        validate_episode(episode)
        episode.pop("pricing")

        episode["planner"] = {"enabled": "yes"}
        with self.assertRaises(ContractError):
            validate_episode(episode)
        episode["planner"] = {"enabled": True, "pricing": {"output_per_1m": -0.1}}
        validate_episode(episode)

        task = _base_task()
        task["planner"] = {"enabled": True, "pricing": {"input_per_1m": -2}}
        task["budget"]["max_usd"] = 0.5
        validate_task(task)


class ContextOverflowMaxTokensShrinkTest(unittest.TestCase):
    @staticmethod
    def _make_400(msg: str):
        import io
        import urllib.error

        payload = json.dumps({"error": {"message": msg}}).encode("utf-8")
        return urllib.error.HTTPError(
            "http://127.0.0.1:8000/v1/chat/completions",
            400,
            "Bad Request",
            {},
            io.BytesIO(payload),
        )

    def test_agent_shrinks_max_tokens_once_on_context_400_stream_and_non_stream(self):
        from unittest.mock import patch
        from runner.agent import OpenAIAgent

        err_msg = (
            "'max_tokens' or 'max_completion_tokens' is too large: 4096. "
            "This model's maximum context length is 32768 tokens and your request has 30412 input tokens "
            "(4096 > 32768 - 30412)."
        )
        for stream in (True, False):
            seen_max_tokens: list[int | None] = []

            class _FakeResp:
                def __init__(self, body_bytes: bytes):
                    self._lines = body_bytes.splitlines(keepends=True)
                    self._raw = body_bytes

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def __iter__(self):
                    return iter(self._lines)

                def read(self):
                    return self._raw

            def fake_urlopen(req, timeout=120):
                body = json.loads(req.data.decode("utf-8"))
                seen_max_tokens.append(body.get("max_tokens"))
                if len(seen_max_tokens) == 1:
                    raise self._make_400(err_msg)
                if stream:
                    sse = (
                        b'data: {"id":"cmpl-1","model":"qwen","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
                        b'"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n'
                        b"data: [DONE]\n"
                    )
                    return _FakeResp(sse)
                return _FakeResp(json.dumps({
                    "id": "cmpl-1",
                    "model": "qwen",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                }).encode("utf-8"))

            agent = OpenAIAgent({"model": "qwen", "api_key_env": "TEST_KEY", "stream": stream}, tools=[])
            body = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4096, "stream": stream}
            agent._capture_request(body)
            with patch.dict("os.environ", {"TEST_KEY": "secret"}), patch("urllib.request.urlopen", side_effect=fake_urlopen):
                data, _ = agent._post(body)
            self.assertEqual(seen_max_tokens, [4096, 2292])
            self.assertEqual(agent._request_meta["max_tokens"], 2292)
            self.assertEqual(data["choices"][0]["message"]["content"], "ok")

    def test_planner_shrinks_max_tokens_once_and_non_context_400_raises(self):
        from unittest.mock import patch
        from runner.planner import Planner, PlannerError

        err_msg = "This model's maximum context length is 32768 tokens and your request has 30412 input tokens."
        seen_max: list[int | None] = []

        class _FakeResp:
            def __init__(self, raw: bytes):
                self._raw = raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._raw

        def fake_urlopen(req, timeout=120):
            body = json.loads(req.data.decode("utf-8"))
            seen_max.append(body.get("max_tokens"))
            if len(seen_max) == 1:
                raise self._make_400(err_msg)
            return _FakeResp(json.dumps({
                "id": "p-1",
                "model": "qwen",
                "choices": [{"message": {"role": "assistant", "content": '{"steps":["s1"]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }).encode("utf-8"))

        planner = Planner(
            {"model": "qwen", "api_key_env": "TEST_KEY", "max_tokens": 4096, "stream": False},
            tools=[],
            task_id="t1",
            episode_id="ep-1",
            prompt="p",
            budget={},
        )
        with patch.dict("os.environ", {"TEST_KEY": "secret"}), patch("urllib.request.urlopen", side_effect=fake_urlopen):
            data, _ = planner._post([{"role": "user", "content": "plan"}])
        self.assertEqual(seen_max, [4096, 2292])
        self.assertEqual(planner._request_meta["max_tokens"], 2292)
        self.assertIn("steps", data["choices"][0]["message"]["content"])

        # Non-context 400 and truly overflowing prompt must raise immediately without retry
        for bad_msg in ("invalid tool schema", "maximum context length is 32768 tokens and your request has 32750 input tokens"):
            calls = 0

            def fail_once(req, timeout=120):
                nonlocal calls
                calls += 1
                raise self._make_400(bad_msg)

            with patch.dict("os.environ", {"TEST_KEY": "secret"}), patch("urllib.request.urlopen", side_effect=fail_once):
                with self.assertRaises(PlannerError):
                    planner._post([{"role": "user", "content": "plan"}])
            self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
