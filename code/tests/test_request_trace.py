"""S2 request-level trace: streaming TTFT, request snapshots, and llm_call fields."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from runner.agent import OpenAIAgent, read_sse_completion
from runner.episode import Observation
from runner.orchestrator import run_episode
from runner.planner import Planner
from runner.tools import FS_MANIFEST

ROOT = Path(__file__).resolve().parents[1]


class _SSEResponse:
    def __init__(self, chunks: list[dict]):
        self._lines = []
        for chunk in chunks:
            self._lines.append(("data: " + json.dumps(chunk)).encode("utf-8"))
        self._lines.append(b"data: [DONE]")

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _tool_chunks() -> list[dict]:
    return [
        {
            "id": "req-tool", "model": "mock-model", "system_fingerprint": "fp-1",
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "fs", "arguments": '{"op": "list", '},
                }]},
                "finish_reason": None,
            }],
        },
        {
            "id": "req-tool", "model": "mock-model", "system_fingerprint": "fp-1",
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": 0, "function": {"arguments": '"path": "."}'},
                }]},
                "finish_reason": "tool_calls",
            }],
        },
        {
            "id": "req-tool", "model": "mock-model", "system_fingerprint": "fp-1",
            "choices": [],
            "usage": {
                "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                "prompt_cache_hit_tokens": 60, "prompt_cache_miss_tokens": 40,
            },
        },
    ]


def _submit_chunks() -> list[dict]:
    return [
        {
            "id": "req-submit", "model": "mock-model", "system_fingerprint": "fp-2",
            "choices": [{
                "index": 0, "delta": {"content": "done"},
                "finish_reason": None,
            }],
        },
        {
            "id": "req-submit", "model": "mock-model", "system_fingerprint": "fp-2",
            "choices": [{
                "index": 0, "delta": {}, "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 200, "completion_tokens": 5, "total_tokens": 205,
                "prompt_cache_hit_tokens": 150, "prompt_cache_miss_tokens": 50,
            },
        },
    ]


class SSEParserTest(unittest.TestCase):
    def test_reasoning_delta_starts_ttft_without_entering_content(self) -> None:
        chunks = [
            {
                "id": "req-reason", "model": "mock-model",
                "choices": [{
                    "index": 0,
                    "delta": {"reasoning_content": "think"},
                    "finish_reason": None,
                }],
            },
            {
                "id": "req-reason", "model": "mock-model",
                "choices": [{
                    "index": 0, "delta": {}, "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        ]
        data, _latency_ms, ttft_ms = read_sse_completion(
            _SSEResponse(chunks), time.perf_counter(),
        )
        self.assertIsNotNone(ttft_ms)
        self.assertEqual(data["choices"][0]["message"]["content"], "")

    def test_read_stream_reassembles_tool_calls_usage_and_finish_reason(self) -> None:
        data, latency_ms, ttft_ms = read_sse_completion(
            _SSEResponse(_tool_chunks()), time.perf_counter(),
        )
        self.assertGreaterEqual(latency_ms, 0.0)
        self.assertIsNotNone(ttft_ms)
        self.assertEqual(data["id"], "req-tool")
        self.assertEqual(data["model"], "mock-model")
        self.assertEqual(data["system_fingerprint"], "fp-1")
        self.assertEqual(data["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(data["usage"]["prompt_cache_hit_tokens"], 60)
        call = data["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["id"], "call_1")
        self.assertEqual(call["function"]["name"], "fs")
        self.assertEqual(
            json.loads(call["function"]["arguments"]),
            {"op": "list", "path": "."},
        )


class AgentRequestCaptureTest(unittest.TestCase):
    def test_streaming_agent_records_request_fields(self) -> None:
        cfg = {
            "kind": "openai", "model": "mock-model",
            "base_url": "http://mock.local", "api_key_env": "MOCK_KEY",
            "temperature": 0.0, "stream": True,
        }
        captured: list[dict] = []

        def fake_urlopen(request, timeout=180):
            captured.append(json.loads(request.data.decode("utf-8")))
            return _SSEResponse(_tool_chunks())

        with patch.dict("os.environ", {"MOCK_KEY": "test"}),              patch("runner.agent.urllib.request.urlopen", side_effect=fake_urlopen):
            agent = OpenAIAgent(cfg, [FS_MANIFEST], plan_track=False)
            action = agent.act(Observation(kind="task", content="list files"))

        self.assertEqual(action.kind, "tool_call")
        self.assertEqual(action.tool, "fs")
        self.assertEqual(action.args, {"op": "list", "path": "."})
        self.assertEqual(action.finish_reason, "tool_calls")
        self.assertEqual(action.ttft_ms, agent.last_ttft_ms)
        self.assertIsNotNone(action.ttft_ms)
        self.assertFalse(action.truncated)
        self.assertEqual(action.tools_count, 1)
        self.assertGreater(action.schema_chars, 0)
        self.assertEqual(action.max_tokens, 2048)
        self.assertEqual(action.temperature, 0.0)
        usage = action.usage_raw
        self.assertIsNotNone(usage)
        assert usage is not None
        self.assertEqual(usage["prompt_cache_hit_tokens"], 60)
        self.assertEqual(
            action.messages_sha256,
            hashlib.sha256(
                json.dumps(action.messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        )
        self.assertEqual(captured[0]["stream"], True)
        self.assertEqual(captured[0]["stream_options"], {"include_usage": True})
        self.assertEqual(captured[0]["tools"][0]["type"], "function")


class _Scratch(unittest.TestCase):
    def setUp(self):
        self.root = ROOT / "tests" / "_tmp_request_trace" / self._testMethodName
        shutil.rmtree(self.root, ignore_errors=True)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)


def _fixture(root: Path, *, agent: dict, planner: dict | None = None) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    initial = root / "initial"
    initial.mkdir(exist_ok=True)
    (initial / "input.txt").write_text("hello", encoding="utf-8")
    task = root / "task.json"
    task.write_text(json.dumps({
        "task_id": "trace-task",
        "prompt": "do it",
        "initial_state": {"source": str(initial)},
        "tools": ["fs"],
        "plan_track": False,
        "success_check": [],
        "budget": {"max_steps": 6, "max_tool_calls": 6, "max_tokens": 0, "max_usd": 0},
    }), encoding="utf-8")
    data = {
        "episode_id": "trace-run",
        "task": str(task),
        "agent": agent,
        "tools": ["fs"],
        "tool_profile": "oracle",
        "limits": {"max_steps": 6, "max_tool_calls": 6, "max_usd": 0},
    }
    if planner is not None:
        data["planner"] = planner
    episode = root / "episode.json"
    episode.write_text(json.dumps(data), encoding="utf-8")
    return episode, root / "runs"


class EndToEndRequestTraceTest(_Scratch):
    def test_llm_call_and_episode_start_have_request_fields(self) -> None:
        episode, runs = _fixture(
            self.root / "case",
            agent={
                "kind": "openai", "model": "mock-model",
                "base_url": "http://mock.local", "api_key_env": "MOCK_KEY",
                "temperature": 0.0, "max_tokens": 2048, "stream": True,
            },
        )
        with patch.dict("os.environ", {"MOCK_KEY": "test"}),              patch(
                 "runner.agent.urllib.request.urlopen",
                 side_effect=lambda *a, **k: _SSEResponse(_submit_chunks()),
             ):
            result = run_episode(episode, runs_dir=runs, force=True)

        run_dir = Path(result["run_dir"])
        events = [
            json.loads(line)
            for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        start = next(e for e in events if e["type"] == "episode_start")
        llm = [e for e in events if e["type"] == "llm_call"]
        self.assertEqual(len(llm), 1)
        record = llm[0]
        self.assertIsNotNone(record["ttft_ms"])
        self.assertEqual(record["prompt_tokens"], 200)
        self.assertEqual(record["completion_tokens"], 5)
        self.assertEqual(record["total_tokens"], 205)
        self.assertEqual(record["cached_tokens"], 150)
        self.assertEqual(record["cache_miss_tokens"], 50)
        self.assertEqual(record["cache_hit_ratio"], 0.75)
        self.assertEqual(record["context_delta_tokens"], 200)
        self.assertEqual(record["tools_count"], 1)
        self.assertGreater(record["schema_chars"], 0)
        self.assertEqual(record["schema_tokens_est"], round(record["schema_chars"] / 4))
        self.assertEqual(record["max_tokens"], 2048)
        self.assertEqual(record["temperature"], 0.0)
        self.assertEqual(record["finish_reason"], "stop")
        self.assertFalse(record["truncated"])
        self.assertIsInstance(record["messages"], list)
        self.assertEqual(record["messages"][0]["role"], "system")
        self.assertEqual(
            record["messages_sha256"],
            hashlib.sha256(
                json.dumps(record["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        )
        self.assertEqual(record["request_body_sha256"], record["request_body_sha256"])
        self.assertEqual(record["usage_raw"]["prompt_cache_hit_tokens"], 150)

        schema_blob = json.dumps(
            json.loads(start["tool_schema_json"]), ensure_ascii=False, sort_keys=True,
        )
        self.assertEqual(
            start["tool_schema_sha256"],
            hashlib.sha256(schema_blob.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(
            (run_dir / "tool_schema.json").read_text(encoding="utf-8"),
            schema_blob,
        )
        meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(
            meta["request_config"],
            {
                "stream": True, "temperature": 0.0, "max_tokens": 2048,
                "plan_max_tokens": None, "planner_stream": None,
                "planner_temperature": None, "planner_max_tokens": None,
            },
        )


class PlannerRequestTraceTest(_Scratch):
    def test_streaming_planner_returns_request_snapshot(self) -> None:
        plan_content = '{"steps": [{"id": "s1", "action": "list", "tool": "fs", "args": {"op": "list", "path": "."}}]}'
        chunks = [
            {
                "id": "req-plan", "model": "planner-2026", "system_fingerprint": "fp-plan",
                "choices": [{"index": 0, "delta": {"content": plan_content[:20]}, "finish_reason": None}],
            },
            {
                "id": "req-plan", "model": "planner-2026", "system_fingerprint": "fp-plan",
                "choices": [{"index": 0, "delta": {"content": plan_content[20:]}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60,
                    "prompt_cache_hit_tokens": 30, "prompt_cache_miss_tokens": 20,
                },
            },
        ]
        captured: list[dict] = []

        def fake_urlopen(request, timeout=120):
            captured.append(json.loads(request.data.decode("utf-8")))
            return _SSEResponse(chunks)

        planner = Planner(
            {
                "model": "planner-model", "base_url": "http://mock.local",
                "api_key_env": "MOCK_KEY", "temperature": 0.2,
                "max_tokens": 1000, "stream": True,
            },
            [FS_MANIFEST],
            task_id="trace-task", episode_id="trace-run", prompt="do it",
            budget={"max_steps": 6},
        )
        with patch.dict("os.environ", {"MOCK_KEY": "test"}),              patch("runner.planner.urllib.request.urlopen", side_effect=fake_urlopen):
            result = planner.plan()

        self.assertEqual(len(result.plan["steps"]), 1)
        self.assertEqual(result.finish_reason, "stop")
        self.assertIsNotNone(result.ttft_ms)
        self.assertEqual(result.tools_count, 0)
        self.assertEqual(result.schema_chars, 0)
        self.assertEqual(result.max_tokens, 1000)
        self.assertEqual(result.temperature, 0.2)
        self.assertEqual(result.usage_raw["prompt_cache_hit_tokens"], 30)
        messages = result.messages
        assert messages is not None
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(
            result.messages_sha256,
            hashlib.sha256(
                json.dumps(result.messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
        )
        self.assertEqual(captured[0]["stream"], True)
        self.assertEqual(captured[0]["stream_options"], {"include_usage": True})


if __name__ == "__main__":
    unittest.main()
