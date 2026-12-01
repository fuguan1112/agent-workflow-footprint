"""Mocked OpenAI path: plan first, one tool call, then submit."""

from __future__ import annotations

import json
import unittest
from unittest import mock

from runner.agent import OpenAIAgent
from runner.episode import Observation
from runner.tools import FS_MANIFEST


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _reply(message: dict, total: int) -> _FakeResponse:
    return _FakeResponse({
        "choices": [{"message": message}],
        "usage": {"total_tokens": total},
    })


class OpenAIPathTest(unittest.TestCase):
    def test_plan_then_tool_then_submit_pairs_tool_call_id(self) -> None:
        cfg = {
            "kind": "openai",
            "model": "mock-model",
            "base_url": "http://mock.local",
            "api_key_env": "MOCK_KEY",
            "temperature": 0.0,
        }
        replies = [
            _reply({"content": '{"steps": ["list", "read", "write"]}'}, 30),
            _reply({
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "fs",
                        "arguments": json.dumps({"op": "read", "path": "data/sales.csv"}),
                    },
                }],
            }, 40),
            _reply({"content": "done"}, 10),
        ]

        with mock.patch.dict("os.environ", {"MOCK_KEY": "test"}), \
             mock.patch("runner.agent.urllib.request.urlopen", side_effect=replies):
            agent = OpenAIAgent(cfg, [FS_MANIFEST], plan_track=True)
            plan = agent.act(Observation(kind="task", content="sum sales"))
            self.assertEqual(plan.kind, "plan")
            self.assertEqual(plan.steps, ["list", "read", "write"])

            call = agent.act(Observation(kind="plan_ack", content="plan recorded"))
            self.assertEqual(call.kind, "tool_call")
            self.assertEqual(call.tool, "fs")
            self.assertEqual(call.args["op"], "read")

            done = agent.act(Observation(kind="tool_result", content="region,amount\nNorth,300"))
            self.assertEqual(done.kind, "submit")
            self.assertEqual(done.answer, "done")

        tool_messages = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual(tool_messages[0]["tool_call_id"], "call_1")
        self.assertIn("region,amount", tool_messages[0]["content"])


if __name__ == "__main__":
    unittest.main()
