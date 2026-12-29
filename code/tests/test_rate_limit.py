"""HTTP 429 rate-limit handling: long backoff, excluded from latency, recorded."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from email.message import Message
from unittest import mock

from runner import agent as agent_mod
from runner.agent import OpenAIAgent, rate_limit_delay


def _http_429(retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("http://x", 429, "Too Many Requests", headers, io.BytesIO(b"{}"))


class _Resp:
    def __init__(self, payload: dict):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class RateLimitTest(unittest.TestCase):
    def test_delay_honors_retry_after_and_caps(self) -> None:
        self.assertEqual(rate_limit_delay(_http_429("7"), 0), 7.0)
        self.assertEqual(rate_limit_delay(_http_429("999"), 0), 60.0)
        self.assertEqual(rate_limit_delay(_http_429(), 0), 5.0)
        self.assertEqual(rate_limit_delay(_http_429(), 10), 60.0)

    def test_agent_retries_429_beyond_normal_attempts_and_records_wait(self) -> None:
        ok = {"id": "r1", "model": "m", "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}
        side = [_http_429("2")] * 5 + [_Resp(ok)]
        agent = OpenAIAgent({"model": "m", "base_url": "http://x", "api_key_env": "RL_TEST_KEY"}, [])
        with mock.patch.dict("os.environ", {"RL_TEST_KEY": "k"}), \
                mock.patch.object(agent_mod.urllib.request, "urlopen", side_effect=side), \
                mock.patch.object(agent_mod.time, "sleep") as sleep:
            from runner.episode import Observation
            action = agent.act(Observation(kind="task", content="hi"))
        self.assertEqual(action.kind, "submit")
        self.assertEqual(action.rate_limit_retries, 5)
        self.assertEqual(action.rate_limit_wait_ms, 10000.0)
        self.assertEqual(sleep.call_count, 5)


if __name__ == "__main__":
    unittest.main()
