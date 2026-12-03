"""Agents: scripted (no model) and OpenAI-compatible HTTP (DeepSeek etc.)."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

from .episode import Action, Observation


class ScriptedAgent:
    """Reads a fixed action list; useful for contract/smoke tests."""

    def __init__(self, script_path: Path):
        self.actions = json.loads(Path(script_path).read_text(encoding="utf-8"))
        self.index = 0

    def act(self, obs: Observation) -> Action:
        if self.index >= len(self.actions):
            return Action(kind="submit", answer="script exhausted")
        item = self.actions[self.index]
        self.index += 1
        return Action(
            kind=item["type"],
            steps=item.get("steps", []),
            tool=item.get("tool"),
            args=item.get("args", {}),
            answer=item.get("answer", ""),
        )


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_plan(text: str) -> list[str]:
    """Accept a JSON plan or a plain numbered list; never crash on model prose."""
    raw = _strip_fence(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        data = data.get("steps") or data.get("plan")
    if isinstance(data, list):
        steps = [str(x).strip() for x in data if str(x).strip()]
        if steps:
            return steps[:12]
    steps = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)、])\s*", "", line).strip()
        if line:
            steps.append(line)
    return steps[:12] or ["完成用户请求"]


class OpenAIAgent:
    """Minimal OpenAI-compatible chat-completions client (stdlib only).

    A 阶段顺序执行工具调用：模型一次返回多个 tool_calls 时，第一个立即执行，
    其余排队，每拿到一个结果就按对应 id 回填 ``role=tool``，再返回队列里的下一个；
    不额外发 LLM 请求，也不重复记 llm_call。plan_track 任务会先单独要一份计划，
    再进入 tool-calling 循环。
    """

    def __init__(self, cfg: dict[str, Any], tools: list[dict[str, Any]], plan_track: bool = False):
        self.cfg = cfg
        self.tools = tools
        self.plan_track = plan_track
        self.plan_done = not plan_track
        self.model = cfg.get("model", os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
        self.base_url = str(cfg.get("base_url", os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))).rstrip("/")
        self.api_key_env = cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        self.messages: list[dict[str, Any]] = []
        self.started = False
        self.pending_tool_call_id: str | None = None
        # 模型一次返回多个 tool_calls 时，第一个立即执行，其余排队；
        # 每拿到一个 tool 结果就回填一条 role=tool，再返回队列里的下一个。
        self.pending_calls: list[dict[str, Any]] = []
        self.last_usage: dict[str, Any] = {}

    def _schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                },
            }
            for tool in self.tools
        ]

    def _system(self) -> str:
        text = (
            "You are a tool-using agent. Read the task, call tools when needed, "
            "and only submit after the requested file/answer exists. "
            "Never invent tool output. Paths are relative to the episode workspace."
        )
        if self.plan_track:
            text += " This task requires a short plan before any tool call."
        return text

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data, round((time.perf_counter() - t0) * 1000, 2)

    def _plan(self) -> Action:
        self.messages.append({
            "role": "user",
            "content": (
                "First return ONLY a JSON object like "
                '{"steps": ["step 1", "step 2", "step 3"]} '
                "with 3-6 concrete steps. Do not call a tool yet."
            ),
        })
        body = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.cfg.get("temperature", 0.2),
            "max_tokens": 500,
        }
        data, latency_ms = self._post(body)
        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        self.messages.append({"role": "assistant", "content": content})
        usage = data.get("usage") or {}
        self.last_usage = usage
        self.plan_done = True
        return Action(
            kind="plan",
            steps=parse_plan(content),
            usage=usage,
            latency_ms=latency_ms,
            model=self.model,
        )

    def _action_from_call(
        self,
        call: dict[str, Any],
        *,
        first: bool,
        latency_ms: float,
        usage: dict[str, Any],
    ) -> Action:
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_raw": fn.get("arguments", "")}
        self.pending_tool_call_id = call.get("id")
        return Action(
            kind="tool_call",
            tool=fn["name"],
            args=args,
            usage=usage if first else None,
            latency_ms=latency_ms if first else 0.0,
            model=self.model if first else None,
        )

    def act(self, obs: Observation) -> Action:
        if not self.started:
            self.messages = [
                {"role": "system", "content": self._system()},
                {"role": "user", "content": obs.content},
            ]
            self.started = True
        elif self.pending_tool_call_id:
            self.messages.append({
                "role": "tool",
                "tool_call_id": self.pending_tool_call_id,
                "content": obs.content or obs.error or "",
            })
            self.pending_tool_call_id = None
        else:
            self.messages.append({"role": "user", "content": f"observation:\n{obs.content}"})

        # 上一轮 assistant 消息里还有没执行的 tool_calls：按顺序逐个返回，
        # 不再发新的 LLM 请求，也不重复记 llm_call。
        if self.pending_calls:
            return self._action_from_call(
                self.pending_calls.pop(0), first=False, latency_ms=0.0, usage={},
            )

        if not self.plan_done:
            return self._plan()

        body = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.cfg.get("temperature", 0.2),
        }
        if self.tools:
            body["tools"] = self._schemas()
            body["tool_choice"] = "auto"

        data, latency_ms = self._post(body)
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        self.last_usage = usage

        if message.get("tool_calls"):
            calls = message["tool_calls"]
            self.messages.append({
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": calls,
            })
            self.pending_calls = list(calls[1:])
            return self._action_from_call(
                calls[0], first=True, latency_ms=latency_ms, usage=usage,
            )

        answer = message.get("content", "") or ""
        self.messages.append({"role": "assistant", "content": answer})
        return Action(kind="submit", answer=answer, usage=usage, latency_ms=latency_ms, model=self.model)


def make_agent(cfg: dict[str, Any], tools: list[dict[str, Any]], root: Path, plan_track: bool = False):
    kind = cfg.get("kind", "scripted")
    if kind == "scripted":
        script = Path(cfg["script"])
        if not script.is_absolute():
            script = root / script
        return ScriptedAgent(script)
    if kind == "openai":
        return OpenAIAgent(cfg, tools, plan_track=plan_track)
    raise ValueError(f"unknown agent kind: {kind!r}")
