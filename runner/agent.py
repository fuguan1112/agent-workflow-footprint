"""Agents: scripted (no model) and OpenAI-compatible HTTP (DeepSeek etc.)."""

from __future__ import annotations

import json
import os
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


class OpenAIAgent:
    """Minimal OpenAI-compatible chat-completions client (stdlib only).

    For A stage this is intentionally one tool call at a time and keeps a
    simple text history.  Proper tool-message pairing comes in B stage.
    """

    def __init__(self, cfg: dict[str, Any], tools: list[dict[str, Any]]):
        self.cfg = cfg
        self.tools = tools
        self.model = cfg.get("model", os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
        self.base_url = str(cfg.get("base_url", os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))).rstrip("/")
        self.api_key_env = cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        self.messages: list[dict[str, str]] = []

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

    def act(self, obs: Observation) -> Action:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        if not self.messages:
            self.messages = [
                {"role": "system", "content": "You are a tool-using agent. Call tools when needed; submit when the task is done."},
                {"role": "user", "content": obs.content},
            ]
        else:
            self.messages.append({"role": "user", "content": f"observation:\n{obs.content}"})

        body = {
            "model": self.model,
            "messages": self.messages,
            "tools": self._schemas(),
            "tool_choice": "auto",
            "temperature": self.cfg.get("temperature", 0.2),
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}

        if message.get("tool_calls"):
            call = message["tool_calls"][0]
            fn = call["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_raw": fn.get("arguments", "")}
            self.messages.append(message)
            return Action(
                kind="tool_call", tool=fn["name"], args=args,
                usage=usage, latency_ms=latency_ms, model=self.model,
            )

        answer = message.get("content", "")
        self.messages.append(message)
        return Action(kind="submit", answer=answer, usage=usage, latency_ms=latency_ms, model=self.model)


def make_agent(cfg: dict[str, Any], tools: list[dict[str, Any]], root: Path):
    kind = cfg.get("kind", "scripted")
    if kind == "scripted":
        script = Path(cfg["script"])
        if not script.is_absolute():
            script = root / script
        return ScriptedAgent(script)
    if kind == "openai":
        return OpenAIAgent(cfg, tools)
    raise ValueError(f"unknown agent kind: {kind!r}")
