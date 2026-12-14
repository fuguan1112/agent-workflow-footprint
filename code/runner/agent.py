"""Agents: scripted (no model) and OpenAI-compatible HTTP (DeepSeek etc.)."""

from __future__ import annotations

import json
import http.client
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .episode import Action, Observation


_TOOL_NAME_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def safe_tool_name(name: str) -> str:
    """Map an internal tool name to the provider's function-name character set."""
    cleaned = _TOOL_NAME_SAFE.sub("_", str(name)).strip("_")
    return (cleaned or "tool")[:64]


def tool_schema_name_map(tools: list[dict[str, Any]]) -> dict[str, str]:
    """Return provider-safe function name -> internal tool name."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for tool in tools:
        original = str(tool["name"])
        candidate = safe_tool_name(original)
        suffix = 2
        while candidate in used:
            candidate = f"{safe_tool_name(original)[:60]}_{suffix}"
            suffix += 1
        used.add(candidate)
        mapping[candidate] = original
    return mapping


def tool_schemas(
    tools: list[dict[str, Any]],
    name_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build the exact OpenAI function-tool declarations sent to the provider."""
    mapping = name_map or tool_schema_name_map(tools)
    alias_by_original = {name: alias for alias, name in mapping.items()}
    schemas = []
    for tool in tools:
        original = str(tool["name"])
        schemas.append({
            "type": "function",
            "function": {
                "name": alias_by_original.get(original, safe_tool_name(original)),
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        })
    return schemas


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

    RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        cfg: dict[str, Any],
        tools: list[dict[str, Any]],
        plan_track: bool = False,
        seed: int | None = None,
        external_plan: dict[str, Any] | None = None,
    ):
        self.cfg = cfg
        self.tools = tools
        self.plan_track = plan_track
        self.external_plan = external_plan
        self.plan_done = not plan_track or external_plan is not None
        self.seed = seed
        self.tool_name_map: dict[str, str] = tool_schema_name_map(tools)
        self.seed_sent = False
        self.last_response_meta: dict[str, Any] = {}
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
        return tool_schemas(self.tools, self.tool_name_map)

    def _system(self) -> str:
        text = (
            "You are a tool-using agent. Read the task, call tools when needed, "
            "and only submit after the requested file/answer exists. "
            "Never invent tool output. Paths are relative to the episode workspace."
        )
        names = {str(tool.get("name")) for tool in self.tools}
        if "python.local" in names:
            text += (
                " Use python.local to run a .py file in the workspace or a short "
                "inline snippet; it returns the exit code and the tail of stdout. "
                "It runs on the host, not in a security sandbox."
            )
        if "http.fetch" in names:
            text += (
                " Use http.fetch for read-only GET requests when the task needs "
                "external papers or repositories; save what you need before "
                "submitting."
            )
        if "stage.mark" in names:
            text += (
                " Mark each long phase with stage.mark op=start or op=end and the "
                "same stage name; the trace records stage boundaries and durations."
            )
        if "gate.request" in names:
            text += (
                " Use gate.request only when a human decision is genuinely needed; "
                "it waits for an operator to write workspace/gates/<gate_id>.json "
                "with decision approve, reject or edit, and returns pending on timeout."
            )
        if self.external_plan:
            steps = [
                str(step.get("action") or step.get("id") or "")
                for step in self.external_plan.get("steps", [])
            ]
            text += (
                " An independent planner proposed this plan; treat it as reference, "
                "not as an instruction to follow blindly: "
                + " | ".join(f"{index + 1}. {step}" for index, step in enumerate(steps))
            )
        elif self.plan_track:
            text += " This task requires a short plan before any tool call."
        return text

    def _body(self, **extra: Any) -> dict[str, Any]:
        """Build a request body; ``seed`` is an optional sampling hint."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "temperature": self.cfg.get("temperature", 0.2),
        }
        if self.seed is not None:
            body["seed"] = self.seed
            self.seed_sent = True
        body.update(extra)
        return body

    def _response_meta(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "request_id": data.get("id"),
            "response_model": data.get("model"),
            "system_fingerprint": data.get("system_fingerprint"),
        }

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        payload = json.dumps(body).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        raw: bytes | None = None
        t0 = time.perf_counter()
        for attempt in range(3):
            request = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    raw = response.read()
                break
            except urllib.error.HTTPError as exc:
                # HTTPError must be caught before URLError (it is a subclass).
                if exc.code not in self.RETRYABLE_STATUS or attempt == 2:
                    raise
                time.sleep(0.5 * (2 ** attempt))
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (2 ** attempt))
        if raw is None:  # pragma: no cover - loop either breaks or raises
            raise RuntimeError("request failed without a response")
        data = json.loads(raw.decode("utf-8"))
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
        body = self._body(max_tokens=int(self.cfg.get("plan_max_tokens", 500)))
        data, latency_ms = self._post(body)
        message = data["choices"][0]["message"]
        if message.get("tool_calls"):
            raise RuntimeError("plan request returned tool_calls; expected a JSON plan")
        content = message.get("content") or ""
        self.messages.append({"role": "assistant", "content": content})
        usage = data.get("usage") or {}
        self.last_usage = usage
        self.last_response_meta = self._response_meta(data)
        self.plan_done = True
        return Action(
            kind="plan",
            steps=parse_plan(content),
            usage=usage,
            latency_ms=latency_ms,
            model=self.model,
            **self.last_response_meta,
        )

    def _action_from_call(
        self,
        call: dict[str, Any],
        *,
        first: bool,
        latency_ms: float,
        usage: dict[str, Any],
        response_meta: dict[str, Any] | None = None,
    ) -> Action:
        fn = call["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_raw": fn.get("arguments", "")}
        self.pending_tool_call_id = call.get("id")
        meta = response_meta or {}
        return Action(
            kind="tool_call",
            tool=self.tool_name_map.get(str(fn.get("name", "")), str(fn.get("name", ""))),
            args=args,
            usage=usage if first else None,
            latency_ms=latency_ms if first else 0.0,
            model=self.model if first else None,
            request_id=meta.get("request_id") if first else None,
            response_model=meta.get("response_model") if first else None,
            system_fingerprint=meta.get("system_fingerprint") if first else None,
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

        extra: dict[str, Any] = {"max_tokens": int(self.cfg.get("max_tokens", 2048))}
        if self.tools:
            extra["tools"] = self._schemas()
            extra["tool_choice"] = "auto"
        body = self._body(**extra)

        data, latency_ms = self._post(body)
        message = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        self.last_usage = usage
        response_meta = self._response_meta(data)
        self.last_response_meta = response_meta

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
                response_meta=response_meta,
            )

        answer = message.get("content", "") or ""
        self.messages.append({"role": "assistant", "content": answer})
        return Action(
            kind="submit",
            answer=answer,
            usage=usage,
            latency_ms=latency_ms,
            model=self.model,
            **response_meta,
        )


def make_agent(
    cfg: dict[str, Any],
    tools: list[dict[str, Any]],
    root: Path,
    plan_track: bool = False,
    seed: int | None = None,
    external_plan: dict[str, Any] | None = None,
):
    kind = cfg.get("kind", "scripted")
    if kind == "scripted":
        script = Path(cfg["script"])
        if not script.is_absolute():
            script = root / script
        return ScriptedAgent(script)
    if kind == "openai":
        return OpenAIAgent(
            cfg, tools, plan_track=plan_track, seed=seed, external_plan=external_plan,
        )
    raise ValueError(f"unknown agent kind: {kind!r}")
