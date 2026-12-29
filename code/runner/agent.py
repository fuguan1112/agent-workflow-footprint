"""Agents: scripted (no model) and OpenAI-compatible HTTP (DeepSeek etc.)."""

from __future__ import annotations

import json
import http.client
import hashlib
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .episode import Action, Observation


_TOOL_NAME_SAFE = re.compile(r"[^A-Za-z0-9_-]")
_CONTEXT_OVERFLOW_RE = re.compile(
    r"maximum context length is (\d+) tokens.*?(?:request has|resulted in) (\d+) (?:input )?tokens",
    re.IGNORECASE | re.DOTALL,
)


def shrink_max_tokens_from_http_error(
    exc: urllib.error.HTTPError,
    current_max_tokens: int | None,
    *,
    safety_margin: int = 64,
    min_tokens: int = 64,
) -> tuple[int | None, str]:
    """Compute a smaller max_tokens from a context-overflow HTTP 400 error."""
    cached = getattr(exc, "_cached_error_body", None)
    if isinstance(cached, str):
        err_text = cached
    else:
        try:
            raw = exc.read()
            err_text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
        except Exception:
            err_text = str(exc)
        try:
            setattr(exc, "_cached_error_body", err_text)
        except Exception:
            pass
    match = _CONTEXT_OVERFLOW_RE.search(err_text)
    if not match:
        return None, err_text
    max_ctx = int(match.group(1))
    input_tokens = int(match.group(2))
    available = max_ctx - input_tokens - safety_margin
    if available < min_tokens:
        return None, err_text
    if current_max_tokens is not None and available >= current_max_tokens:
        return None, err_text
    return available, err_text


def rate_limit_delay(
    exc: urllib.error.HTTPError,
    rl_attempt: int,
    *,
    base_s: float = 5.0,
    cap_s: float = 60.0,
) -> float:
    """Seconds to wait after an HTTP 429: honor Retry-After, else capped backoff."""
    retry_after = None
    try:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
    except Exception:
        retry_after = None
    if retry_after:
        try:
            return min(cap_s, max(1.0, float(retry_after)))
        except ValueError:
            pass
    return min(cap_s, base_s * (2 ** rl_attempt))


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


def read_sse_completion(
    response: Any, t0: float,
) -> tuple[dict[str, Any], float, float | None]:
    """Read one SSE chat-completion stream into the non-stream shape.

    Returns (data, latency_ms, ttft_ms).  TTFT is the arrival of the first
    non-empty content, reasoning_content, or tool_call delta after the request
    was sent (reasoning models often emit reasoning_content before content).
    """
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] | None = None
    request_id = ""
    model = ""
    fingerprint: str | None = None
    finish_reason: str | None = None
    ttft_ms: float | None = None
    seen_done = False
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        chunk_text = line[5:].strip()
        if chunk_text == "[DONE]":
            seen_done = True
            break
        try:
            chunk = json.loads(chunk_text)
        except json.JSONDecodeError:
            continue
        request_id = str(chunk.get("id") or request_id)
        model = str(chunk.get("model") or model)
        fingerprint = chunk.get("system_fingerprint") or fingerprint
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if (
                delta.get("content")
                or delta.get("reasoning_content")
                or delta.get("tool_calls")
            ) and ttft_ms is None:
                ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
            text = delta.get("content")
            if text:
                content.append(str(text))
            for call in delta.get("tool_calls") or []:
                index = int(call.get("index", 0) or 0)
                slot = calls.setdefault(index, {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if call.get("id"):
                    slot["id"] = str(call["id"])
                fn = call.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])
    if not seen_done and finish_reason is None and not content and not calls:
        raise http.client.IncompleteRead(b"")
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content),
    }
    if calls:
        message["tool_calls"] = [calls[index] for index in sorted(calls)]
    data = {
        "id": request_id,
        "model": model,
        "system_fingerprint": fingerprint,
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": usage or {},
    }
    return data, latency_ms, ttft_ms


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
        self.last_ttft_ms: float | None = None
        self.last_started_at_unix: float | None = None
        self.last_ended_at_unix: float | None = None
        self._request_meta: dict[str, Any] = {}

    def _capture_request(self, body: dict[str, Any]) -> dict[str, Any]:
        """Snapshot the exact request shape for replay and billing audits."""
        messages = json.loads(json.dumps(
            body.get("messages") or [], ensure_ascii=False,
        ))
        tools = body.get("tools") or []
        messages_blob = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        tools_blob = (
            json.dumps(tools, ensure_ascii=False, sort_keys=True) if tools else ""
        )
        self._request_meta = {
            "messages": messages,
            "messages_sha256": hashlib.sha256(messages_blob.encode("utf-8")).hexdigest(),
            "request_body_sha256": hashlib.sha256(
                json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "tools_count": len(tools),
            "schema_chars": len(tools_blob),
            "max_tokens": body.get("max_tokens"),
            "temperature": body.get("temperature"),
        }
        return self._request_meta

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
        extra_body = self.cfg.get("extra_body")
        if isinstance(extra_body, dict):
            body.update(extra_body)
        body.update(extra)
        return body

    def _response_meta(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "request_id": data.get("id"),
            "response_model": data.get("model"),
            "system_fingerprint": data.get("system_fingerprint"),
            "started_at_unix": self.last_started_at_unix,
            "ended_at_unix": self.last_ended_at_unix,
        }

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise RuntimeError(f"missing API key: {self.api_key_env}")
        self.last_ttft_ms = None
        self.last_started_at_unix = round(time.time(), 6)
        self.last_ended_at_unix = None
        if body.get("stream"):
            result = self._post_stream(body, key)
        else:
            result = self._post_non_stream(body, key)
        self.last_ended_at_unix = round(time.time(), 6)
        return result

    def _post_non_stream(
        self,
        body: dict[str, Any],
        key: str,
        *,
        t0: float | None = None,
    ) -> tuple[dict[str, Any], float]:
        active_body = dict(body)
        payload = json.dumps(active_body).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        raw: bytes | None = None
        shrunk = False
        if t0 is None:
            t0 = time.perf_counter()
        rl_attempts = 0
        rl_max = max(0, int(self.cfg.get("rate_limit_max_attempts", 12)))
        attempt = -1
        while attempt < 2:
            attempt += 1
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
                if exc.code == 429 and rl_attempts < rl_max:
                    t0 = self._rate_limit_wait(exc, rl_attempts)
                    rl_attempts += 1
                    attempt -= 1
                    continue
                if exc.code == 400 and not shrunk:
                    new_max, _ = shrink_max_tokens_from_http_error(exc, active_body.get("max_tokens"))
                    if new_max is not None:
                        shrunk = True
                        active_body["max_tokens"] = new_max
                        if isinstance(self._request_meta, dict):
                            self._request_meta["max_tokens"] = new_max
                        payload = json.dumps(active_body).encode("utf-8")
                        continue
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

    def _post_stream(self, body: dict[str, Any], key: str) -> tuple[dict[str, Any], float]:
        """Stream one completion so TTFT is measured, then rebuild the message.

        Retries interrupted streams (e.g. IncompleteRead) up to
        ``stream_max_attempts`` times with capped exponential backoff, and
        optionally falls back to a non-streaming request if stream retries
        exhaust on a transport/stream error.
        """
        active_body = dict(body)
        payload = json.dumps(active_body).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        max_attempts = max(1, int(self.cfg.get("stream_max_attempts", 5)))
        fallback = bool(self.cfg.get("stream_fallback_to_non_stream", True))
        t0 = time.perf_counter()
        last_stream_exc: Exception | None = None
        shrunk = False
        rl_attempts = 0
        rl_max = max(0, int(self.cfg.get("rate_limit_max_attempts", 12)))
        attempt = -1
        while attempt < max_attempts - 1:
            attempt += 1
            self.last_ttft_ms = None
            request = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "Accept": "text/event-stream",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    return self._read_stream(response, t0)
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and rl_attempts < rl_max:
                    t0 = self._rate_limit_wait(exc, rl_attempts)
                    rl_attempts += 1
                    attempt -= 1
                    continue
                if exc.code == 400 and not shrunk:
                    new_max, _ = shrink_max_tokens_from_http_error(exc, active_body.get("max_tokens"))
                    if new_max is not None:
                        shrunk = True
                        active_body["max_tokens"] = new_max
                        if isinstance(self._request_meta, dict):
                            self._request_meta["max_tokens"] = new_max
                        payload = json.dumps(active_body).encode("utf-8")
                        continue
                if exc.code not in self.RETRYABLE_STATUS or attempt == max_attempts - 1:
                    raise
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as exc:
                last_stream_exc = exc
                if attempt == max_attempts - 1:
                    break
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
        if last_stream_exc is not None:
            if fallback:
                fallback_body = {
                    k: v for k, v in active_body.items() if k not in {"stream", "stream_options"}
                }
                self.last_ttft_ms = None
                return self._post_non_stream(fallback_body, key, t0=t0)
            raise last_stream_exc
        raise RuntimeError("stream failed without a response")  # pragma: no cover

    def _rate_limit_wait(self, exc: urllib.error.HTTPError, rl_attempt: int) -> float:
        """Sleep out a provider 429 and return a fresh t0.

        The wait is recorded separately (rate_limit_wait_ms / rate_limit_retries)
        and excluded from latency_ms/ttft_ms so throttling does not masquerade
        as model or engine latency.
        """
        delay = rate_limit_delay(exc, rl_attempt)
        time.sleep(delay)
        if isinstance(self._request_meta, dict):
            self._request_meta["rate_limit_wait_ms"] = round(
                float(self._request_meta.get("rate_limit_wait_ms") or 0.0) + delay * 1000, 3
            )
            self._request_meta["rate_limit_retries"] = int(
                self._request_meta.get("rate_limit_retries") or 0
            ) + 1
        return time.perf_counter()

    def _read_stream(self, response: Any, t0: float) -> tuple[dict[str, Any], float]:
        data, latency_ms, ttft_ms = read_sse_completion(response, t0)
        self.last_ttft_ms = ttft_ms
        return data, latency_ms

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
        if self.cfg.get("stream"):
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        request_meta = self._capture_request(body)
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
        finish_reason = data["choices"][0].get("finish_reason")
        return Action(
            kind="plan",
            steps=parse_plan(content),
            usage=usage,
            usage_raw=usage,
            latency_ms=latency_ms,
            ttft_ms=self.last_ttft_ms,
            model=self.model,
            finish_reason=finish_reason,
            truncated=False,
            **request_meta,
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
        request_meta: dict[str, Any] | None = None,
        finish_reason: str | None = None,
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
            usage_raw=usage if first else None,
            latency_ms=latency_ms if first else 0.0,
            ttft_ms=self.last_ttft_ms if first else None,
            model=self.model if first else None,
            request_id=meta.get("request_id") if first else None,
            response_model=meta.get("response_model") if first else None,
            system_fingerprint=meta.get("system_fingerprint") if first else None,
            finish_reason=finish_reason if first else None,
            truncated=False,
            started_at_unix=meta.get("started_at_unix") if first else None,
            ended_at_unix=meta.get("ended_at_unix") if first else None,
            **(request_meta or {} if first else {}),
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
        if self.cfg.get("stream"):
            extra["stream"] = True
            extra["stream_options"] = {"include_usage": True}
        body = self._body(**extra)
        request_meta = self._capture_request(body)

        data, latency_ms = self._post(body)
        message = data["choices"][0]["message"]
        finish_reason = data["choices"][0].get("finish_reason")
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
                response_meta=response_meta, request_meta=request_meta,
                finish_reason=finish_reason,
            )

        answer = message.get("content", "") or ""
        self.messages.append({"role": "assistant", "content": answer})
        return Action(
            kind="submit",
            answer=answer,
            usage=usage,
            usage_raw=usage,
            latency_ms=latency_ms,
            ttft_ms=self.last_ttft_ms,
            model=self.model,
            finish_reason=finish_reason,
            truncated=False,
            **request_meta,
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
