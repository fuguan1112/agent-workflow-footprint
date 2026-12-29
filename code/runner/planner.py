"""Independent planner track.

The planner sees only the task prompt, tool manifests and budget.  It never sees
success checks, fixture answers or evaluation details, so its plan can be
compared with execution without leaking the expected result.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .agent import _strip_fence, rate_limit_delay, read_sse_completion, shrink_max_tokens_from_http_error


class PlannerError(RuntimeError):
    """Planner could not produce a usable plan."""


class PlanParseError(PlannerError):
    """Planner returned text that is not a valid plan object."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _sha16(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:16]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def normalize_plan(
    raw: Any,
    *,
    task_id: str,
    plan_id: str,
    source: str,
    assumptions: list[str] | None = None,
    allowed_tools: set[str] | None = None,
) -> dict[str, Any]:
    """Turn a planner response into the plan.json schema.

    String steps are accepted as a fallback and chained; object steps keep their
    explicit depends_on.  Unknown step tools are rejected so a hallucinated
    tool cannot silently enter the plan.
    """
    if isinstance(raw, dict):
        items = raw.get("steps") or raw.get("plan")
        raw_assumptions = raw.get("assumptions")
    else:
        items = raw
        raw_assumptions = None
    if not isinstance(items, list) or not items:
        raise PlanParseError("plan object has no non-empty steps array")

    steps: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, item in enumerate(items):
        if isinstance(item, str):
            step = {"action": item.strip()}
        elif isinstance(item, dict):
            step = dict(item)
        else:
            raise PlanParseError(f"step {index} is not an object or string")

        raw_id = str(step.get("id") or f"s{index + 1}").strip()
        step_id = raw_id if raw_id and raw_id not in used_ids else f"s{index + 1}"
        while step_id in used_ids:
            step_id = f"s{len(used_ids) + 1}"
        used_ids.add(step_id)

        tool = step.get("tool")
        if tool is not None:
            tool = str(tool).strip() or None
        if tool and allowed_tools is not None and tool not in allowed_tools:
            raise PlanParseError(f"step {step_id} uses unknown tool: {tool}")

        args = step.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise PlanParseError(f"step {step_id}.args must be an object")

        depends = step.get("depends_on")
        if depends is None:
            depends = []
        depends_on = _string_list(depends)
        for parent in depends_on:
            if parent not in used_ids:
                raise PlanParseError(f"step {step_id} depends on unknown step: {parent}")

        action = step.get("action") or step.get("description") or step.get("expected_output")
        if not isinstance(action, str) or not action.strip():
            action = f"step {index + 1}"
        steps.append({
            "id": step_id,
            "action": action.strip(),
            "tool": tool,
            "args": args,
            "depends_on": depends_on,
            "expected_output": str(step.get("expected_output") or ""),
            "success_criteria": str(step.get("success_criteria") or ""),
        })

    if all(not step["depends_on"] for step in steps) and len(steps) > 1:
        for index in range(1, len(steps)):
            steps[index]["depends_on"] = [steps[index - 1]["id"]]

    edges = [[parent, step["id"]] for step in steps for parent in step["depends_on"]]
    assumptions_out = _string_list(assumptions if assumptions is not None else raw_assumptions)
    return {
        "plan_id": plan_id,
        "task_id": task_id,
        "source": source,
        "created_at": _now_iso(),
        "context_fields": ["prompt", "tools", "budget"],
        "steps": steps,
        "edges": edges,
        "assumptions": assumptions_out,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
        "parse_retries": 0,
        "raw_response_hash": "",
    }


@dataclass
class PlanResult:
    plan: dict[str, Any]
    content: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    model: str = ""
    request_id: str | None = None
    response_model: str | None = None
    system_fingerprint: str | None = None
    parse_retries: int = 0
    usage_raw: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] | None = None
    messages_sha256: str | None = None
    request_body_sha256: str | None = None
    tools_count: int = 0
    schema_chars: int = 0
    max_tokens: int | None = None
    temperature: float | None = None
    ttft_ms: float | None = None
    finish_reason: str | None = None
    truncated: bool = False
    started_at_unix: float | None = None
    ended_at_unix: float | None = None


class Planner:
    """OpenAI-compatible planner client (stdlib only)."""

    RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        cfg: dict[str, Any],
        tools: list[dict[str, Any]],
        *,
        task_id: str,
        episode_id: str,
        prompt: str,
        budget: dict[str, Any],
    ) -> None:
        self.cfg = dict(cfg)
        self.tools = tools
        self.task_id = task_id
        self.episode_id = episode_id
        self.prompt = prompt
        self.budget = budget
        self.provider = str(cfg.get("provider") or "deepseek")
        self.model = str(
            cfg.get("model")
            or os.environ.get("PLANNER_MODEL")
            or "deepseek-chat"
        )
        self.base_url = str(
            cfg.get("base_url")
            or os.environ.get("PLANNER_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or "https://api.deepseek.com"
        ).rstrip("/")
        self.api_key_env = str(cfg.get("api_key_env") or "DEEPSEEK_API_KEY")
        self.temperature = float(cfg.get("temperature", 0.2))
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.timeout_s = float(cfg.get("timeout_s", 120))
        self.tool_names = {str(tool.get("name")) for tool in tools if tool.get("name")}
        self.last_ttft_ms: float | None = None
        self.last_started_at_unix: float | None = None
        self.last_ended_at_unix: float | None = None
        self._request_meta: dict[str, Any] = {}

    def _capture_request(self, body: dict[str, Any]) -> dict[str, Any]:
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

    def _messages(self) -> list[dict[str, str]]:
        tool_lines = []
        for tool in self.tools:
            tool_lines.append(json.dumps({
                "name": tool.get("name"),
                "description": tool.get("description"),
                "input_schema": tool.get("input_schema"),
            }, ensure_ascii=False))
        instruction = (
            "You are the planning track of a tool-using agent. Return ONLY a JSON object "
            "with this shape: {\"steps\":[{\"id\":\"s1\",\"action\":\"...\","
            "\"tool\":\"...\",\"args\":{},\"depends_on\":[],"
            "\"expected_output\":\"...\",\"success_criteria\":\"...\"}],"
            "\"assumptions\":[\"...\"]}. "
            "Use 3-8 steps, unique ids, and only the listed tools. "
            "Every depends_on must reference an earlier step id. "
            "Do not include expected answers, hidden tests, or success-check details."
        )
        context = (
            f"TASK_ID: {self.task_id}\nPROMPT:\n{self.prompt}\n\n"
            f"TOOLS:\n" + "\n".join(tool_lines) + "\n\n"
            f"BUDGET:\n{json.dumps(self.budget, ensure_ascii=False, sort_keys=True)}"
        )
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": context},
        ]

    def _post(self, messages: list[dict[str, str]]) -> tuple[dict[str, Any], float]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise PlannerError(f"missing API key: {self.api_key_env}")
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        extra_body = self.cfg.get("extra_body")
        if isinstance(extra_body, dict):
            body.update(extra_body)
        stream = bool(self.cfg.get("stream"))
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        self._capture_request(body)
        payload = json.dumps(body).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        raw: bytes | None = None
        stream_data: dict[str, Any] | None = None
        max_attempts = max(1, int(self.cfg.get("stream_max_attempts", 5))) if stream else 3
        fallback = bool(self.cfg.get("stream_fallback_to_non_stream", True))
        last_stream_exc: Exception | None = None
        shrunk = False
        self.last_started_at_unix = round(time.time(), 6)
        self.last_ended_at_unix = None
        t0 = time.perf_counter()
        rl_attempts = 0
        rl_max = max(0, int(self.cfg.get("rate_limit_max_attempts", 12)))
        attempt = -1
        while attempt < max_attempts - 1:
            attempt += 1
            self.last_ttft_ms = None
            request = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                    if stream:
                        stream_data, _, ttft_ms = read_sse_completion(response, t0)
                        self.last_ttft_ms = ttft_ms
                    else:
                        raw = response.read()
                last_stream_exc = None
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and rl_attempts < rl_max:
                    time.sleep(rate_limit_delay(exc, rl_attempts))
                    rl_attempts += 1
                    attempt -= 1
                    t0 = time.perf_counter()
                    continue
                if exc.code == 400 and not shrunk:
                    new_max, _ = shrink_max_tokens_from_http_error(exc, body.get("max_tokens"))
                    if new_max is not None:
                        shrunk = True
                        body["max_tokens"] = new_max
                        if isinstance(self._request_meta, dict):
                            self._request_meta["max_tokens"] = new_max
                        payload = json.dumps(body).encode("utf-8")
                        continue
                if exc.code not in self.RETRYABLE_STATUS or attempt == max_attempts - 1:
                    raise PlannerError(f"planner HTTP {exc.code}: {exc.reason}") from exc
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as exc:
                last_stream_exc = exc
                if attempt == max_attempts - 1:
                    if stream and fallback:
                        break
                    raise PlannerError(f"planner request failed: {exc}") from exc
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
        if stream and last_stream_exc is not None and fallback:
            fallback_body = {
                k: v for k, v in body.items() if k not in {"stream", "stream_options"}
            }
            self.last_ttft_ms = None
            fallback_request = urllib.request.Request(
                url,
                data=json.dumps(fallback_body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            try:
                with urllib.request.urlopen(fallback_request, timeout=self.timeout_s) as response:
                    raw = response.read()
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
            ) as exc:
                raise PlannerError(f"planner request failed: {exc}") from exc
        if stream_data is not None:
            self.last_ended_at_unix = round(time.time(), 6)
            return stream_data, round((time.perf_counter() - t0) * 1000, 2)
        if raw is None:  # pragma: no cover
            raise PlannerError("planner request failed without a response")
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise PlannerError(f"planner response is not JSON: {exc}") from exc
        self.last_ended_at_unix = round(time.time(), 6)
        return data, round((time.perf_counter() - t0) * 1000, 2)


    def plan(self) -> PlanResult:
        messages = self._messages()
        parse_retries = 0
        last_error = ""
        last_content = ""
        for attempt in range(2):
            data, latency_ms = self._post(messages)
            try:
                message = data["choices"][0]["message"]
                content = message.get("content") or ""
            except (KeyError, IndexError) as exc:
                raise PlannerError("planner response has no choices[0].message") from exc
            last_content = content
            usage = data.get("usage") or {}
            source_model = str(data.get("model") or self.model)
            source = f"{self.provider}/{self.model}@{source_model}"
            try:
                plan = normalize_plan(
                    json.loads(_strip_fence(content)),
                    task_id=self.task_id,
                    plan_id=f"{self.episode_id}-plan",
                    source=source,
                    allowed_tools=self.tool_names,
                )
            except (json.JSONDecodeError, PlanParseError) as exc:
                last_error = str(exc)
                if attempt == 0:
                    parse_retries = 1
                    messages = messages + [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                "Your previous response was not a valid plan: "
                                f"{last_error}. Return only the JSON object, no prose."
                            ),
                        },
                    ]
                    continue
                raise PlanParseError(f"planner parse failed after retry: {last_error}") from exc

            plan["usage"] = usage
            plan["parse_retries"] = parse_retries
            plan["raw_response_hash"] = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
            finish_reason = data["choices"][0].get("finish_reason")
            request_meta = dict(self._request_meta)
            return PlanResult(
                plan=plan,
                content=content,
                usage=usage,
                usage_raw=usage,
                latency_ms=latency_ms,
                model=self.model,
                request_id=data.get("id"),
                response_model=data.get("model"),
                system_fingerprint=data.get("system_fingerprint"),
                parse_retries=parse_retries,
                messages=request_meta.get("messages"),
                messages_sha256=request_meta.get("messages_sha256"),
                request_body_sha256=request_meta.get("request_body_sha256"),
                tools_count=int(request_meta.get("tools_count", 0) or 0),
                schema_chars=int(request_meta.get("schema_chars", 0) or 0),
                max_tokens=request_meta.get("max_tokens"),
                temperature=request_meta.get("temperature"),
                ttft_ms=self.last_ttft_ms,
                finish_reason=finish_reason,
                truncated=False,
                started_at_unix=self.last_started_at_unix,
                ended_at_unix=self.last_ended_at_unix,
            )
        raise PlanParseError(
            f"planner parse failed: {last_error}; content={last_content[:200]!r}"
        )
