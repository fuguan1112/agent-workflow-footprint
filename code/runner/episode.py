"""Shared data objects for the runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Action:
    """What the agent decides to do next."""

    kind: str  # plan | tool_call | submit
    steps: list[str] = field(default_factory=list)
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    answer: str = ""
    status: str = "ok"
    usage: dict[str, Any] | None = None
    usage_raw: dict[str, Any] | None = None
    latency_ms: float | None = None
    ttft_ms: float | None = None
    model: str | None = None
    request_id: str | None = None
    response_model: str | None = None
    system_fingerprint: str | None = None
    messages: list[dict[str, Any]] | None = None
    messages_sha256: str | None = None
    request_body_sha256: str | None = None
    tools_count: int = 0
    schema_chars: int = 0
    max_tokens: int | None = None
    temperature: float | None = None
    finish_reason: str | None = None
    truncated: bool = False
    started_at_unix: float | None = None
    ended_at_unix: float | None = None
    rate_limit_wait_ms: float = 0.0
    rate_limit_retries: int = 0


@dataclass
class Observation:
    """What the environment returns to the agent."""

    kind: str  # task | plan_ack | tool_result
    content: str = ""
    tool: str = ""
    error: str = ""
    status: str = "ok"
    latency_ms: float = 0.0
    bytes_in: int = 0
    bytes_out: int = 0
    cpu_pct: float | None = None
    rss_mb: float | None = None
    gpu_mem_mb: float | None = None
    resource_scope: dict[str, str] = field(default_factory=dict)
    client_footprint: dict[str, Any] = field(default_factory=dict)
    server_footprint: dict[str, Any] | None = None
    network_rtt_ms: float | None = None
    failure_origin: str = ""
    retryable: bool = False
    attempt: int = 1
    retry_count: int = 0
    idempotency_key: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
