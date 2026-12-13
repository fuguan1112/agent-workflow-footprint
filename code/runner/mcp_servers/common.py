"""Minimal model-context-protocol stdio server.

This is a deliberately small JSON-RPC subset: initialize, tools/list,
tools/call, runner/reset, runner/snapshot, runner/health and ping.  It is not a
replacement for the official SDK; the manifest records the subset explicitly.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from runner.tools import ToolAdapter


def _configure_utf8_stdio() -> None:
    """Make the JSON-RPC pipe independent of the Windows locale code page."""
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def _write(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _error(request_id: Any, code: int, message: str) -> None:
    _write({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})


def serve(
    adapter: ToolAdapter,
    *,
    server_name: str,
    tool_name: str,
    description: str,
    input_schema: dict[str, Any],
) -> None:
    _configure_utf8_stdio()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            _error(None, -32700, f"parse error: {exc}")
            continue
        if not isinstance(message, dict):
            _error(None, -32600, "request must be an object")
            continue
        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            params = {}
        if request_id is None and method.startswith("notifications/"):
            continue
        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": server_name, "version": str(adapter.manifest.get("version", "0.1.0"))},
                }
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": tool_name,
                            "description": description,
                            "inputSchema": input_schema,
                        }
                    ]
                }
            elif method == "tools/call":
                if str(params.get("name") or "") != tool_name:
                    raise ValueError(f"unknown tool: {params.get('name')!r}")
                arguments = params.get("arguments") or {}
                if not isinstance(arguments, dict):
                    raise ValueError("arguments must be an object")
                try:
                    content = adapter.call(arguments)
                    result = {"content": [{"type": "text", "text": content}], "isError": False}
                except Exception as exc:  # tool error is data, not a transport failure
                    result = {
                        "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                        "isError": True,
                    }
            elif method == "runner/reset":
                result = adapter.reset()
            elif method == "runner/snapshot":
                result = adapter.snapshot()
            elif method == "runner/health":
                result = adapter.health()
            elif method == "ping":
                result = {}
            else:
                _error(request_id, -32601, f"method not found: {method}")
                continue
        except Exception as exc:  # noqa: BLE001 - JSON-RPC error response
            _error(request_id, -32603, f"{type(exc).__name__}: {exc}")
            continue
        _write({"jsonrpc": "2.0", "id": request_id, "result": result})
