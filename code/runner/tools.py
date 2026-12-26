"""Tool adapters and the single runtime facade used by the agent.

One tool = backend + adapter + manifest.  The runtime owns the cross-cutting
policy (allow-list, JSON-schema checks, permissions, approval, timing, byte
counts and resource sampling); adapters only execute one tool's operation.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import sqlite3
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable

from .episode import Observation
from .observe import FootprintSampler, ResourceSampler
from .service_registry import ServiceRegistry, terminate_process_tree, wait_port_released
from .l2_tools import MlTrainAdapter, ServiceHttpAdapter, SimEvalAdapter
from .tool_pool import MOCK_MANIFESTS

def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


FS_MANIFEST: dict[str, Any] = {
    "name": "fs",
    "version": "0.1.0",
    "description": "Local filesystem tool. op=list/read/write; paths are relative to the episode workspace.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["list", "read", "write"]},
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["op", "path"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["list", "read", "write"],
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_python",
    "license": "MIT",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_deterministic",
}

SQLITE_MANIFEST: dict[str, Any] = {
    "name": "sqlite",
    "version": "0.1.0",
    "description": "Read-only SQLite tool over one workspace database. op=query/tables/schema; db is relative to the episode workspace.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["query", "tables", "schema"]},
            "db": {"type": "string"},
            "sql": {"type": "string"},
            "params": {"type": "array"},
            "table": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "required": ["op", "db"],
    },
    "side_effect": "read",
    "allowed_operations": ["query", "tables", "schema"],
    "required_by_op": {
        "query": ["db", "sql"],
        "tables": ["db"],
        "schema": ["db", "table"],
    },
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_sqlite",
    "license": "Public Domain",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}

SQLITE_WRITE_MANIFEST: dict[str, Any] = {
    "name": "sqlite.local",
    "version": "0.2.0",
    "description": "Read-write SQLite tool over one workspace database. op=query/execute/executemany/tables/schema; db is relative to the episode workspace.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["query", "execute", "executemany", "tables", "schema"]},
            "db": {"type": "string"},
            "sql": {"type": "string"},
            "params": {"type": "array"},
            "table": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "required": ["op", "db"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["query", "execute", "executemany", "tables", "schema"],
    "required_by_op": {
        "query": ["db", "sql"],
        "execute": ["db", "sql"],
        "executemany": ["db", "sql", "params"],
        "tables": ["db"],
        "schema": ["db", "table"],
    },
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_sqlite",
    "license": "Public Domain",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_deterministic",
}

FILESYSTEM_MCP_MANIFEST: dict[str, Any] = {
    "name": "filesystem.mcp",
    "version": "0.1.0",
    "description": "Filesystem tool exposed by a local stdio protocol server; same operations as fs.",
    "input_schema": FS_MANIFEST["input_schema"],
    "side_effect": "read_write",
    "allowed_operations": ["list", "read", "write"],
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_stdio_mcp_subset",
    "license": "MIT",
    "reset_policy": "copy_initial_state",
    "exec_mode": "mcp_stdio",
    "protocol": "mcp_stdio_jsonrpc_subset_2024-11-05",
}

SQLITE_MCP_MANIFEST: dict[str, Any] = {
    "name": "sqlite.mcp",
    "version": "0.2.0",
    "description": "Read-write SQLite tool exposed by a local stdio protocol server; same operations as sqlite.local.",
    "input_schema": SQLITE_WRITE_MANIFEST["input_schema"],
    "side_effect": "read_write",
    "allowed_operations": ["query", "execute", "executemany", "tables", "schema"],
    "required_by_op": dict(SQLITE_WRITE_MANIFEST["required_by_op"]),
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_stdio_mcp_subset",
    "license": "Public Domain",
    "reset_policy": "copy_initial_state",
    "exec_mode": "mcp_stdio",
    "protocol": "mcp_stdio_jsonrpc_subset_2024-11-05",
}

GIT_MANIFEST: dict[str, Any] = {
    "name": "git.local",
    "version": "0.1.0",
    "description": "Read-only local Git tool. op=status/diff/log; the repository is the episode workspace.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["status", "diff", "log"]},
            "path": {"type": "string"},
            "ref": {"type": "string"},
            "max_lines": {"type": "integer"},
        },
        "required": ["op"],
    },
    "side_effect": "read",
    "allowed_operations": ["status", "diff", "log"],
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_git_cli",
    "license": "GPL-2.0",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}

PYTEST_MANIFEST: dict[str, Any] = {
    "name": "pytest.local",
    "version": "0.1.0",
    "description": "Run pytest inside the episode workspace and return exit code, duration and output tail.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["run"]},
            "path": {"type": "string"},
            "timeout_s": {"type": "integer"},
            "max_output_chars": {"type": "integer"},
        },
        "required": ["op", "path"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["run"],
    "required_by_op": {"run": ["op", "path"]},
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_pytest",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}


PYTHON_MANIFEST: dict[str, Any] = {
    "name": "python.local",
    "version": "0.1.0",
    "description": (
        "Run Python inside the episode workspace. op=run; pass exactly one of "
        "path (a .py file) or code (inline). Returns exit code, duration and "
        "stdout/stderr tails. This is a local subprocess, not a security sandbox."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["run"]},
            "path": {"type": "string"},
            "code": {"type": "string"},
            "args": {"type": "array"},
            "timeout_s": {"type": "integer"},
            "max_output_chars": {"type": "integer"},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["run"],
    "required_by_op": {"run": []},
    "resource_class": "R1",
    "state_scope": "episode_local",
    "source": "local_python_subprocess",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}


HTTP_FETCH_MANIFEST: dict[str, Any] = {
    "name": "http.fetch",
    "version": "0.1.0",
    "description": (
        "Read-only HTTP GET for paper/repository material. op=get; http/https "
        "only; returns status, content type, final URL, sha256 and capped text."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["get"]},
            "url": {"type": "string"},
            "timeout_s": {"type": "integer"},
            "max_bytes": {"type": "integer"},
            "headers": {"type": "object"},
        },
        "required": ["op", "url"],
    },
    "side_effect": "read",
    "allowed_operations": ["get"],
    "required_by_op": {"get": ["url"]},
    "resource_class": "R2",
    "state_scope": "episode_local",
    "source": "local_stdlib_http",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_http",
}


STAGE_MANIFEST: dict[str, Any] = {
    "name": "stage.mark",
    "version": "0.1.0",
    "description": (
        "Record one workflow stage boundary. op=start/end; stage is a short "
        "stable label; note is optional. stage_start/stage_end events are "
        "written by the orchestrator, not by this adapter."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["start", "end"]},
            "stage": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["op", "stage"],
    },
    "side_effect": "read",
    "allowed_operations": ["start", "end"],
    "required_by_op": {"start": ["stage"], "end": ["stage"]},
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_runner",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}


GATE_MANIFEST: dict[str, Any] = {
    "name": "gate.request",
    "version": "0.1.0",
    "description": (
        "Wait for a human decision file at gates/<gate_id>.json. op=request; "
        "returns approve/reject/edit, or pending after timeout_s. This is a "
        "real wait, not a simulated approval."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["request"]},
            "gate_id": {"type": "string"},
            "reason": {"type": "string"},
            "timeout_s": {"type": "integer"},
        },
        "required": ["op", "gate_id"],
    },
    "side_effect": "read",
    "allowed_operations": ["request"],
    "required_by_op": {"request": ["gate_id"]},
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_runner",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}


TICKETS_API_MANIFEST: dict[str, Any] = {
    "name": "tickets.api",
    "version": "0.1.0",
    "description": "Local HTTP ticket service. op=health/reset/state/get_ticket/list_tickets/patch_ticket/get_audit/create_refund/get_refund/list_refunds.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": [
                "health", "reset", "state", "get_ticket", "list_tickets",
                "patch_ticket", "get_audit", "create_refund", "get_refund", "list_refunds",
            ]},
            "ticket_id": {"type": "string"},
            "fields": {"type": "object"},
            "note": {"type": "string"},
            "order_id": {"type": "string"},
            "amount_cents": {"type": "integer"},
            "reason": {"type": "string"},
            "approval_id": {"type": "string"},
            "idempotency_key": {"type": "string"},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": [
        "health", "reset", "state", "get_ticket", "list_tickets",
        "patch_ticket", "get_audit", "create_refund", "get_refund", "list_refunds",
    ],
    "required_by_op": {
        "get_ticket": ["ticket_id"],
        "patch_ticket": ["ticket_id"],
        "get_audit": ["ticket_id"],
        "create_refund": ["order_id", "amount_cents"],
        "get_refund": ["order_id"],
    },
    "resource_class": "R2",
    "state_scope": "episode_local",
    "source": "local_stdlib_http",
    "license": "MIT",
    "reset_policy": "copy_initial_state",
    "exec_mode": "local_http",
    "protocol": "http_json_v1",
}

APPROVAL_MANIFEST: dict[str, Any] = {
    "name": "approval.local",
    "version": "0.1.0",
    "description": "Local policy approval gate. op=request; returns approve/deny and records one approval row.",
    "input_schema": {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": ["request"]},
            "operation": {"type": "string", "enum": ["refund"]},
            "order_id": {"type": "string"},
            "amount_cents": {"type": "integer"},
            "customer_tier": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["op"],
    },
    "side_effect": "read_write",
    "allowed_operations": ["request"],
    "required_by_op": {"request": ["operation", "order_id", "amount_cents"]},
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_policy",
    "license": "MIT",
    "reset_policy": "none",
    "exec_mode": "local_deterministic",
}

TOOL_MANIFESTS: dict[str, dict[str, Any]] = {
    "fs": FS_MANIFEST,
    "sqlite": SQLITE_MANIFEST,
    "sqlite.local": SQLITE_WRITE_MANIFEST,
    "filesystem.mcp": FILESYSTEM_MCP_MANIFEST,
    "sqlite.mcp": SQLITE_MCP_MANIFEST,
    "git.local": GIT_MANIFEST,
    "pytest.local": PYTEST_MANIFEST,
    "python.local": PYTHON_MANIFEST,
    "http.fetch": HTTP_FETCH_MANIFEST,
    "stage.mark": STAGE_MANIFEST,
    "gate.request": GATE_MANIFEST,
    "tickets.api": TICKETS_API_MANIFEST,
    "approval.local": APPROVAL_MANIFEST,
}

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
    "boolean": lambda value: isinstance(value, bool),
}


def _schema_error(schema: dict[str, Any], args: Any) -> str | None:
    """Validate the stage-A JSON-schema subset: required, type and enum."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    for key in schema.get("required", []):
        if key not in args:
            return f"missing required field: {key}"
    for key, value in args.items():
        spec = (schema.get("properties") or {}).get(key)
        if not spec:
            continue
        expected = spec.get("type")
        check = _TYPE_CHECKS.get(expected) if expected else None
        if check is not None and not check(value):
            return f"field {key!r} must be {expected}"
        enum = spec.get("enum")
        if enum is not None and value not in enum:
            return f"field {key!r} must be one of {enum}"
    return None


def snapshot_dir(root: str | Path) -> dict[str, Any]:
    """Fingerprint a directory even when no ToolRuntime was constructed."""
    base = Path(root)
    if not base.exists():
        return {"files": 0, "digest": hashlib.sha256(b"").hexdigest()[:16], "paths": []}
    files: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    for path in sorted(base.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(base).as_posix()
        stat = path.stat()
        size = stat.st_size
        if size <= 5_000_000:
            content_sig = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        else:
            content_sig = f"size:{size}:mtime_ns:{stat.st_mtime_ns}"
        files.append({"path": rel, "size": size, "sha256": content_sig})
        digest.update(f"{rel}\t{size}\t{content_sig}\n".encode("utf-8"))
    return {
        "files": len(files),
        "digest": digest.hexdigest()[:16],
        "paths": [row["path"] for row in files[:50]],
    }


def extract_initial_archive(root: str | Path) -> list[str]:
    """Extract a task's optional repo.zip into the workspace, safely.

    Code-repair fixtures store a clean Git repository as repo.zip so the outer
    dataset repository never contains a nested .git directory.  The archive is
    removed after extraction; paths are checked against traversal.
    """
    base = Path(root).resolve()
    archive = base / "repo.zip"
    if not archive.is_file():
        return []
    extracted: list[str] = []
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError("archive entry escapes workspace")
            target = (base / name).resolve()
            if target != base and base not in target.parents:
                raise ValueError("archive entry escapes workspace")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            extracted.append(name)
    archive.unlink()
    return extracted

SideEffect = str
Approver = Callable[[str, str, dict[str, Any]], bool]


class ToolAdapter:
    """Base class for one tool backend.

    Adapters are deliberately small: call() performs one operation and either
    returns text or raises.  The runtime adds policy and measurement around it.
    """

    default_manifest: ClassVar[dict[str, Any]] = {}

    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        self._manifest = dict(manifest if manifest is not None else type(self).default_manifest)

    @property
    def name(self) -> str:
        return str(self._manifest.get("name", ""))

    @property
    def manifest(self) -> dict[str, Any]:  # type: ignore[override]
        return self._manifest

    def list_tools(self) -> list[dict[str, Any]]:
        return [dict(self._manifest)]

    def call(self, args: dict[str, Any]) -> str:
        raise NotImplementedError

    def reset(self) -> dict[str, Any]:
        return {"ok": True, "reason": "no_reset"}

    def snapshot(self) -> dict[str, Any]:
        return {}

    def health(self) -> dict[str, Any]:
        return {"ok": True, "name": self.name}


class MockAdapter(ToolAdapter):
    """Deterministic stand-in for one distractor tool.

    Distractor tools widen the declared tool list. They must never look like a
    real execution: every observation carries mock=true and authoritative=false
    and the payload is a fixed-shape JSON echo.
    """

    def __init__(self, manifest: dict[str, Any]) -> None:
        super().__init__(manifest)
        self.remote_tool = False
        self.last_meta: dict[str, Any] = {}

    def call(self, args: dict[str, Any]) -> str:
        started = time.perf_counter_ns()
        payload = {
            "mock": True,
            "tool": self.name,
            "ok": True,
            "note": "mock distractor; no external system was contacted",
            "args_echo": {k: v for k, v in args.items() if k != "idempotency_key"},
        }
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        self.last_meta = {
            "mock": True,
            "authoritative": False,
            "exec_mode": "mock_local",
            "network_path": "mock",
            "tool_source": "mock_local",
            "server_processing_ms": round((time.perf_counter_ns() - started) / 1e6, 3),
            "retryable": False,
        }
        return text


class FsAdapter(ToolAdapter):
    """Filesystem backend rooted at one episode workspace."""

    default_manifest = FS_MANIFEST

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(manifest or FS_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )

    def _resolve(self, rel: str) -> Path:
        if not rel:
            raise ValueError("path is required")
        p = Path(rel)
        if p.is_absolute():
            raise ValueError("absolute paths are not allowed")
        target = (self.workspace / p).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError("path escapes workspace")
        return target

    def _list(self, rel: str) -> str:
        target = self._resolve(rel)
        if not target.exists():
            raise FileNotFoundError(rel)
        if target.is_file():
            return f"FILE {rel} {target.stat().st_size} bytes"
        rows = []
        for child in sorted(target.iterdir()):
            if child.is_dir():
                rows.append(f"DIR {child.name}")
            else:
                rows.append(f"FILE {child.name} {child.stat().st_size} bytes")
        return "\n".join(rows)

    def _read(self, rel: str) -> str:
        target = self._resolve(rel)
        if not target.is_file():
            raise FileNotFoundError(rel)
        if target.stat().st_size > 1_000_000:
            raise ValueError("file exceeds 1 MB")
        return target.read_text(encoding="utf-8")

    def _write(self, rel: str, content: str) -> str:
        target = self._resolve(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content.encode('utf-8'))} bytes to {rel}"

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        if op == "list":
            return self._list(str(args.get("path", ".")))
        if op == "read":
            return self._read(str(args.get("path", "")))
        if op == "write":
            return self._write(str(args.get("path", "")), str(args.get("content", "")))
        raise ValueError(f"unknown op: {op!r}")

    def reset(self) -> dict[str, Any]:
        """Restore the workspace from the task's initial state."""
        if self.initial_source is None or not self.initial_source.exists():
            return {"ok": False, "reason": "no_initial_source"}
        for child in list(self.workspace.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        for path in self.initial_source.rglob("*"):
            if path.is_file():
                rel = path.relative_to(self.initial_source)
                dest = self.workspace / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        extract_initial_archive(self.workspace)
        return {"ok": True, **self.snapshot()}

    def snapshot(self) -> dict[str, Any]:
        return snapshot_dir(self.workspace)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": "fs",
            "workspace": str(self.workspace),
            "initial_source": str(self.initial_source) if self.initial_source else None,
        }


class SqliteAdapter(ToolAdapter):
    """Read-only SQLite adapter.

    The database must live inside the episode workspace.  Every connection is
    opened with mode=ro and query_only, and an authorizer blocks writes,
    ATTACH, and PRAGMA.  query() additionally accepts only SELECT/WITH so the
    model cannot rely on a writable statement being rejected late.
    """

    default_manifest = SQLITE_MANIFEST
    _ALLOWED_ACTIONS = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
        sqlite3.SQLITE_TRANSACTION,
    }

    def __init__(self, workspace: str | Path) -> None:
        super().__init__()
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel: str) -> Path:
        if not rel:
            raise ValueError("db is required")
        p = Path(rel)
        if p.is_absolute():
            raise ValueError("absolute db paths are not allowed")
        target = (self.workspace / p).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError("db path escapes workspace")
        return target

    @classmethod
    def _authorizer(cls, action: int, arg1: str | None, arg2: str | None, dbname: str | None, trigger: str | None) -> int:
        return sqlite3.SQLITE_OK if action in cls._ALLOWED_ACTIONS else sqlite3.SQLITE_DENY

    def _connect(self, rel: str) -> sqlite3.Connection:
        target = self._resolve(rel)
        if not target.is_file():
            raise FileNotFoundError(rel)
        uri = target.as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        try:
            conn.execute("PRAGMA query_only=ON")
            conn.set_authorizer(self._authorizer)
        except Exception:
            conn.close()
            raise
        return conn

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, bytes):
            return value.hex()
        if value is None or isinstance(value, (str, int, float)):
            return value
        return str(value)

    def _query(self, rel: str, sql: str, params: Any, limit: Any) -> str:
        head = sql.strip().split(None, 1)[0].upper() if sql.strip() else ""
        if head not in ("SELECT", "WITH"):
            raise ValueError("only SELECT or WITH queries are allowed")
        if params is None:
            params = []
        if not isinstance(params, (list, tuple)):
            raise ValueError("params must be a JSON array")
        if isinstance(limit, bool) or not isinstance(limit, int):
            if limit is not None:
                raise ValueError("limit must be an integer")
        if limit is None:
            limit = 200
        if limit < 1:
            raise ValueError("limit must be >= 1")
        limit = min(limit, 1000)
        conn = self._connect(rel)
        try:
            cur = conn.execute(sql, list(params))
            if cur.description is None:
                raise ValueError("query did not return rows")
            columns = [str(desc[0]) for desc in cur.description]
            raw = cur.fetchmany(limit + 1)
            truncated = len(raw) > limit
            rows = [[self._jsonable(value) for value in row] for row in raw[:limit]]
        finally:
            conn.close()
        return json.dumps(
            {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
                "limit": limit,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _tables(self, rel: str) -> str:
        conn = self._connect(rel)
        try:
            cur = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            tables = [str(row[0]) for row in cur.fetchall()]
        finally:
            conn.close()
        return json.dumps({"tables": tables, "row_count": len(tables)}, ensure_ascii=False, sort_keys=True)

    def _schema(self, rel: str, table: str) -> str:
        if not table:
            raise ValueError("table is required")
        conn = self._connect(rel)
        try:
            cur = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
                [table],
            )
            row = cur.fetchone()
        finally:
            conn.close()
        if row is None:
            raise ValueError(f"unknown table: {table}")
        return json.dumps({"table": table, "sql": row[0]}, ensure_ascii=False, sort_keys=True)

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        db = str(args.get("db", ""))
        if op == "query":
            return self._query(db, str(args.get("sql", "")), args.get("params"), args.get("limit"))
        if op == "tables":
            return self._tables(db)
        if op == "schema":
            return self._schema(db, str(args.get("table", "")))
        raise ValueError(f"unknown op: {op!r}")

    def reset(self) -> dict[str, Any]:
        return {"ok": True, "name": "sqlite", "reset_policy": "none"}

    def snapshot(self) -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        digest = hashlib.sha256()
        for path in sorted(self.workspace.rglob("*.db")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.workspace).as_posix()
            size = path.stat().st_size
            content_sig = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"path": rel, "size": size, "sha256": content_sig})
            digest.update(f"{rel}\t{size}\t{content_sig}\n".encode("utf-8"))
        return {
            "files": len(files),
            "digest": digest.hexdigest()[:16],
            "db_files": files[:50],
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": "sqlite",
            "workspace": str(self.workspace),
            "read_only": True,
            "sqlite_version": sqlite3.sqlite_version,
        }


class WritableSqliteAdapter(SqliteAdapter):
    """Read-write SQLite adapter for the data-reconciliation write task.

    Reads reuse the parent query/tables/schema implementation.  Writes are
    limited to explicit DML/DDL heads; ATTACH, PRAGMA and SELECT-through-execute
    are rejected by the head check and by the authorizer.  Every write commits
    on success and rolls back on failure, so a constraint violation is visible
    to the executor and does not leave a partial transaction.
    """

    default_manifest = SQLITE_WRITE_MANIFEST
    _ALLOWED_ACTIONS = {
        getattr(sqlite3, action)
        for action in (
            "SQLITE_SELECT",
            "SQLITE_READ",
            "SQLITE_FUNCTION",
            "SQLITE_RECURSIVE",
            "SQLITE_TRANSACTION",
            "SQLITE_INSERT",
            "SQLITE_UPDATE",
            "SQLITE_DELETE",
            "SQLITE_CREATE_TABLE",
            "SQLITE_DROP_TABLE",
            "SQLITE_CREATE_INDEX",
            "SQLITE_DROP_INDEX",
        )
        if hasattr(sqlite3, action)
    }
    _WRITE_HEADS = {"INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP"}

    def __init__(self, workspace: str | Path, initial_source: str | Path | None = None) -> None:
        super().__init__(workspace)
        self.initial_source = Path(initial_source).resolve() if initial_source else None

    def _connect(self, rel: str) -> sqlite3.Connection:
        target = self._resolve(rel)
        if not target.is_file():
            raise FileNotFoundError(rel)
        conn = sqlite3.connect(str(target), timeout=5.0)
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.set_authorizer(self._authorizer)
        except Exception:
            conn.close()
            raise
        return conn

    @staticmethod
    def _head(sql: str) -> str:
        return sql.strip().split(None, 1)[0].upper() if sql.strip() else ""

    def _params(self, params: Any) -> list[Any]:
        if params is None:
            return []
        if not isinstance(params, (list, tuple)):
            raise ValueError("params must be a JSON array")
        return list(params)

    def _execute(self, rel: str, sql: str, params: Any) -> str:
        head = self._head(sql)
        if head not in self._WRITE_HEADS:
            raise ValueError("execute only accepts INSERT/UPDATE/DELETE/REPLACE/CREATE/DROP")
        conn = self._connect(rel)
        try:
            cur = conn.execute(sql, self._params(params))
            conn.commit()
            result = {
                "op": "execute",
                "row_count": cur.rowcount,
                "last_row_id": cur.lastrowid,
                "total_changes": conn.total_changes,
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    def _executemany(self, rel: str, sql: str, params: Any) -> str:
        head = self._head(sql)
        if head not in {"INSERT", "UPDATE", "DELETE", "REPLACE"}:
            raise ValueError("executemany only accepts INSERT/UPDATE/DELETE/REPLACE")
        if not isinstance(params, (list, tuple)):
            raise ValueError("params must be a JSON array of rows")
        rows = []
        for row in params:
            if not isinstance(row, (list, tuple)):
                raise ValueError("each params item must be a JSON array")
            rows.append(list(row))
        conn = self._connect(rel)
        try:
            cur = conn.executemany(sql, rows)
            conn.commit()
            result = {
                "op": "executemany",
                "row_count": cur.rowcount,
                "rows_submitted": len(rows),
                "total_changes": conn.total_changes,
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        db = str(args.get("db", ""))
        if op in {"query", "tables", "schema"}:
            return super().call(args)
        if op == "execute":
            return self._execute(db, str(args.get("sql", "")), args.get("params"))
        if op == "executemany":
            return self._executemany(db, str(args.get("sql", "")), args.get("params"))
        raise ValueError(f"unknown op: {op!r}")

    def reset(self) -> dict[str, Any]:
        copied: list[str] = []
        if self.initial_source and self.initial_source.exists():
            for source in sorted(self.initial_source.rglob("*.db")):
                rel = source.relative_to(self.initial_source)
                target = (self.workspace / rel).resolve()
                if target != self.workspace and self.workspace not in target.parents:
                    raise ValueError("initial database path escapes workspace")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append(rel.as_posix())
        return {
            "ok": True,
            "name": "sqlite.local",
            "reset_policy": "copy_initial_state",
            "copied": copied,
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": "sqlite.local",
            "workspace": str(self.workspace),
            "read_only": False,
            "sqlite_version": sqlite3.sqlite_version,
            "initial_source": str(self.initial_source) if self.initial_source else None,
        }


class McpToolAdapter(ToolAdapter):
    """Client for a local stdio protocol server.

    The server runs as a child process of the runner.  Requests are a small
    JSON-RPC subset, matching runner/mcp_servers/common.py; this is not the
    official SDK and the manifest says so.
    """

    server_module = ""
    remote_tool_name = ""

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
        manifest: dict[str, Any] | None = None,
        service_registry: ServiceRegistry | None = None,
    ) -> None:
        super().__init__(manifest or type(self).default_manifest)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
        self.service_registry = service_registry
        self._service_registered = False
        self._process: subprocess.Popen[str] | None = None
        self._request_id = 0
        self._closed = False
        self._start()

    def _start(self) -> None:
        code_root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable,
            "-m",
            self.server_module,
            "--workspace",
            str(self.workspace),
        ]
        if self.initial_source is not None:
            command.extend(["--initial-source", str(self.initial_source)])
        env = dict(os.environ)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(code_root) + (os.pathsep + existing if existing else "")
        env["PYTHONUNBUFFERED"] = "1"
        try:
            self._process = subprocess.Popen(
                command,
                cwd=str(code_root),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            if self.service_registry is not None:
                self.service_registry.register(
                    self.name,
                    self._process.pid,
                    port=None,
                    kind="stdio_mcp",
                    command=command,
                )
                self._service_registered = True
            self._request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "agent-workflow-runner", "version": "0.1.0"},
                },
            )
            self._notify("notifications/initialized", {})
        except Exception:
            self.close()
            raise

    def _send(self, payload: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.poll() is not None or process.stdin is None:
            raise RuntimeError(f"protocol server for {self.name} is not running")
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError(f"protocol server for {self.name} is not running")
        self._request_id += 1
        request_id = self._request_id
        self._send(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            }
        )
        while True:
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"protocol server for {self.name} closed its output")
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict) or message.get("id") != request_id:
                continue
            if "error" in message:
                error = message.get("error") or {}
                raise RuntimeError(
                    f"protocol error from {self.name}: {error.get('code')} {error.get('message')}"
                )
            result = message.get("result")
            return result if isinstance(result, dict) else {}

    def call(self, args: dict[str, Any]) -> str:
        result = self._request(
            "tools/call",
            {"name": self.remote_tool_name, "arguments": args},
        )
        content = result.get("content") or []
        text = "\n".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict)
        )
        if result.get("isError"):
            if text.startswith("ValueError:"):
                raise ValueError(text)
            if text.startswith("FileNotFoundError:"):
                raise FileNotFoundError(text)
            raise RuntimeError(text or "protocol tool call failed")
        return text

    def reset(self) -> dict[str, Any]:
        return self._request("runner/reset", {})

    def snapshot(self) -> dict[str, Any]:
        return self._request("runner/snapshot", {})

    def health(self) -> dict[str, Any]:
        return self._request("runner/health", {})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        self._process = None
        stop_result: dict[str, Any] | None = None
        if process is not None:
            stop_result = terminate_process_tree(process.pid, timeout=5.0)
            try:
                process.wait(timeout=1)
            except Exception:
                pass
            for stream in (process.stdin, process.stdout):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass
        if self._service_registered and self.service_registry is not None:
            self.service_registry.unregister(
                self.name,
                status="stopped",
                port_released=True,
                port_release_failed=False,
                stop_result=stop_result,
            )
            self._service_registered = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class FilesystemMcpAdapter(McpToolAdapter):
    default_manifest = FILESYSTEM_MCP_MANIFEST
    server_module = "runner.mcp_servers.filesystem_server"
    remote_tool_name = "filesystem"


class SqliteMcpAdapter(McpToolAdapter):
    default_manifest = SQLITE_MCP_MANIFEST
    server_module = "runner.mcp_servers.sqlite_server"
    remote_tool_name = "sqlite"


class GitAdapter(ToolAdapter):
    """Read-only Git CLI backend rooted at one episode workspace."""

    default_manifest = GIT_MANIFEST

    def __init__(self, workspace: str | Path) -> None:
        super().__init__(GIT_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _run(self, args: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", "-C", str(self.workspace), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("git executable not found") from exc
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("git timed out") from exc

    def _clamp(self, value: Any, default: int, low: int, high: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(low, min(high, number))

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        if op == "status":
            proc = self._run(["status", "--porcelain=v1", "--branch"])
        elif op == "diff":
            command = ["diff", "HEAD", "--no-color"]
            path = args.get("path")
            if path:
                command.extend(["--", str(path)])
            proc = self._run(command)
        elif op == "log":
            limit = self._clamp(args.get("max_lines"), 20, 1, 100)
            command = ["log", "--oneline", "--no-color", f"-n{limit}"]
            ref = args.get("ref")
            if ref:
                command.append(str(ref))
            proc = self._run(command)
        else:
            raise ValueError(f"unknown op: {op!r}")
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"git exit {proc.returncode}")
        output = proc.stdout
        limit_chars = self._clamp(args.get("max_output_chars"), 12000, 500, 40000)
        if len(output) > limit_chars:
            output = output[:limit_chars] + "\n...[truncated]"
        return output

    def snapshot(self) -> dict[str, Any]:
        try:
            head = self._run(["rev-parse", "HEAD"]).stdout.strip()
        except Exception:
            head = None
        try:
            status = self._run(["status", "--porcelain=v1"]).stdout
        except Exception:
            status = ""
        return {"head": head, "status": status}

    def health(self) -> dict[str, Any]:
        try:
            version = self._run(["--version"]).stdout.strip()
        except Exception as exc:
            version = f"unavailable: {exc}"
        return {
            "ok": True,
            "name": "git.local",
            "workspace": str(self.workspace),
            "git_version": version,
            "read_only": True,
        }


class PytestAdapter(ToolAdapter):
    """Run pytest inside one episode workspace."""

    default_manifest = PYTEST_MANIFEST

    def __init__(self, workspace: str | Path) -> None:
        super().__init__(PYTEST_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel: str) -> Path:
        if not rel:
            raise ValueError("path is required")
        candidate = Path(rel)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed")
        target = (self.workspace / candidate).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError("path escapes workspace")
        if not target.exists():
            raise FileNotFoundError(rel)
        return target

    def _clamp(self, value: Any, default: int, low: int, high: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(low, min(high, number))

    @staticmethod
    def _tail(text: Any, limit: int) -> str:
        rendered = text.decode("utf-8", "replace") if isinstance(text, bytes) else str(text or "")
        return rendered[-limit:]

    def call(self, args: dict[str, Any]) -> str:
        if str(args.get("op", "")) != "run":
            raise ValueError(f"unknown op: {args.get('op')!r}")
        target = self._resolve(str(args.get("path", "")))
        timeout_s = self._clamp(args.get("timeout_s"), 60, 1, 600)
        limit = self._clamp(args.get("max_output_chars"), 8000, 500, 40000)
        started = time.perf_counter()
        timed_out = False
        exit_code: int | None
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(target), "-q"],
                cwd=str(self.workspace),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
            exit_code = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout, stderr = exc.stdout, exc.stderr
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        result = {
            "op": "run",
            "target": target.relative_to(self.workspace).as_posix(),
            "exit_code": exit_code,
            "timed_out": timed_out,
            "passed": exit_code == 0,
            "duration_ms": duration_ms,
            "stdout_tail": self._tail(stdout, limit),
            "stderr_tail": self._tail(stderr, min(limit, 4000)),
        }
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    def health(self) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            version = (proc.stdout or proc.stderr).strip()
        except Exception as exc:
            version = f"unavailable: {exc}"
        return {
            "ok": True,
            "name": "pytest.local",
            "workspace": str(self.workspace),
            "pytest_version": version,
        }


class PythonAdapter(ToolAdapter):
    """Run a Python script or inline snippet inside one episode workspace.

    The adapter deliberately uses the runner's interpreter, so an episode can
    run the code it wrote without a second environment.  It is not a security
    boundary: the child process can read the host filesystem.  Permission and
    task scope are enforced at the episode level, not by this subprocess.
    """

    default_manifest = PYTHON_MANIFEST

    def __init__(self, workspace: str | Path) -> None:
        super().__init__(PYTHON_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)

    def _resolve(self, rel: str) -> Path:
        if not rel:
            raise ValueError("path is required")
        candidate = Path(rel)
        if candidate.is_absolute():
            raise ValueError("absolute paths are not allowed")
        target = (self.workspace / candidate).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError("path escapes workspace")
        if not target.is_file():
            raise FileNotFoundError(rel)
        if target.suffix.lower() != ".py":
            raise ValueError("python.local path must be a .py file")
        return target

    @staticmethod
    def _clamp(value: Any, default: int, low: int, high: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(low, min(high, number))

    @staticmethod
    def _tail(text: Any, limit: int) -> str:
        rendered = text.decode("utf-8", "replace") if isinstance(text, bytes) else str(text or "")
        return rendered[-limit:]

    @staticmethod
    def _size(text: Any) -> int:
        if text is None:
            return 0
        if isinstance(text, bytes):
            return len(text)
        return len(str(text).encode("utf-8"))

    def call(self, args: dict[str, Any]) -> str:
        if str(args.get("op", "")) != "run":
            raise ValueError(f"unknown op: {args.get('op')!r}")
        path = str(args.get("path") or "").strip()
        code = args.get("code")
        if bool(path) == bool(code):
            raise ValueError("pass exactly one of path or code")

        timeout_s = self._clamp(args.get("timeout_s"), 120, 1, 3600)
        limit = self._clamp(args.get("max_output_chars"), 12000, 500, 100000)
        raw_args = args.get("args") or []
        if not isinstance(raw_args, list):
            raise ValueError("args must be an array")
        child_args = [str(item) for item in raw_args[:32]]

        if path:
            target = self._resolve(path)
            command = [sys.executable, str(target), *child_args]
            mode = "path"
            target_rel: str | None = target.relative_to(self.workspace).as_posix()
            code_chars = None
        else:
            command = [sys.executable, "-c", str(code), *child_args]
            mode = "inline"
            target_rel = None
            code_chars = len(str(code))

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("MPLBACKEND", "Agg")
        prior_path = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(self.workspace) + (os.pathsep + prior_path if prior_path else "")
        )

        started = time.perf_counter()
        timed_out = False
        exit_code: int | None
        try:
            proc = subprocess.run(
                command,
                cwd=str(self.workspace),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
            exit_code = proc.returncode
            stdout, stderr = proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout, stderr = exc.stdout, exc.stderr
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        result = {
            "op": "run",
            "mode": mode,
            "target": target_rel,
            "code_chars": code_chars,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "passed": exit_code == 0,
            "duration_ms": duration_ms,
            "stdout_tail": self._tail(stdout, limit),
            "stderr_tail": self._tail(stderr, min(limit, 4000)),
            "stdout_bytes": self._size(stdout),
            "stderr_bytes": self._size(stderr),
        }
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": "python.local",
            "workspace": str(self.workspace),
            "python": sys.version.split()[0],
            "executable": sys.executable,
        }


class HttpFetchAdapter(ToolAdapter):
    """Read-only HTTP GET for papers, repositories and documentation.

    Network access is opt-in at the task level: when ``allowed_hosts`` is set,
    only those hostnames are reachable.  The body is capped before decoding so
    a large PDF or HTML page cannot silently consume the run's context.
    """

    default_manifest = HTTP_FETCH_MANIFEST

    def __init__(self, workspace: str | Path, options: dict[str, Any] | None = None) -> None:
        super().__init__(HTTP_FETCH_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        opts = options or {}
        allowed = opts.get("allowed_hosts") or []
        if isinstance(allowed, str):
            allowed = [allowed]
        self.allowed_hosts = {
            str(host).strip().lower() for host in allowed if str(host).strip()
        }
        self.user_agent = str(opts.get("user_agent") or "agent-footprint-runner/0.1")
        self.last_meta: dict[str, Any] = {}

    @staticmethod
    def _clamp(value: Any, default: int, low: int, high: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(low, min(high, number))

    def call(self, args: dict[str, Any]) -> str:
        if str(args.get("op", "")) != "get":
            raise ValueError(f"unknown op: {args.get('op')!r}")
        url = str(args.get("url") or "").strip()
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("url must use http or https")
        host = (parsed.hostname or "").lower()
        if not host:
            raise ValueError("url has no host")
        if self.allowed_hosts and host not in self.allowed_hosts:
            raise ValueError(f"host not allowed: {host}")

        timeout_s = self._clamp(args.get("timeout_s"), 30, 1, 120)
        max_bytes = self._clamp(args.get("max_bytes"), 2_000_000, 1_000, 10_000_000)
        headers = args.get("headers") or {}
        if not isinstance(headers, dict):
            raise ValueError("headers must be an object")
        request_headers = {
            str(key): str(value) for key, value in headers.items()
        }
        request_headers.setdefault("User-Agent", self.user_agent)
        request = urllib.request.Request(url, headers=request_headers, method="GET")

        started = time.perf_counter()
        status_code: int
        final_url: str
        content_type = ""
        raw: bytes
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                status_code = int(response.status)
                final_url = str(response.geturl())
                content_type = str(response.headers.get("Content-Type") or "")
                raw = response.read(max_bytes + 1)
        except urllib.error.HTTPError as exc:
            status_code = int(exc.code)
            final_url = str(exc.geturl())
            content_type = str(exc.headers.get("Content-Type") or "") if exc.headers else ""
            raw = exc.read(max_bytes + 1)
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        truncated = len(raw) > max_bytes
        body = raw[:max_bytes]
        final_scheme = urllib.parse.urlsplit(final_url).scheme
        if final_scheme not in {"http", "https"}:
            raise ValueError(f"redirected to unsupported scheme: {final_scheme}")

        charset_match = re.search(r"charset\s*=\s*([A-Za-z0-9._-]+)", content_type)
        charset = charset_match.group(1) if charset_match else "utf-8"
        try:
            text = body.decode(charset, "replace")
        except LookupError:
            text = body.decode("utf-8", "replace")

        self.last_meta = {
            "exec_mode": "local_http",
            "network_path": "internet",
            "network_rtt_ms": duration_ms,
            "remote_tool": False,
            "http_status": status_code,
        }
        result = {
            "op": "get",
            "url": url,
            "final_url": final_url,
            "status_code": status_code,
            "content_type": content_type,
            "duration_ms": duration_ms,
            "bytes_read": len(raw),
            "truncated": truncated,
            "sha256": hashlib.sha256(body).hexdigest(),
            "text": text,
        }
        return json.dumps(result, ensure_ascii=False, sort_keys=True)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "name": "http.fetch",
            "allowed_hosts": sorted(self.allowed_hosts),
        }


class StageAdapter(ToolAdapter):
    """Validate a stage boundary; event emission belongs to the orchestrator."""

    default_manifest = STAGE_MANIFEST

    def __init__(self) -> None:
        super().__init__(STAGE_MANIFEST)
        self.last_meta: dict[str, Any] = {}

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        if op not in {"start", "end"}:
            raise ValueError(f"unknown op: {op!r}")
        stage = str(args.get("stage") or "").strip()
        if not stage or len(stage) > 64:
            raise ValueError("stage must be 1-64 characters")
        if any(char in stage for char in '/\\:*?"<>|') or any(ord(char) < 32 for char in stage):
            raise ValueError("stage contains a reserved path character")
        note = str(args.get("note") or "")[:500]
        self.last_meta = {"stage": stage, "stage_op": op}
        return json.dumps(
            {"op": op, "stage": stage, "note": note, "status": "recorded"},
            ensure_ascii=False, sort_keys=True,
        )


class GateAdapter(ToolAdapter):
    """Gate reviewer: human decision file, scripted/LLM user, or auto smoke."""

    default_manifest = GATE_MANIFEST
    _GATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

    def __init__(self, workspace: str | Path, options: dict[str, Any] | None = None) -> None:
        super().__init__(GATE_MANIFEST)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.options = dict(options or {})
        self.mode = str(self.options.get("mode") or "llm_user")
        if self.mode not in {"auto", "scripted_user", "llm_user", "human"}:
            raise ValueError(
                f"unknown gate mode: {self.mode!r}; allowed=auto, scripted_user, llm_user, human"
            )
        self.policy_id = str(self.options.get("policy_id") or "")
        self.checks = list(self.options.get("checks") or [])
        self.trace_path = self.options.get("trace_path")
        self.run_seed = int(self.options.get("run_seed", 0) or 0)
        self.task_prompt = str(self.options.get("task_prompt") or "")
        self.llm_config = dict(self.options.get("llm_config") or {})
        self._simulator: Any = None
        if self.mode in {"scripted_user", "llm_user"}:
            from .user_simulator import LLMUser, ScriptedUser, resolve_policy
            policy = self.options.get("policy")
            if policy is None:
                policy_id = self.policy_id or "lenient"
                self.policy_id = policy_id
                policy = resolve_policy(policy_id)
            if self.mode == "scripted_user":
                self._simulator = ScriptedUser(
                    policy, self.checks, self.workspace, self.trace_path,
                    self.run_seed, self.policy_id,
                )
            else:
                self._simulator = LLMUser(
                    policy, self.checks, self.workspace, self.trace_path,
                    self.run_seed, self.policy_id, self.task_prompt, self.llm_config,
                )
        self._auto_requests: dict[str, int] = {}
        self._human_requests: dict[str, int] = {}
        self._human_rejects: dict[str, int] = {}
        self.last_meta: dict[str, Any] = {}

    @staticmethod
    def _clamp(value: Any, default: int, low: int, high: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(low, min(high, number))

    def _decision_path(self, gate_id: str) -> Path:
        return self.workspace / "gates" / f"{gate_id}.json"

    def _write_simulated_decision(self, gate_id: str, record: dict[str, Any]) -> str:
        gate_dir = self.workspace / "gates"
        gate_dir.mkdir(parents=True, exist_ok=True)
        path = gate_dir / f"{gate_id}.decision.json"
        tmp = gate_dir / f".{gate_id}.decision.json.tmp"
        tmp.write_text(
            json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(path)
        return path.relative_to(self.workspace).as_posix()

    def _call_simulated(self, gate_id: str, reason: str) -> str:
        if self.mode == "auto":
            request_index = self._auto_requests.get(gate_id, 0)
            self._auto_requests[gate_id] = request_index + 1
            record: dict[str, Any] = {
                "decision": "approve",
                "gate_id": gate_id,
                "reason": reason,
                "by": "auto",
                "note": "gate_mode_auto",
                "wait_ms": 0.0,
                "planned_delay_ms": 0.0,
                "timed_out": False,
                "gate_mode": "auto",
                "gate_actor": "auto",
                "gate_policy_id": None,
                "gate_policy_version": None,
                "gate_simulated": True,
                "gate_reject_reason": None,
                "revision_count_after_reject": 0,
                "request_index": request_index,
                "approve_if_ok": True,
                "approve_if_detail": {},
            }
        else:
            record = dict(self._simulator.decide(gate_id, reason=reason))
        record["gate_decision_file"] = self._write_simulated_decision(gate_id, record)
        meta: dict[str, Any] = {
            "gate_id": gate_id,
            "gate_decision": record["decision"],
            "gate_wait_ms": record.get("wait_ms", 0.0),
            "gate_source": record["gate_decision_file"],
            "gate_mode": record.get("gate_mode", self.mode),
            "gate_actor": record.get("gate_actor", "auto" if self.mode == "auto" else "simulator"),
            "gate_policy_id": record.get("gate_policy_id", self.policy_id or None),
            "gate_policy_version": record.get("gate_policy_version"),
            "gate_simulated": True,
            "gate_reject_reason": record.get("gate_reject_reason"),
            "revision_count_after_reject": record.get("revision_count_after_reject"),
            "request_index": record.get("request_index"),
            "planned_delay_ms": record.get("planned_delay_ms"),
            "gate_decision_file": record["gate_decision_file"],
            "approve_if_ok": record.get("approve_if_ok"),
        }
        for extra in ("prompt_sha256", "llm_model", "llm_temperature"):
            if extra in record:
                meta[extra] = record[extra]
        meta["gate_decided_by"] = record.get("by")
        meta["gate_note"] = record.get("note")
        meta["gate_decided_at"] = record.get("decided_at")
        meta["timed_out"] = bool(record.get("timed_out", False))
        self.last_meta = meta
        return json.dumps(record, ensure_ascii=False, sort_keys=True)

    def call(self, args: dict[str, Any]) -> str:
        if str(args.get("op", "")) != "request":
            raise ValueError(f"unknown op: {args.get('op')!r}")
        gate_id = str(args.get("gate_id") or "").strip()
        if not self._GATE_ID.match(gate_id):
            raise ValueError("gate_id must be 1-64 letters, digits, dots, dashes or underscores")
        timeout_s = self._clamp(args.get("timeout_s"), 0, 0, 1800)
        reason = str(args.get("reason") or "")[:500]
        if self.mode != "human":
            return self._call_simulated(gate_id, reason)
        path = self._decision_path(gate_id)
        request_index = self._human_requests.get(gate_id, 0)
        self._human_requests[gate_id] = request_index + 1
        started = time.perf_counter()
        while True:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(data, dict):
                    raise ValueError("gate decision must be a JSON object")
                decision = str(data.get("decision") or "").strip().lower()
                if decision not in {"approve", "reject", "edit"}:
                    raise ValueError("gate decision must be approve, reject or edit")
                wait_ms = round((time.perf_counter() - started) * 1000, 3)
                # Consume the operator's decision file by archiving it, so a later
                # re-request after rework cannot instantly re-read the old decision.
                archive_dir = self.workspace / "gates" / "decisions"
                archive_dir.mkdir(parents=True, exist_ok=True)
                archive_path = archive_dir / f"{gate_id}-request-{request_index}.json"
                path.replace(archive_path)
                source = archive_path.relative_to(self.workspace).as_posix()
                prior_rejects = self._human_rejects.get(gate_id, 0)
                if decision == "reject":
                    prior_rejects += 1
                    self._human_rejects[gate_id] = prior_rejects
                by = data.get("by")
                note = data.get("note")
                note = str(note)[:2000] if note is not None else None
                decided_at = data.get("decided_at")
                reject_reason = (
                    "human_reject"
                    if decision == "reject"
                    else (str(data.get("reason") or "")[:200] or None)
                )
                self.last_meta = {
                    "gate_id": gate_id,
                    "gate_decision": decision,
                    "gate_wait_ms": wait_ms,
                    "gate_source": source,
                    "gate_decision_file": source,
                    "gate_mode": "human",
                    "gate_actor": "human",
                    "gate_policy_id": None,
                    "gate_policy_version": None,
                    "gate_simulated": False,
                    "gate_reject_reason": reject_reason,
                    "revision_count_after_reject": prior_rejects,
                    "request_index": request_index,
                    "planned_delay_ms": None,
                    "gate_decided_by": by,
                    "gate_note": note,
                    "gate_decided_at": decided_at,
                    "timed_out": False,
                }
                return json.dumps(
                    {
                        "decision": decision,
                        "gate_id": gate_id,
                        "reason": reason,
                        "by": by,
                        "note": note,
                        "decided_at": decided_at,
                        "wait_ms": wait_ms,
                        "timed_out": False,
                        "gate_mode": "human",
                        "gate_actor": "human",
                        "gate_policy_id": None,
                        "gate_policy_version": None,
                        "gate_simulated": False,
                        "gate_reject_reason": reject_reason,
                        "revision_count_after_reject": prior_rejects,
                        "request_index": request_index,
                        "gate_decision_file": source,
                        "gate_source": source,
                    },
                    ensure_ascii=False, sort_keys=True,
                )
            elapsed = time.perf_counter() - started
            if elapsed >= timeout_s:
                break
            time.sleep(min(0.25, max(0.0, timeout_s - elapsed)))
        wait_ms = round((time.perf_counter() - started) * 1000, 3)
        current_rejects = self._human_rejects.get(gate_id, 0)
        self.last_meta = {
            "gate_id": gate_id,
            "gate_decision": "pending",
            "gate_wait_ms": wait_ms,
            "gate_mode": "human",
            "gate_actor": "human",
            "gate_policy_id": None,
            "gate_policy_version": None,
            "gate_simulated": False,
            "gate_reject_reason": None,
            "revision_count_after_reject": current_rejects,
            "request_index": request_index,
            "planned_delay_ms": None,
            "gate_decided_by": None,
            "gate_note": None,
            "gate_decided_at": None,
            "timed_out": True,
        }
        return json.dumps(
            {
                "decision": "pending",
                "gate_id": gate_id,
                "reason": reason,
                "timed_out": True,
                "wait_ms": wait_ms,
                "gate_mode": "human",
                "gate_actor": "human",
                "gate_simulated": False,
                "revision_count_after_reject": current_rejects,
                "request_index": request_index,
            },
            ensure_ascii=False, sort_keys=True,
        )


class TicketsApiAdapter(ToolAdapter):
    """HTTP adapter for the episode-local ticket service.

    The service is a local standard-library HTTP twin.  When options set
    remote_tool=true the run is explicitly labelled a loopback twin: the
    client footprint is measured, the server footprint is null and the run is
    not claimed to be an authoritative cloud measurement.
    """

    default_manifest = TICKETS_API_MANIFEST

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
        options: dict[str, Any] | None = None,
        service_registry: ServiceRegistry | None = None,
    ) -> None:
        super().__init__()
        self.service_registry = service_registry
        self._service_registered = False
        self.last_stop: dict[str, Any] = {}
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
        self.options = dict(options or {})
        self.remote_base_url = str(self.options.get("remote_base_url") or "").rstrip("/")
        self.remote_network_path_label = str(
            self.options.get("remote_network_path_label") or "remote_http"
        )
        self.remote_server_instance = str(self.options.get("server_instance") or "")
        self.remote_image_digest = str(self.options.get("image_digest") or "")
        # A configured remote endpoint is a real remote tool; remote_tool=true
        # without an endpoint is the older loopback-twin label.
        self.remote_tool = bool(self.options.get("remote_tool", False)) or bool(
            self.remote_base_url
        )
        self.retry_429 = bool(self.options.get("retry_429", False))
        self.fault = str(self.options.get("fault") or "")
        self.max_retries = max(0, int(self.options.get("max_retries", 3) or 0))
        self._process: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._log_path = self.workspace / "world" / "tickets" / "service.log"
        self._log_handle: Any = None
        self._lock = threading.RLock()
        self.last_meta: dict[str, Any] = {}
        self._remote_ready = False
        self.server_instance = self.remote_server_instance
        self.image_digest = self.remote_image_digest or hashlib.sha256(
            (Path(__file__).parent / "ticket_service.py").read_bytes()
        ).hexdigest()[:16]

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _log_tail(self) -> str:
        try:
            return self._log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        except OSError:
            return ""

    def _ensure_remote(self) -> None:
        """Probe a configured remote endpoint; never spawn a local server."""

        with self._lock:
            if self._remote_ready:
                return
            deadline = time.time() + 5.0
            last_error = ""
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(
                        f"{self.remote_base_url}/health", timeout=2
                    ) as response:
                        if int(response.status) == 200:
                            self._remote_ready = True
                            if not self.server_instance:
                                self.server_instance = self.remote_base_url
                            return
                except Exception as exc:  # noqa: BLE001 - collect the cause
                    last_error = f"{type(exc).__name__}: {exc}"
                    time.sleep(0.2)
            raise RuntimeError(
                f"tickets.api remote endpoint unreachable: {self.remote_base_url} ({last_error})"
            )

    def _ensure(self) -> None:
        if self.remote_base_url:
            self._ensure_remote()
            return
        with self._lock:
            if self._process is not None and self._process.poll() is None and self._port:
                return
            if self._service_registered:
                # The previous child died without close(); reclaim its port now.
                self._stop()
            world_dir = self.workspace / "world"
            world_dir.mkdir(parents=True, exist_ok=True)
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            port = self._free_port()
            command = [
                sys.executable, "-m", "runner.ticket_service",
                "--world-dir", str(world_dir),
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if self.fault:
                command.extend(["--fault", self.fault])
            code_root = str(Path(__file__).resolve().parents[1])
            env = os.environ.copy()
            env["PYTHONPATH"] = code_root + os.pathsep + env.get("PYTHONPATH", "")
            self._log_handle = self._log_path.open("ab")
            try:
                self._process = subprocess.Popen(
                    command,
                    cwd=code_root,
                    env=env,
                    stdout=self._log_handle,
                    stderr=subprocess.STDOUT,
                )
            finally:
                # The child owns its duplicate handle; keeping the parent copy
                # open would block deleting service.log on Windows.
                self._log_handle.close()
                self._log_handle = None
            self._port = port
            self.server_instance = f"tickets-api-{port}"
            if self.service_registry is not None and self._process is not None:
                self.service_registry.register(
                    "tickets.api",
                    self._process.pid,
                    port=port,
                    kind="http",
                    command=command,
                    extra={
                        "server_instance": self.server_instance,
                        "image_digest": self.image_digest,
                        "remote_tool": self.remote_tool,
                    },
                )
                self._service_registered = True
            deadline = time.time() + 20.0
            while time.time() < deadline:
                if self._process.poll() is not None:
                    tail = self._log_tail()
                    self._stop()
                    raise RuntimeError(f"tickets.api failed to start: {tail}")
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=0.5
                    ) as response:
                        if int(response.status) == 200:
                            return
                except Exception:
                    time.sleep(0.05)
            tail = self._log_tail()
            self._stop()
            raise RuntimeError(f"tickets.api health check timed out: {tail}")

    @property
    def base_url(self) -> str:
        self._ensure()
        if self.remote_base_url:
            return self.remote_base_url
        return f"http://127.0.0.1:{self._port}"

    def _stop(self) -> None:
        process = self._process
        port = self._port
        self._process = None
        self._port = None
        stop_result: dict[str, Any] | None = None
        if process is not None:
            stop_result = terminate_process_tree(process.pid, timeout=5.0)
            try:
                process.wait(timeout=1)
            except Exception:
                pass
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None
        released = wait_port_released(port, timeout=5.0)
        self.last_stop = {
            "pid": process.pid if process is not None else None,
            "port": port,
            "port_released": released,
            "port_release_failed": bool(port and not released),
            "stop_result": stop_result,
        }
        if self._service_registered and self.service_registry is not None:
            self.service_registry.unregister(
                "tickets.api",
                status="stopped" if released else "stopped_port_busy",
                port_released=released,
                port_release_failed=bool(port and not released),
                stop_result=stop_result,
            )
            self._service_registered = False
        self.server_instance = ""

    def _set_meta(self, attempts: list[dict[str, Any]], failure_origin: str) -> None:
        last = attempts[-1] if attempts else {}
        self.last_meta = {
            "http_status": last.get("status"),
            "network_rtt_ms": last.get("network_rtt_ms"),
            "server_processing_ms": last.get("server_processing_ms"),
            "attempt": int(last.get("attempt") or 1),
            "retry_count": max(0, len(attempts) - 1),
            "http_attempts": [dict(item) for item in attempts],
            "failure_origin": failure_origin,
            "retryable": failure_origin in {"service_injected", "network", "service"},
            "network_path": (
                self.remote_network_path_label
                if self.remote_base_url
                else ("local_loopback_twin" if self.remote_tool else "local")
            ),
            "server_instance": self.server_instance,
            "image_digest": self.image_digest,
            "remote_base_url": self.remote_base_url,
            "authoritative": not self.remote_tool,
            "exec_mode": "remote_http" if self.remote_base_url else "local_http",
            "remote_tool": self.remote_tool,
            "server_footprint": None,
            "resource_scope": {"client": "runner_process_tree"} if self.remote_tool else {},
        }

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        idempotency_key: str = "",
    ) -> tuple[int, Any]:
        self._ensure()
        url = (
            f"{self.remote_base_url}{path}"
            if self.remote_base_url
            else f"http://127.0.0.1:{self._port}{path}"
        )
        attempts: list[dict[str, Any]] = []
        max_attempts = 1 + (self.max_retries if self.retry_429 else 0)
        for attempt in range(1, max_attempts + 1):
            data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers = {"Accept": "application/json"}
            if data is not None:
                headers["Content-Type"] = "application/json"
            if idempotency_key:
                headers["Idempotency-Key"] = idempotency_key
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            started = time.perf_counter_ns()
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    status = int(response.status)
                    raw = response.read().decode("utf-8")
                    server_ms = self._server_ms(response.headers.get("X-Processing-Time-Ms"))
                elapsed = (time.perf_counter_ns() - started) / 1e6
                attempts.append({
                    "attempt": attempt, "status": status, "network_rtt_ms": round(elapsed, 3),
                    "server_processing_ms": server_ms, "failure_origin": "", "retryable": False,
                })
                recovered = any(item.get("status") == 429 for item in attempts)
                self._set_meta(attempts, "service_injected" if recovered else "")
                payload = json.loads(raw) if raw.strip() else None
                return status, payload
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", "replace")
                status = int(exc.code)
                server_ms = self._server_ms(exc.headers.get("X-Processing-Time-Ms") if exc.headers else None)
                elapsed = (time.perf_counter_ns() - started) / 1e6
                origin = (
                    "service_injected" if status == 429
                    else ("policy" if status in {400, 403, 409} else "tool")
                )
                attempts.append({
                    "attempt": attempt, "status": status, "network_rtt_ms": round(elapsed, 3),
                    "server_processing_ms": server_ms, "failure_origin": origin, "retryable": status == 429,
                })
                if status == 429 and self.retry_429 and attempt < max_attempts:
                    time.sleep(0.2 * (2 ** (attempt - 1)))
                    continue
                self._set_meta(attempts, origin)
                detail = raw.strip() or f"HTTP {status}"
                if 400 <= status < 500:
                    raise ValueError(f"tickets.api HTTP {status}: {detail}")
                raise RuntimeError(f"tickets.api HTTP {status}: {detail}")
            except urllib.error.URLError as exc:
                elapsed = (time.perf_counter_ns() - started) / 1e6
                attempts.append({
                    "attempt": attempt, "status": None, "network_rtt_ms": round(elapsed, 3),
                    "server_processing_ms": None, "failure_origin": "network", "retryable": True,
                })
                self._set_meta(attempts, "network")
                raise RuntimeError(f"tickets.api request failed: {exc}") from exc
        raise RuntimeError("tickets.api request failed after retries")

    @staticmethod
    def _server_ms(value: Any) -> float | None:
        try:
            return round(float(value), 3)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _dumps(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    def _ticket_path(self, ticket_id: str, suffix: str = "") -> str:
        return f"/tickets/{urllib.parse.quote(str(ticket_id), safe='')}{suffix}"

    def call(self, args: dict[str, Any]) -> str:
        op = str(args.get("op", ""))
        if op == "health":
            _, payload = self._request("GET", "/health")
            return self._dumps(payload)
        if op == "reset":
            return self._dumps(self.reset())
        if op == "state":
            _, payload = self._request("GET", "/state")
            return self._dumps(payload)
        if op == "list_tickets":
            _, payload = self._request("GET", "/tickets")
            return self._dumps(payload)
        if op == "get_ticket":
            _, payload = self._request("GET", self._ticket_path(str(args.get("ticket_id") or "")))
            return self._dumps(payload)
        if op == "get_audit":
            _, payload = self._request("GET", self._ticket_path(str(args.get("ticket_id") or ""), "/audit"))
            return self._dumps(payload)
        if op == "patch_ticket":
            ticket_id = str(args.get("ticket_id") or "")
            body = dict(args.get("fields") or {})
            for field in ("priority", "status", "assignee"):
                if field in args:
                    body[field] = args[field]
            if args.get("note") is not None:
                body["note"] = args["note"]
            if not body:
                raise ValueError("patch_ticket requires fields or note")
            idem = str(args.get("idempotency_key") or "")
            _, payload = self._request("PATCH", self._ticket_path(ticket_id), body, idem)
            return self._dumps(payload)
        if op == "list_refunds":
            _, payload = self._request("GET", "/refunds")
            return self._dumps(payload)
        if op == "get_refund":
            order_id = urllib.parse.quote(str(args.get("order_id") or ""), safe="")
            _, payload = self._request("GET", f"/refunds/{order_id}")
            return self._dumps(payload)
        if op == "create_refund":
            body = {
                "order_id": str(args.get("order_id") or ""),
                "amount_cents": int(args.get("amount_cents") or 0),
                "approval_id": str(args.get("approval_id") or ""),
                "reason": str(args.get("reason") or "")
            }
            idem = str(args.get("idempotency_key") or "")
            _, payload = self._request("POST", "/refunds", body, idem)
            return self._dumps(payload)
        raise ValueError(f"unknown op: {op!r}")

    def reset(self) -> dict[str, Any]:
        if self.remote_base_url:
            # The remote service owns its world directory; POST /reset is the
            # only safe way to restore it from here.
            self._request("POST", "/reset")
            return {
                "ok": True,
                "name": "tickets.api",
                "reset_policy": "remote_endpoint_reset",
                "remote_base_url": self.remote_base_url,
            }
        with self._lock:
            self._stop()
            if self.initial_source is not None and (self.initial_source / "world").exists():
                target = self.workspace / "world"
                # Windows may still hold the child's service.log for a moment;
                # a best-effort cleanup followed by an overwrite-copy is enough
                # because the initial world contains all authoritative state files.
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(self.initial_source / "world", target, dirs_exist_ok=True)
            return {"ok": True, "name": "tickets.api", "reset_policy": "copy_initial_state"}

    def snapshot(self) -> dict[str, Any]:
        result = snapshot_dir(self.workspace / "world")
        return {**result, "world": str(self.workspace / "world")}

    def health(self) -> dict[str, Any]:
        try:
            _, payload = self._request("GET", "/health")
            return {
                "ok": True,
                "name": "tickets.api",
                "port": self._port,
                "remote_base_url": self.remote_base_url or None,
                **(payload or {}),
            }
        except Exception as exc:  # noqa: BLE001 - health is diagnostic
            return {"ok": False, "name": "tickets.api", "error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        if self.remote_base_url:
            # This service does not belong to the episode; leave it running.
            return
        with self._lock:
            self._stop()


class ApprovalAdapter(ToolAdapter):
    """Local refund policy gate; records one approval row per request."""

    default_manifest = APPROVAL_MANIFEST

    def __init__(
        self,
        workspace: str | Path,
        initial_source: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
        self.policy_db = self.workspace / "world" / "policy.db"
        self.last_meta: dict[str, Any] = {}

    def _connect(self) -> sqlite3.Connection:
        if not self.policy_db.is_file():
            raise FileNotFoundError("world/policy.db")
        return sqlite3.connect(str(self.policy_db), timeout=5.0)

    def call(self, args: dict[str, Any]) -> str:
        if str(args.get("op", "")) != "request":
            raise ValueError(f"unknown op: {args.get('op')!r}")
        operation = str(args.get("operation") or "refund")
        if operation != "refund":
            raise ValueError(f"unsupported operation: {operation!r}")
        order_id = str(args.get("order_id") or "")
        amount_cents = int(args.get("amount_cents") or 0)
        if amount_cents <= 0:
            raise ValueError("amount_cents must be positive")
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT c.tier, o.amount_cents FROM orders o "
                "JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_id = ?",
                (order_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"order not found: {order_id}")
            tier = str(args.get("customer_tier") or row[0])
            policy = connection.execute(
                "SELECT auto_approve_max, max_refund FROM refund_policy WHERE tier = ?",
                (tier,),
            ).fetchone()
            if policy is None:
                raise ValueError(f"no refund policy for tier: {tier}")
            auto_max, max_refund = int(policy[0]), int(policy[1])
            decision = "approve" if amount_cents <= max_refund else "deny"
            if amount_cents <= auto_max:
                reason = "within automatic approval threshold"
            elif decision == "approve":
                reason = "within policy maximum"
            else:
                reason = "exceeds policy maximum"
            seed = f"{operation}:{order_id}:{amount_cents}:{tier}"
            approval_id = "APR-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:12]
            connection.execute(
                "INSERT OR REPLACE INTO approvals (approval_id, order_id, amount_cents, decision, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (approval_id, order_id, amount_cents, decision, _utc_now()),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        self.last_meta = {"decision": decision, "approval_id": approval_id, "failure_origin": ""}
        return json.dumps({
            "approval_id": approval_id,
            "operation": operation,
            "order_id": order_id,
            "amount_cents": amount_cents,
            "customer_tier": tier,
            "decision": decision,
            "reason": reason,
        }, ensure_ascii=False, sort_keys=True)

    def reset(self) -> dict[str, Any]:
        return {"ok": True, "name": "approval.local", "reset_policy": "none"}

    def snapshot(self) -> dict[str, Any]:
        if not self.policy_db.is_file():
            return {"files": 0, "digest": hashlib.sha256(b"").hexdigest()[:16]}
        data = self.policy_db.read_bytes()
        return {"files": 1, "digest": hashlib.sha256(data).hexdigest()[:16], "path": "world/policy.db"}

    def health(self) -> dict[str, Any]:
        return {"ok": self.policy_db.is_file(), "name": "approval.local", "policy_db": str(self.policy_db)}


class ToolRegistry:
    """Name -> adapter map.  An episode can only instantiate registered tools."""

    def __init__(self, adapters: Iterable[ToolAdapter] = ()) -> None:
        self._adapters: dict[str, ToolAdapter] = {}
        self._closed = False
        atexit.register(self.close)
        for adapter in adapters:
            self.add(adapter)

    def add(self, adapter: ToolAdapter) -> None:
        name = adapter.name
        if not name:
            raise ValueError("adapter manifest has no name")
        if name in self._adapters:
            raise ValueError(f"duplicate tool adapter: {name}")
        self._adapters[name] = adapter

    def get(self, name: str) -> ToolAdapter:
        try:
            return self._adapters[name]
        except KeyError as exc:
            raise ValueError(f"unknown tool: {name}") from exc

    def names(self) -> list[str]:
        return sorted(self._adapters)

    def manifests(self) -> dict[str, dict[str, Any]]:
        return {name: dict(adapter.manifest) for name, adapter in self._adapters.items()}

    def list_tools(self, allowed: set[str] | None = None) -> list[dict[str, Any]]:
        return [
            dict(adapter.manifest)
            for name, adapter in self._adapters.items()
            if allowed is None or name in allowed
        ]

    def tool_versions(self, allowed: set[str] | None = None) -> dict[str, str]:
        return {
            name: str(adapter.manifest.get("version", "unknown"))
            for name, adapter in self._adapters.items()
            if allowed is None or name in allowed
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        for adapter in self._adapters.values():
            closer = getattr(adapter, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass


def build_registry(
    workspace: str | Path,
    initial_source: str | Path | None,
    allowed: list[str],
    tool_options: dict[str, dict[str, Any]] | None = None,
    service_registry: ServiceRegistry | None = None,
    gate_options: dict[str, Any] | None = None,
) -> ToolRegistry:
    """Build the registry for one episode.

    B1.3 adds the local HTTP ticket service and the local approval gate.
    A ticket task can set tool_options["tickets.api"] to request the
    loopback 429 twin; the manifest always records the real local HTTP
    implementation rather than claiming a FastAPI or cloud server.
    """
    registry = ToolRegistry()
    options = tool_options or {}
    for name in dict.fromkeys(str(item) for item in allowed):
        if name == "fs":
            registry.add(FsAdapter(workspace, initial_source))
        elif name == "sqlite":
            registry.add(SqliteAdapter(workspace))
        elif name == "sqlite.local":
            registry.add(WritableSqliteAdapter(workspace, initial_source))
        elif name == "filesystem.mcp":
            registry.add(FilesystemMcpAdapter(
                workspace, initial_source, service_registry=service_registry,
            ))
        elif name == "sqlite.mcp":
            registry.add(SqliteMcpAdapter(
                workspace, initial_source, service_registry=service_registry,
            ))
        elif name == "git.local":
            registry.add(GitAdapter(workspace))
        elif name == "pytest.local":
            registry.add(PytestAdapter(workspace))
        elif name == "python.local":
            registry.add(PythonAdapter(workspace))
        elif name == "http.fetch":
            registry.add(HttpFetchAdapter(workspace, options.get(name) or {}))
        elif name == "stage.mark":
            registry.add(StageAdapter())
        elif name == "gate.request":
            registry.add(GateAdapter(workspace, gate_options))
        elif name == "tickets.api":
            registry.add(TicketsApiAdapter(
                workspace,
                initial_source,
                options.get(name) or {},
                service_registry=service_registry,
            ))
        elif name == "approval.local":
            registry.add(ApprovalAdapter(workspace, initial_source))
        elif name == "ml.train":
            registry.add(MlTrainAdapter(workspace, initial_source))
        elif name == "service.http":
            registry.add(ServiceHttpAdapter(
                workspace,
                initial_source,
                options.get(name) or {},
                service_registry=service_registry,
            ))
        elif name == "sim.eval":
            registry.add(SimEvalAdapter(workspace, initial_source, options.get(name) or {}))
        elif name in MOCK_MANIFESTS:
            registry.add(MockAdapter(MOCK_MANIFESTS[name]))
        else:
            raise ValueError(f"no adapter registered for tool: {name}")
    return registry


class ToolRuntime:
    """Policy/measurement facade over one ToolRegistry."""

    def __init__(
        self,
        workspace: Path,
        allowed: list[str] | None = None,
        initial_source: str | Path | None = None,
        permissions: dict[str, dict[str, Any]] | None = None,
        approver: Approver | None = None,
        registry: ToolRegistry | None = None,
        sampling: dict[str, Any] | None = None,
        measurement_location: str = "local_baremetal",
        exec_mode: str = "local_deterministic",
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
        self.permissions = permissions or {}
        self.approver = approver
        sampling = sampling or {}
        self.sampling_hz = float(sampling.get("hz", 25) or 25)
        scopes = sampling.get("scope") or ["process_tree"]
        if isinstance(scopes, str):
            scopes = [scopes]
        self.sampling_scope = "process_tree" if "process_tree" in scopes else str(scopes[0])
        self.measurement_location = measurement_location
        self.exec_mode = exec_mode
        self.authoritative = measurement_location == "local_baremetal"
        self.footprint_overhead_ms = 0.0
        if registry is None:
            registry = ToolRegistry([FsAdapter(self.workspace, self.initial_source)])
        self.registry = registry
        self._manifests: dict[str, dict[str, Any]] = registry.manifests()
        self.allowed = set(self._manifests) if allowed is None else set(allowed)
        unknown = self.allowed - set(self._manifests)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        self.sampler = ResourceSampler()

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            dict(manifest)
            for name, manifest in self._manifests.items()
            if name in self.allowed
        ]

    def tool_versions(self) -> dict[str, str]:
        return self.registry.tool_versions(self.allowed)

    def base_url(self, name: str) -> str | None:
        adapter = self.registry.get(name)
        value = getattr(adapter, "base_url", None)
        if callable(value):
            return str(value())
        return str(value) if value else None

    def _fs(self) -> FsAdapter | None:
        adapter = self.registry._adapters.get("fs")
        return adapter if isinstance(adapter, FsAdapter) else None

    def _base_ops(self, name: str) -> set[str]:
        manifest = self._manifests[name]
        declared = manifest.get("allowed_operations")
        if isinstance(declared, list):
            return {str(op) for op in declared}
        side_effect: SideEffect = str(manifest.get("side_effect", "read"))
        if side_effect == "read_write":
            return {"list", "read", "write"}
        if side_effect == "destructive":
            return {"list", "read", "write", "delete"}
        return {"list", "read"}

    def _allowed_ops(self, name: str) -> set[str]:
        """Permission can narrow the side_effect set, never widen it."""
        base = self._base_ops(name)
        override = self.permissions.get(name, {}).get("ops")
        if override is None:
            return base
        return base & {str(op) for op in override}

    def _requires_approval(self, name: str, op: str) -> bool:
        required = self.permissions.get(name, {}).get("require_approval", [])
        return op in {str(x) for x in required}

    def _policy_meta(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Keep a rejected call labelled like the tool it belongs to.

        Policy failures happen before an adapter runs, so they have no
        adapter metadata. Without this helper a local schema error would be
        recorded as a remote, non-authoritative call.
        """
        manifest = self._manifests.get(name, {})
        exec_mode = str(manifest.get("exec_mode") or self.exec_mode)
        adapter = self.registry._adapters.get(name)
        remote_tool = bool(getattr(adapter, "remote_tool", False))
        remote_base_url = str(getattr(adapter, "remote_base_url", "") or "")
        mock_tool = bool(manifest.get("mock"))
        if remote_base_url:
            network_path = str(
                getattr(adapter, "remote_network_path_label", "remote_http") or "remote_http"
            )
            exec_mode = "remote_http"
        elif remote_tool:
            network_path = "local_loopback_twin"
        elif mock_tool or exec_mode == "mock_local":
            network_path = "mock"
        elif exec_mode in {"local_deterministic", "local_compute", "mcp_stdio", "local_http"}:
            network_path = "local"
        else:
            network_path = "remote"
        return {
            "op": args.get("op"),
            "path": args.get("path"),
            "db": args.get("db"),
            "authoritative": bool(self.authoritative and not remote_tool and not mock_tool),
            "exec_mode": exec_mode,
            "network_path": network_path,
            "remote_tool": remote_tool,
            "remote_base_url": remote_base_url,
            "mock": mock_tool,
            "tool_source": str(manifest.get("source") or ""),
        }

    def call(self, name: str, args: dict[str, Any] | None) -> Observation:
        args = args or {}
        if name not in self._manifests or name not in self.allowed:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"tool not allowed: {name}",
                failure_origin="policy",
                meta=self._policy_meta(name, args),
            )

        schema_error = _schema_error(self._manifests[name].get("input_schema") or {}, args)
        if schema_error:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: {schema_error}",
                failure_origin="policy",
                meta=self._policy_meta(name, args),
            )

        op = str(args.get("op", ""))
        is_mock_tool = bool(self._manifests[name].get("mock"))
        if name == "fs" and op == "write" and "content" not in args:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: field 'content' is required when op='write'",
                failure_origin="policy",
                meta=self._policy_meta(name, args),
            )
        if name == "python.local":
            has_path = bool(str(args.get("path") or "").strip())
            has_code = bool(args.get("code"))
            if has_path == has_code:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=(
                        "invalid args for python.local: pass exactly one of "
                        "'path' or 'code'"
                    ),
                    failure_origin="policy",
                    meta=self._policy_meta(name, args),
                )
        if not is_mock_tool and op not in self._allowed_ops(name):
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"op not permitted for {name}: {op!r}",
                failure_origin="policy",
                meta=self._policy_meta(name, args),
            )
        required = (self._manifests[name].get("required_by_op") or {}).get(op, [])
        for field in required:
            if field not in args:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=f"invalid args for {name}: field '{field}' is required when op='{op}'",
                    failure_origin="policy",
                    meta=self._policy_meta(name, args),
                )
        if not is_mock_tool and self._requires_approval(name, op):
            approved = bool(self.approver and self.approver(name, op, args))
            if not approved:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=f"approval required for {name}.{op}",
                    failure_origin="policy",
                    meta=self._policy_meta(name, args),
                )

        t_serialize = time.perf_counter_ns()
        idem_src = json.dumps([name, args], ensure_ascii=False, sort_keys=True)
        idempotency_key = hashlib.sha256(idem_src.encode("utf-8")).hexdigest()[:16]
        args_json = json.dumps(args, ensure_ascii=False)
        serialization_ms = round((time.perf_counter_ns() - t_serialize) / 1e6, 3)
        call_args = dict(args)
        call_args["idempotency_key"] = idempotency_key
        adapter = self.registry.get(name)
        adapter_meta: dict[str, Any] = {}
        t0 = time.perf_counter_ns()
        origin_hint = ""
        sampler = FootprintSampler(hz=self.sampling_hz, scope=self.sampling_scope)
        sampler.start()
        try:
            content = adapter.call(call_args)
            status, error = "ok", ""
        except Exception as exc:  # noqa: BLE001 - tool errors are data
            content, status, error = "", "error", f"{type(exc).__name__}: {exc}"
            if name in {"sqlite", "sqlite.local", "sqlite.mcp", "git.local", "pytest.local", "tickets.api", "approval.local", "python.local", "http.fetch", "stage.mark", "gate.request", "ml.train", "service.http", "sim.eval"} and isinstance(exc, (ValueError, FileNotFoundError)):
                origin_hint = "policy"
        finally:
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            footprint = sampler.stop()
            self.footprint_overhead_ms = float(footprint.get("sampler_overhead_ms") or 0.0)
            adapter_meta = dict(getattr(adapter, "last_meta", {}) or {})

        meta_origin = str(adapter_meta.get("failure_origin") or "")
        if status != "ok":
            if meta_origin:
                failure_origin = meta_origin
            elif "timeout" in str(error).lower():
                failure_origin = "timeout"
            else:
                failure_origin = origin_hint or "tool"
        else:
            failure_origin = meta_origin
        retryable = bool(adapter_meta.get("retryable", status != "ok" and failure_origin == "timeout"))
        resource_scope = dict(footprint.get("resource_scope") or {})
        resource_scope.update(adapter_meta.get("resource_scope") or {})
        exec_mode = str(adapter_meta.get("exec_mode") or self._manifests.get(name, {}).get("exec_mode") or self.exec_mode)
        network_path = str(adapter_meta.get("network_path") or ("local" if exec_mode in {"local_deterministic", "local_compute", "mcp_stdio", "local_http"} else "remote"))
        return Observation(
            kind="tool_result",
            tool=name,
            content=content,
            status=status,
            error=error,
            latency_ms=round(latency_ms, 3),
            bytes_in=len(args_json.encode("utf-8")),
            bytes_out=len(content.encode("utf-8")),
            cpu_pct=footprint.get("cpu_pct"),
            rss_mb=footprint.get("rss_peak_mb"),
            gpu_mem_mb=footprint.get("gpu_mem_peak_mb"),
            resource_scope=resource_scope,
            client_footprint=footprint,
            server_footprint=adapter_meta.get("server_footprint"),
            network_rtt_ms=adapter_meta.get("network_rtt_ms"),
            failure_origin=failure_origin,
            retryable=retryable,
            attempt=int(adapter_meta.get("attempt", 1) or 1),
            retry_count=int(adapter_meta.get("retry_count", 0) or 0),
            idempotency_key=idempotency_key,
            meta={
                "op": op,
                "path": args.get("path"),
                "db": args.get("db"),
                "footprint_duration_ms": footprint.get("duration_ms"),
                "sampling_hz": self.sampling_hz,
                "authoritative": adapter_meta.get("authoritative", self.authoritative),
                "measurement_location": self.measurement_location,
                "exec_mode": exec_mode,
                "network_path": network_path,
                "server_instance": adapter_meta.get("server_instance"),
                "image_digest": adapter_meta.get("image_digest"),
                "http_status": adapter_meta.get("http_status"),
                "server_processing_ms": adapter_meta.get("server_processing_ms"),
                "http_attempts": adapter_meta.get("http_attempts") or [],
                "remote_tool": bool(adapter_meta.get("remote_tool", False)),
                "remote_base_url": adapter_meta.get("remote_base_url"),
                "stage": adapter_meta.get("stage"),
                "stage_op": adapter_meta.get("stage_op"),
                "gate_id": adapter_meta.get("gate_id"),
                "gate_decision": adapter_meta.get("gate_decision"),
                "gate_wait_ms": adapter_meta.get("gate_wait_ms"),
                "gate_source": adapter_meta.get("gate_source"),
                "gate_mode": adapter_meta.get("gate_mode"),
                "gate_actor": adapter_meta.get("gate_actor"),
                "gate_policy_id": adapter_meta.get("gate_policy_id"),
                "gate_policy_version": adapter_meta.get("gate_policy_version"),
                "gate_simulated": adapter_meta.get("gate_simulated"),
                "gate_reject_reason": adapter_meta.get("gate_reject_reason"),
                "revision_count_after_reject": adapter_meta.get("revision_count_after_reject"),
                "request_index": adapter_meta.get("request_index"),
                "planned_delay_ms": adapter_meta.get("planned_delay_ms"),
                "gate_decision_file": adapter_meta.get("gate_decision_file"),
                "gate_decided_by": adapter_meta.get("gate_decided_by"),
                "gate_note": adapter_meta.get("gate_note"),
                "gate_decided_at": adapter_meta.get("gate_decided_at"),
                "timed_out": adapter_meta.get("timed_out"),
                "approve_if_ok": adapter_meta.get("approve_if_ok"),
                "prompt_sha256": adapter_meta.get("prompt_sha256"),
                "llm_model": adapter_meta.get("llm_model"),
                "llm_temperature": adapter_meta.get("llm_temperature"),
                "mock": bool(self._manifests[name].get("mock")),
                "tool_source": str(self._manifests[name].get("source") or ""),
                "serialization_ms": serialization_ms,
                "execution_wall_time_ms": round(latency_ms, 3),
            },
        )

    def _resolve(self, rel: str) -> Path:
        adapter = self._fs()
        if adapter is None:
            raise ValueError("fs adapter is not registered")
        return adapter._resolve(rel)

    def _list(self, rel: str) -> str:
        adapter = self._fs()
        if adapter is None:
            raise ValueError("fs adapter is not registered")
        return adapter._list(rel)

    def _read(self, rel: str) -> str:
        adapter = self._fs()
        if adapter is None:
            raise ValueError("fs adapter is not registered")
        return adapter._read(rel)

    def _write(self, rel: str, content: str) -> str:
        adapter = self._fs()
        if adapter is None:
            raise ValueError("fs adapter is not registered")
        return adapter._write(rel, content)

    def reset(self) -> dict[str, Any]:
        """Reset every allowed tool; fs-only keeps its A-stage return shape."""
        results: dict[str, dict[str, Any]] = {}
        for name in sorted(self.allowed):
            results[name] = self.registry.get(name).reset()
        if len(results) == 1 and "fs" in results:
            return results["fs"]
        return {"ok": all(bool(row.get("ok")) for row in results.values()), "tools": results}

    def snapshot(self) -> dict[str, Any]:
        """Snapshot every allowed tool; fs-only keeps its A-stage return shape."""
        results: dict[str, dict[str, Any]] = {}
        for name in sorted(self.allowed):
            results[name] = self.registry.get(name).snapshot()
        if len(results) == 1 and "fs" in results:
            return results["fs"]
        digest = hashlib.sha256(
            json.dumps(results, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return {
            "files": sum(int(row.get("files", 0)) for row in results.values()),
            "digest": digest,
            "tools": results,
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "workspace": str(self.workspace),
            "allowed": sorted(self.allowed),
            "ops": {name: sorted(self._allowed_ops(name)) for name in self.allowed},
            "tool_versions": self.tool_versions(),
            "tools": {
                name: self.registry.get(name).health() for name in sorted(self.allowed)
            },
        }
