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
import shutil
import sqlite3
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable

from .episode import Observation
from .observe import FootprintSampler, ResourceSampler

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

TOOL_MANIFESTS: dict[str, dict[str, Any]] = {
    "fs": FS_MANIFEST,
    "sqlite": SQLITE_MANIFEST,
    "sqlite.local": SQLITE_WRITE_MANIFEST,
    "filesystem.mcp": FILESYSTEM_MCP_MANIFEST,
    "sqlite.mcp": SQLITE_MCP_MANIFEST,
    "git.local": GIT_MANIFEST,
    "pytest.local": PYTEST_MANIFEST,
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

    manifest: dict[str, Any] = {}

    def __init__(self, manifest: dict[str, Any] | None = None) -> None:
        self._manifest = dict(manifest if manifest is not None else type(self).manifest)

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


class FsAdapter(ToolAdapter):
    """Filesystem backend rooted at one episode workspace."""

    manifest = FS_MANIFEST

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

    manifest = SQLITE_MANIFEST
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

    manifest = SQLITE_WRITE_MANIFEST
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
    ) -> None:
        super().__init__(manifest or type(self).manifest)
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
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
                bufsize=1,
            )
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
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        except Exception:
            pass
        for stream in (process.stdin, process.stdout):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class FilesystemMcpAdapter(McpToolAdapter):
    manifest = FILESYSTEM_MCP_MANIFEST
    server_module = "runner.mcp_servers.filesystem_server"
    remote_tool_name = "filesystem"


class SqliteMcpAdapter(McpToolAdapter):
    manifest = SQLITE_MCP_MANIFEST
    server_module = "runner.mcp_servers.sqlite_server"
    remote_tool_name = "sqlite"


class GitAdapter(ToolAdapter):
    """Read-only Git CLI backend rooted at one episode workspace."""

    manifest = GIT_MANIFEST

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

    manifest = PYTEST_MANIFEST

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
                [sys.executable, "-m", "pytest", str(target), "-q"],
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
) -> ToolRegistry:
    """Build the registry for one episode.

    B1.2 ships filesystem, SQLite (read-only and read-write), two local
    stdio protocol servers, read-only Git and local pytest.  Later B1.3 adds
    HTTP and cloud adapters here without changing the orchestrator.
    """
    registry = ToolRegistry()
    for name in dict.fromkeys(str(item) for item in allowed):
        if name == "fs":
            registry.add(FsAdapter(workspace, initial_source))
        elif name == "sqlite":
            registry.add(SqliteAdapter(workspace))
        elif name == "sqlite.local":
            registry.add(WritableSqliteAdapter(workspace, initial_source))
        elif name == "filesystem.mcp":
            registry.add(FilesystemMcpAdapter(workspace, initial_source))
        elif name == "sqlite.mcp":
            registry.add(SqliteMcpAdapter(workspace, initial_source))
        elif name == "git.local":
            registry.add(GitAdapter(workspace))
        elif name == "pytest.local":
            registry.add(PytestAdapter(workspace))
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

    def call(self, name: str, args: dict[str, Any] | None) -> Observation:
        args = args or {}
        if name not in self._manifests or name not in self.allowed:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"tool not allowed: {name}",
                failure_origin="policy",
            )

        schema_error = _schema_error(self._manifests[name].get("input_schema") or {}, args)
        if schema_error:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: {schema_error}",
                failure_origin="policy",
                meta={"op": args.get("op"), "path": args.get("path")},
            )

        op = str(args.get("op", ""))
        if name == "fs" and op == "write" and "content" not in args:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: field 'content' is required when op='write'",
                failure_origin="policy",
                meta={"op": op, "path": args.get("path")},
            )
        if op not in self._allowed_ops(name):
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"op not permitted for {name}: {op!r}",
                failure_origin="policy",
                meta={"op": op, "path": args.get("path"), "db": args.get("db")},
            )
        required = (self._manifests[name].get("required_by_op") or {}).get(op, [])
        for field in required:
            if field not in args:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=f"invalid args for {name}: field '{field}' is required when op='{op}'",
                    failure_origin="policy",
                    meta={"op": op, "path": args.get("path"), "db": args.get("db")},
                )
        if self._requires_approval(name, op):
            approved = bool(self.approver and self.approver(name, op, args))
            if not approved:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=f"approval required for {name}.{op}",
                    failure_origin="policy",
                    meta={"op": op, "path": args.get("path")},
                )

        idem_src = json.dumps([name, args], ensure_ascii=False, sort_keys=True)
        idempotency_key = hashlib.sha256(idem_src.encode("utf-8")).hexdigest()[:16]
        t0 = time.perf_counter_ns()
        origin_hint = ""
        sampler = FootprintSampler(hz=self.sampling_hz, scope=self.sampling_scope)
        sampler.start()
        try:
            content = self.registry.get(name).call(args)
            status, error = "ok", ""
        except Exception as exc:  # noqa: BLE001 - tool errors are data
            content, status, error = "", "error", f"{type(exc).__name__}: {exc}"
            if name in {"sqlite", "sqlite.local", "sqlite.mcp", "git.local", "pytest.local"} and isinstance(exc, (ValueError, FileNotFoundError)):
                origin_hint = "policy"
        finally:
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            footprint = sampler.stop()
            self.footprint_overhead_ms = float(footprint.get("sampler_overhead_ms") or 0.0)

        if status != "ok":
            if "timeout" in str(error).lower():
                failure_origin = "timeout"
            else:
                failure_origin = origin_hint or "tool"
        else:
            failure_origin = ""
        return Observation(
            kind="tool_result",
            tool=name,
            content=content,
            status=status,
            error=error,
            latency_ms=round(latency_ms, 3),
            bytes_in=len(json.dumps(args, ensure_ascii=False).encode("utf-8")),
            bytes_out=len(content.encode("utf-8")),
            cpu_pct=footprint.get("cpu_pct"),
            rss_mb=footprint.get("rss_peak_mb"),
            gpu_mem_mb=footprint.get("gpu_mem_peak_mb"),
            resource_scope=footprint.get("resource_scope", {}),
            client_footprint=footprint,
            server_footprint=None,
            network_rtt_ms=None,
            failure_origin=failure_origin,
            retryable=status != "ok" and failure_origin == "timeout",
            attempt=1,
            retry_count=0,
            idempotency_key=idempotency_key,
            meta={
                "op": op,
                "path": args.get("path"),
                "db": args.get("db"),
                "footprint_duration_ms": footprint.get("duration_ms"),
                "sampling_hz": self.sampling_hz,
                "authoritative": self.authoritative,
                "measurement_location": self.measurement_location,
                "exec_mode": str(self._manifests.get(name, {}).get("exec_mode") or self.exec_mode),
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
