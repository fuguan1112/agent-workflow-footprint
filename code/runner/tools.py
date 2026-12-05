"""Tool adapters and the single runtime facade used by the agent.

One tool = backend + adapter + manifest.  The runtime owns the cross-cutting
policy (allow-list, JSON-schema checks, permissions, approval, timing, byte
counts and resource sampling); adapters only execute one tool's operation.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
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
    "exec_mode": "local",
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

TOOL_MANIFESTS: dict[str, dict[str, Any]] = {"fs": FS_MANIFEST, "sqlite": SQLITE_MANIFEST}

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


class ToolRegistry:
    """Name -> adapter map.  An episode can only instantiate registered tools."""

    def __init__(self, adapters: Iterable[ToolAdapter] = ()) -> None:
        self._adapters: dict[str, ToolAdapter] = {}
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


def build_registry(
    workspace: str | Path,
    initial_source: str | Path | None,
    allowed: list[str],
) -> ToolRegistry:
    """Build the registry for one episode.

    B1.1 ships filesystem and read-only SQLite; later B1.2-B1.3 add Git,
    MCP and HTTP adapters here without changing the orchestrator.
    """
    registry = ToolRegistry()
    for name in dict.fromkeys(str(item) for item in allowed):
        if name == "fs":
            registry.add(FsAdapter(workspace, initial_source))
        elif name == "sqlite":
            registry.add(SqliteAdapter(workspace))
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
            if name == "sqlite" and isinstance(exc, (ValueError, FileNotFoundError)):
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
                "exec_mode": self.exec_mode,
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
