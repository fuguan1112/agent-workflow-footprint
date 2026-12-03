"""Local tool runtime: one ``fs`` tool with list/read/write."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from .episode import Observation
from .observe import ResourceSampler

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
    "resource_class": "R0",
    "state_scope": "episode_local",
    "source": "local_python",
}

TOOL_MANIFESTS: dict[str, dict[str, Any]] = {"fs": FS_MANIFEST}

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


class ToolRuntime:
    def __init__(
        self,
        workspace: Path,
        allowed: list[str] | None = None,
        initial_source: str | Path | None = None,
        permissions: dict[str, dict[str, Any]] | None = None,
        approver: Approver | None = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.initial_source = (
            Path(initial_source).resolve() if initial_source is not None else None
        )
        self.permissions = permissions or {}
        self.approver = approver
        self._manifests: dict[str, dict[str, Any]] = {"fs": FS_MANIFEST}
        self.allowed = set(self._manifests) if allowed is None else set(allowed)
        unknown = self.allowed - set(self._manifests)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")
        self.sampler = ResourceSampler()

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            manifest for name, manifest in self._manifests.items()
            if name in self.allowed
        ]

    def tool_versions(self) -> dict[str, str]:
        return {
            name: str(manifest.get("version", "unknown"))
            for name, manifest in self._manifests.items()
            if name in self.allowed
        }

    def _base_ops(self, name: str) -> set[str]:
        side_effect: SideEffect = str(
            self._manifests[name].get("side_effect", "read")
        )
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
            )

        schema_error = _schema_error(self._manifests[name].get("input_schema") or {}, args)
        if schema_error:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: {schema_error}",
                meta={"op": args.get("op"), "path": args.get("path")},
            )

        op = str(args.get("op", ""))
        if op == "write" and "content" not in args:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"invalid args for {name}: field 'content' is required when op='write'",
                meta={"op": op, "path": args.get("path")},
            )
        if op not in self._allowed_ops(name):
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"op not permitted for {name}: {op!r}",
                meta={"op": op, "path": args.get("path")},
            )
        if self._requires_approval(name, op):
            approved = bool(self.approver and self.approver(name, op, args))
            if not approved:
                return Observation(
                    kind="tool_result", tool=name, status="error",
                    error=f"approval required for {name}.{op}",
                    meta={"op": op, "path": args.get("path")},
                )

        t0 = time.perf_counter_ns()
        before = self.sampler.sample()
        try:
            if op == "list":
                content = self._list(str(args.get("path", ".")))
            elif op == "read":
                content = self._read(str(args.get("path", "")))
            elif op == "write":
                content = self._write(str(args.get("path", "")), str(args.get("content", "")))
            else:
                raise ValueError(f"unknown op: {op!r}")
            status, error = "ok", ""
        except Exception as exc:  # noqa: BLE001 - tool errors are data
            content, status, error = "", "error", f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        after = self.sampler.sample()

        def pick(key: str):
            return after[key] if after.get(key) is not None else before.get(key)

        return Observation(
            kind="tool_result",
            tool=name,
            content=content,
            status=status,
            error=error,
            latency_ms=round(latency_ms, 3),
            bytes_in=len(json.dumps(args, ensure_ascii=False).encode("utf-8")),
            bytes_out=len(content.encode("utf-8")),
            cpu_pct=pick("cpu_pct"),
            rss_mb=pick("rss_mb"),
            gpu_mem_mb=pick("gpu_mem_mb"),
            resource_scope=after.get("resource_scope", {}),
            meta={"op": op, "path": args.get("path")},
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
        """Cheap content fingerprint: path + size, no data copied."""
        files: list[dict[str, Any]] = []
        digest = hashlib.sha256()
        for path in sorted(self.workspace.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(self.workspace)).replace("\\", "/")
            stat = path.stat()
            size = stat.st_size
            if size <= 5_000_000:
                content_sig = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            else:
                content_sig = f"size:{size}:mtime_ns:{stat.st_mtime_ns}"
            files.append({"path": rel, "size": size, "sha256": content_sig})
            digest.update(f"{rel}\0{size}\0{content_sig}\n".encode("utf-8"))
        return {
            "files": len(files),
            "digest": digest.hexdigest()[:16],
            "paths": [row["path"] for row in files[:50]],
        }

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "workspace": str(self.workspace),
            "allowed": sorted(self.allowed),
            "ops": {name: sorted(self._allowed_ops(name)) for name in self.allowed},
            "tool_versions": self.tool_versions(),
        }
