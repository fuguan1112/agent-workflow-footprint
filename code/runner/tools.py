"""Local tool runtime: one ``fs`` tool with list/read/write."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .episode import Observation
from .observe import snapshot_resources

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


class ToolRuntime:
    def __init__(self, workspace: Path, allowed: list[str] | None = None):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._manifests: dict[str, dict[str, Any]] = {"fs": FS_MANIFEST}
        self.allowed = set(self._manifests) if allowed is None else set(allowed)
        unknown = self.allowed - set(self._manifests)
        if unknown:
            raise ValueError(f"unknown tools: {sorted(unknown)}")

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            manifest for name, manifest in self._manifests.items()
            if name in self.allowed
        ]

    def call(self, name: str, args: dict[str, Any] | None) -> Observation:
        args = args or {}
        if name not in self._manifests or name not in self.allowed:
            return Observation(
                kind="tool_result", tool=name, status="error",
                error=f"tool not allowed: {name}",
            )

        op = str(args.get("op", ""))
        t0 = time.perf_counter_ns()
        before = snapshot_resources()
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
        after = snapshot_resources()
        return Observation(
            kind="tool_result",
            tool=name,
            content=content,
            status=status,
            error=error,
            latency_ms=round(latency_ms, 3),
            bytes_in=len(json.dumps(args, ensure_ascii=False).encode("utf-8")),
            bytes_out=len(content.encode("utf-8")),
            cpu_pct=after["cpu_pct"] if after["cpu_pct"] is not None else before["cpu_pct"],
            rss_mb=after["rss_mb"] if after["rss_mb"] is not None else before["rss_mb"],
            gpu_mem_mb=after["gpu_mem_mb"] if after["gpu_mem_mb"] is not None else before["gpu_mem_mb"],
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
        return {"ok": True}

    def snapshot(self) -> dict[str, Any]:
        files = [str(p.relative_to(self.workspace)) for p in self.workspace.rglob("*") if p.is_file()]
        return {"files": len(files), "paths": files[:50]}

    def health(self) -> dict[str, Any]:
        return {"ok": True, "workspace": str(self.workspace)}
