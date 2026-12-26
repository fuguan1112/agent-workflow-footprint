"""Evaluator: declarative checks from task.json.

A checker that cannot run (missing file, bad SQL, import error) is an *error*,
not a task failure: the run is marked error and no score is reported.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SANDBOX_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "*.pyc")
_FINGERPRINT_READ_LIMIT = 5_000_000


class Evaluator:
    def __init__(
        self,
        checks: list[dict[str, Any]],
        workspace: Path,
        trace_path: Path | None = None,
        base_url_resolver: Callable[[str], str | None] | None = None,
    ):
        self.checks = checks or []
        self.workspace = Path(workspace).resolve()
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.base_url_resolver = base_url_resolver

    def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        results = []
        for check in self.checks:
            try:
                results.append(self._one(check))
            except Exception as exc:  # noqa: BLE001 - checker errors are data
                results.append({
                    "name": check.get("name") or check.get("path") or check.get("type", "check"),
                    "passed": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "detail": "checker could not run",
                })
        if not results:
            # An empty success_check proves nothing; do not report it as pass.
            return {
                "status": "no_checks",
                "score": 0.0,
                "checks": [],
                "error": "",
                "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
            }
        errors = sum(1 for item in results if item.get("error"))
        total = len(results) - errors
        passed = sum(1 for item in results if item["passed"] and not item.get("error"))
        status = "error" if errors else ("pass" if passed == total else "fail")
        return {
            "status": status,
            "score": round(passed / total, 4) if total else 0.0,
            "checks": results,
            "error": "",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def _target(self, rel: str) -> Path:
        target = (self.workspace / rel).resolve()
        if target != self.workspace and self.workspace not in target.parents:
            raise ValueError("path escapes workspace")
        return target

    def _one(self, check: dict[str, Any]) -> dict[str, Any]:
        kind = check.get("type")
        if kind == "sql_assert":
            rel = str(check.get("db") or "")
        elif kind == "http_state":
            rel = ""
        else:
            rel = str(check.get("path") or "")
        name = str(check.get("name") or check.get("path") or rel or kind)
        target = self._target(rel) if rel else self.workspace

        if kind == "file_exists":
            ok = target.is_file()
            return {"name": name, "passed": ok, "detail": "exists" if ok else "missing"}

        if kind == "file_equals":
            got = target.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
            want = str(check.get("expected", "")).replace("\r\n", "\n").strip()
            ok = got == want
            return {"name": name, "passed": ok, "detail": "match" if ok else f"got={got!r}"}

        if kind == "file_sha256":
            if not target.is_file():
                return {"name": name, "passed": False, "detail": "missing"}
            got = hashlib.sha256(target.read_bytes()).hexdigest()
            want = str(check.get("sha256") or "").lower()
            ok = got == want
            return {
                "name": name,
                "passed": ok,
                "detail": "match" if ok else f"got_sha256={got}",
            }

        if kind == "json_equals":
            got = json.loads(target.read_text(encoding="utf-8"))
            ok = got == check.get("expected")
            return {"name": name, "passed": ok, "detail": "match" if ok else "json differs"}

        if kind == "contains":
            text = target.read_text(encoding="utf-8")
            needle = str(check.get("value", ""))
            ok = needle in text
            return {"name": name, "passed": ok, "detail": "contains" if ok else "missing"}

        if kind == "sql_assert":
            return self._sql_assert(check, target, name)

        if kind == "http_state":
            return self._http_state(check, name)

        if kind == "trace_assert":
            return self._trace_assert(check, name)

        if kind == "pytest":
            return self._run_command(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(target), "-q"],
                check, name,
            )

        if kind == "python":
            module = str(check.get("module") or "").strip()
            if not module:
                raise ValueError("python check requires 'module'")
            args = [str(item) for item in (check.get("args") or [])]
            return self._run_command(
                [sys.executable, "-m", module, *args], check, name,
            )

        raise ValueError(f"unknown check type: {kind!r}")

    def _sql_assert(self, check: dict[str, Any], db: Path, name: str) -> dict[str, Any]:
        sql = str(check.get("sql") or "").strip()
        if not sql:
            raise ValueError("sql_assert requires 'sql'")
        connection = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = connection.execute(sql).fetchall()
        finally:
            connection.close()
        got: Any = [list(row) for row in rows]
        expected = check.get("expected", check.get("expected_rows"))
        if expected is None:
            return {"name": name, "passed": bool(got), "detail": f"rows={len(rows)}"}
        if isinstance(expected, list) and not all(isinstance(item, list) for item in expected):
            if len(got) == 1 and len(got[0]) == 1:
                got = got[0][0]
            elif len(got) == 1 and len(got[0]) == len(expected):
                got = got[0]
        ok = got == expected
        return {"name": name, "passed": ok, "detail": f"got={got!r}"}

    @staticmethod
    def _subset(expected: Any, got: Any) -> bool:
        if isinstance(expected, dict):
            return isinstance(got, dict) and all(
                key in got and Evaluator._subset(value, got[key])
                for key, value in expected.items()
            )
        if isinstance(expected, list):
            return (
                isinstance(got, list)
                and len(expected) == len(got)
                and all(Evaluator._subset(a, b) for a, b in zip(expected, got))
            )
        return expected == got

    def _resolve_base_url(self, raw: str) -> str:
        if raw.startswith("tool:"):
            name = raw.split(":", 1)[1]
            resolved = self.base_url_resolver(name) if self.base_url_resolver else None
            if not resolved:
                raise ValueError(f"no base_url available for tool {name!r}")
            return str(resolved).rstrip("/")
        return raw.rstrip("/")

    def _http_state(self, check: dict[str, Any], name: str) -> dict[str, Any]:
        base = self._resolve_base_url(str(check.get("base_url") or "http://127.0.0.1:8000"))
        path = str(check.get("path") or "/")
        url = base + "/" + path.lstrip("/")
        timeout = float(check.get("timeout_s", 10))
        method = str(check.get("method") or "GET").upper()
        body = None
        headers = {"Accept": "application/json"}
        for key, value in (check.get("headers") or {}).items():
            headers[str(key)] = str(value)
        if check.get("json") is not None:
            body = json.dumps(check["json"]).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(response.status)
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            raw = exc.read().decode("utf-8", "replace")
        if check.get("expected_status") is not None:
            ok = status == int(check["expected_status"])
            return {"name": name, "passed": ok, "detail": f"status={status}"}
        got = json.loads(raw) if raw.strip() else None
        if check.get("expected_subset") is not None:
            ok = self._subset(check["expected_subset"], got)
            return {"name": name, "passed": ok, "detail": "subset" if ok else f"got={got!r}"}
        expected = check.get("expected")
        if expected is None:
            return {"name": name, "passed": True, "detail": f"status={status}"}
        ok = got == expected
        return {"name": name, "passed": ok, "detail": "match" if ok else f"got={got!r}"}

    def _trace_assert(self, check: dict[str, Any], name: str) -> dict[str, Any]:
        if self.trace_path is None or not self.trace_path.is_file():
            raise ValueError("trace_assert requires a trace file")
        event_type = str(check.get("event") or "")
        where = check.get("where") or {}
        min_count = int(check.get("min_count", 1) or 0)
        max_count = check.get("max_count")
        matched = 0
        for line in self.trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") != event_type:
                continue
            if all(event.get(key) == value for key, value in where.items()):
                matched += 1
        ok = matched >= min_count
        if max_count is not None:
            ok = ok and matched <= int(max_count)
        return {"name": name, "passed": ok, "detail": f"matched={matched}"}

    @staticmethod
    def _workspace_fingerprint(root: Path) -> str:
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if set(relative.parts) & {".git", "__pycache__", ".pytest_cache"} or path.suffix == ".pyc":
                continue
            stat = path.stat()
            digest.update(relative.as_posix().encode("utf-8"))
            digest.update(b"\t")
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(b"\t")
            if stat.st_size <= _FINGERPRINT_READ_LIMIT:
                digest.update(path.read_bytes())
            digest.update(b"\n")
        return digest.hexdigest()

    @staticmethod
    def _sanitize_output(text: str) -> tuple[str, bool]:
        cleaned = _CONTROL_CHARS.sub("", _ANSI_ESCAPE.sub("", text))
        return cleaned, cleaned != text

    def _map_sandbox_arg(self, value: str, copy_root: Path) -> str:
        try:
            path = Path(value)
        except (OSError, ValueError):
            return value
        if not path.is_absolute():
            return value
        try:
            relative = path.resolve().relative_to(self.workspace)
        except ValueError:
            return value
        return str(copy_root / relative)

    def _run_command(
        self, command: list[str], check: dict[str, Any], name: str,
    ) -> dict[str, Any]:
        timeout = float(check.get("timeout_s", 120))
        before = self._workspace_fingerprint(self.workspace)
        # Windows sandboxes may deny access to directories created by
        # tempfile.mkdtemp (mode 0700); a sibling with normal mode is writable.
        sandbox_root = self.workspace.parent / f"_runner_eval_{os.getpid()}_{uuid.uuid4().hex}"
        sandbox_root.mkdir()
        try:
            copy_root = sandbox_root / "workspace"
            shutil.copytree(self.workspace, copy_root, ignore=_SANDBOX_IGNORE)
            sandboxed_command = [self._map_sandbox_arg(arg, copy_root) for arg in command]
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            code_root = str(Path(__file__).resolve().parents[1])
            prior_pythonpath = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(
                part for part in (str(copy_root), code_root, prior_pythonpath) if part
            )
            proc = subprocess.run(
                sandboxed_command,
                cwd=str(copy_root),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        finally:
            shutil.rmtree(sandbox_root, ignore_errors=True)
        after = self._workspace_fingerprint(self.workspace)
        output = (proc.stdout or "") + (proc.stderr or "")
        cleaned, sanitized = self._sanitize_output(output)
        ok = proc.returncode == 0
        return {
            "name": name,
            "passed": ok,
            "detail": f"exit={proc.returncode}",
            "sandboxed": True,
            "workspace_unchanged": before == after,
            "output_tail": cleaned[-2000:],
            "output_tail_sanitized": sanitized,
        }
