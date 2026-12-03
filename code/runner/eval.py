"""Evaluator: simple declarative checks from task.json."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Evaluator:
    def __init__(self, checks: list[dict[str, Any]], workspace: Path):
        self.checks = checks or []
        self.workspace = Path(workspace).resolve()

    def run(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        results = []
        for check in self.checks:
            try:
                results.append(self._one(check))
            except Exception as exc:  # noqa: BLE001 - check errors are data
                results.append({
                    "name": check.get("path", check.get("type", "check")),
                    "passed": False,
                    "detail": f"{type(exc).__name__}: {exc}",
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
        total = len(results)
        passed = sum(1 for item in results if item["passed"])
        return {
            "status": "pass" if passed == total else "fail",
            "score": round(passed / total, 4),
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
        rel = check.get("path", "")
        target = self._target(rel)

        if kind == "file_exists":
            ok = target.is_file()
            return {"name": rel, "passed": ok, "detail": "exists" if ok else "missing"}

        if kind == "file_equals":
            got = target.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
            want = str(check.get("expected", "")).replace("\r\n", "\n").strip()
            ok = got == want
            return {"name": rel, "passed": ok, "detail": "match" if ok else f"got={got!r}"}

        if kind == "json_equals":
            got = json.loads(target.read_text(encoding="utf-8"))
            ok = got == check.get("expected")
            return {"name": rel, "passed": ok, "detail": "match" if ok else "json differs"}

        if kind == "contains":
            text = target.read_text(encoding="utf-8")
            needle = str(check.get("value", ""))
            ok = needle in text
            return {"name": rel, "passed": ok, "detail": "contains" if ok else "missing"}

        raise ValueError(f"unknown check type: {kind!r}")
