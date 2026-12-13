"""Data provenance helpers: resolve the Git commit a run was produced from."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_GIT_TIMEOUT_S = 3.0


def git_commit_info(
    root: str | Path,
    env: dict[str, str] | None = None,
    runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Return git_commit and its source.

    RUNNER_GIT_COMMIT wins because scheduled or containerized runs may not have
    a Git worktree. Otherwise ask Git in root. Failure is recorded as None
    rather than guessed, so a missing commit stays visible in run_meta.
    """

    environment = os.environ if env is None else env
    override = str(environment.get("RUNNER_GIT_COMMIT") or "").strip()
    if override:
        return {"git_commit": override, "git_commit_source": "env"}
    execute = subprocess.run if runner is None else runner
    try:
        proc = execute(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
        )
        sha = str(getattr(proc, "stdout", "") or "").strip()
        if int(getattr(proc, "returncode", 1)) == 0 and _GIT_SHA.match(sha):
            return {"git_commit": sha, "git_commit_source": "git"}
    except Exception:  # noqa: BLE001 - provenance is best effort, never fatal
        pass
    return {"git_commit": None, "git_commit_source": None}
