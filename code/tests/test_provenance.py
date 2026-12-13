"""Tests for Git commit provenance resolution."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from runner.provenance import git_commit_info

SHA = "a" * 40


class _FakeRunner:
    def __init__(self, returncode: int, stdout: str) -> None:
        self.returncode = returncode
        self.stdout = stdout

    def __call__(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return SimpleNamespace(returncode=self.returncode, stdout=self.stdout)


class GitCommitInfoTests(unittest.TestCase):
    def test_env_override_wins(self) -> None:
        info = git_commit_info("unused", env={"RUNNER_GIT_COMMIT": "env-sha"})
        self.assertEqual(info, {"git_commit": "env-sha", "git_commit_source": "env"})

    def test_reads_git_head(self) -> None:
        info = git_commit_info("repo", env={}, runner=_FakeRunner(0, SHA + "\n"))
        self.assertEqual(info, {"git_commit": SHA, "git_commit_source": "git"})

    def test_failure_stays_null(self) -> None:
        info = git_commit_info("repo", env={}, runner=_FakeRunner(128, ""))
        self.assertEqual(info, {"git_commit": None, "git_commit_source": None})

    def test_non_sha_output_is_rejected(self) -> None:
        info = git_commit_info("repo", env={}, runner=_FakeRunner(0, "HEAD\n"))
        self.assertIsNone(info["git_commit"])


if __name__ == "__main__":
    unittest.main()
