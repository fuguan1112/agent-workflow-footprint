"""B1.2 tests: read-only Git and local pytest adapters."""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
import uuid
from pathlib import Path

from runner.tools import GitAdapter, PytestAdapter, ToolRuntime, build_registry


class GitPytestAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path("runs/_tmp_git_pytest") / uuid.uuid4().hex[:10]
        self.root.mkdir(parents=True, exist_ok=True)
        self.workspace = (self.root / "workspace").resolve()
        self.workspace.mkdir(parents=True)
        self._git("init", "-q")
        self._git("config", "user.email", "runner@example.invalid")
        self._git("config", "user.name", "runner")
        (self.workspace / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        self._git("add", "calc.py")
        self._git("commit", "-q", "-m", "initial")
        (self.workspace / "tests").mkdir()
        (self.workspace / "tests" / "test_ok.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
        (self.workspace / "tests" / "test_bad.py").write_text(
            "def test_bad():\n    assert False\n", encoding="utf-8"
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(self.workspace), *args],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_git_status_diff_and_log_are_read_only(self) -> None:
        adapter = GitAdapter(self.workspace)
        clean = adapter.call({"op": "status"})
        self.assertIn("##", clean)
        (self.workspace / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        status = adapter.call({"op": "status"})
        self.assertIn("calc.py", status)
        diff = adapter.call({"op": "diff", "path": "calc.py"})
        self.assertIn("-    return a - b", diff)
        self.assertIn("+    return a + b", diff)
        log = adapter.call({"op": "log", "max_lines": 5})
        self.assertIn("initial", log)
        self.assertEqual(adapter.call({"op": "status"}), status)

    def test_git_rejects_unknown_operation(self) -> None:
        adapter = GitAdapter(self.workspace)
        with self.assertRaises(ValueError):
            adapter.call({"op": "unknown"})

    def test_pytest_runs_pass_and_fail_as_data(self) -> None:
        adapter = PytestAdapter(self.workspace)
        passed = json.loads(adapter.call({"op": "run", "path": "tests/test_ok.py"}))
        self.assertEqual(passed["exit_code"], 0)
        self.assertTrue(passed["passed"])
        failed = json.loads(adapter.call({"op": "run", "path": "tests/test_bad.py"}))
        self.assertEqual(failed["exit_code"], 1)
        self.assertFalse(failed["passed"])
        self.assertIn("1 failed", failed["stdout_tail"])
        self.assertGreaterEqual(failed["duration_ms"], 0)
        with self.assertRaises(ValueError):
            adapter.call({"op": "run", "path": "../outside"})
        with self.assertRaises(FileNotFoundError):
            adapter.call({"op": "run", "path": "tests/missing.py"})

    def test_registry_runtime_footprint_for_git_and_pytest(self) -> None:
        registry = build_registry(
            self.workspace,
            None,
            ["git.local", "pytest.local"],
        )
        self.addCleanup(registry.close)
        runtime = ToolRuntime(
            self.workspace,
            allowed=["git.local", "pytest.local"],
            registry=registry,
            sampling={"hz": 50},
        )
        git_result = runtime.call("git.local", {"op": "log", "max_lines": 1})
        self.assertEqual(git_result.status, "ok")
        self.assertIn("initial", git_result.content)
        self.assertEqual(git_result.meta["exec_mode"], "local_deterministic")
        self.assertGreaterEqual(git_result.client_footprint["sampling_hz"], 20)
        test_result = runtime.call(
            "pytest.local",
            {"op": "run", "path": "tests/test_ok.py", "timeout_s": 60},
        )
        self.assertEqual(test_result.status, "ok")
        parsed = json.loads(test_result.content)
        self.assertTrue(parsed["passed"])
        self.assertIsNotNone(test_result.client_footprint["cpu_ms"])
        self.assertIsNotNone(test_result.client_footprint["rss_peak_mb"])

    def test_pytest_timeout_is_reported_not_raised(self) -> None:
        (self.workspace / "tests" / "test_slow.py").write_text(
            "import time\n\ndef test_slow():\n    time.sleep(5)\n",
            encoding="utf-8",
        )
        adapter = PytestAdapter(self.workspace)
        result = json.loads(adapter.call({"op": "run", "path": "tests/test_slow.py", "timeout_s": 1}))
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["exit_code"], 124)
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
