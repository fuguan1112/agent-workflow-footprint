"""Structural tests for the generated ClassEval class-repair fixtures."""

from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path

from runner.contracts import validate_episode, validate_task

CODE_ROOT = Path(__file__).resolve().parents[1]
TASK_IDS = [f"code-repair-{number:03d}" for number in range(101, 119)]
FIXED_BUDGET = {
    "max_steps": 20,
    "max_tool_calls": 30,
    "max_tokens": 100000,
    "max_usd": 0.04,
}


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


class ClassEvalFixtureTests(unittest.TestCase):
    def test_contracts_archives_and_locked_files(self) -> None:
        for task_id in TASK_IDS:
            with self.subTest(task_id=task_id):
                task_dir = CODE_ROOT / "tasks" / task_id
                task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
                validate_task(task, source=task_dir / "task.json")
                episode_path = CODE_ROOT / "episodes" / f"{task_id}-deepseek-01.yaml"
                episode = json.loads(episode_path.read_text(encoding="utf-8"))
                validate_episode(episode, source=episode_path)
                self.assertEqual(episode["task"], f"tasks/{task_id}/task.json")
                self.assertEqual(task["source"], "classeval")
                self.assertEqual(task["license"], "MIT")
                self.assertIn("ClassEval (ICSE 2024)", task["attribution"])
                self.assertEqual(
                    task["tools"],
                    ["filesystem.mcp", "git.local", "pytest.local"],
                )
                self.assertEqual(task["budget"], FIXED_BUDGET)
                self.assertEqual(episode["limits"], FIXED_BUDGET)
                self.assertEqual(episode["planner"]["max_tokens"], 100000)

                archive = task_dir / "initial" / "repo.zip"
                with zipfile.ZipFile(archive) as bundle:
                    names = set(bundle.namelist())
                    for required in (
                        ".git/HEAD",
                        ".gitignore",
                        "LICENSE",
                        "README.md",
                        "solution.py",
                        "test_solution.py",
                    ):
                        self.assertIn(required, names)
                    self.assertFalse(
                        [name for name in names if "__pycache__" in name or ".pytest_cache" in name]
                    )
                    expected = {
                        check["path"]: check["expected"]
                        for check in task["success_check"]
                        if check["type"] == "file_equals"
                    }
                    self.assertEqual(set(expected), {"test_solution.py"})
                    got = bundle.read("test_solution.py").decode("utf-8")
                    self.assertEqual(normalize(got), normalize(expected["test_solution.py"]))
                    self.assertTrue(got.startswith("from solution import *"))

                exists = {
                    check["path"]
                    for check in task["success_check"]
                    if check["type"] == "file_exists"
                }
                self.assertEqual(exists, {"solution.py", "test_solution.py"})
                pytest_checks = [
                    check for check in task["success_check"] if check["type"] == "pytest"
                ]
                self.assertEqual(len(pytest_checks), 1)
                self.assertEqual(pytest_checks[0]["path"], "test_solution.py")


if __name__ == "__main__":
    unittest.main()
