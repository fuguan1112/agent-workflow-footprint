"""Structural tests for the eight L1 complex-task fixtures."""

from __future__ import annotations

import hashlib
import json
import unittest
import zipfile
from pathlib import Path

from runner.contracts import validate_task

CODE_ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    "l1-penguins-001",
    "l1-iris-001",
    "l1-wine-001",
    "l1-gapminder-001",
    "l1-swe-001",
    "l1-swe-002",
    "l1-swe-003",
    "l1-swe-004",
]
def budget(steps: int, tool_calls: int, tokens: int, usd: float) -> dict:
    return {
        "max_steps": steps,
        "max_tool_calls": tool_calls,
        "max_tokens": tokens,
        "max_usd": usd,
    }


PENGUINS_BUDGET = budget(80, 100, 1200000, 0.6)
RESEARCH_BUDGET = budget(60, 80, 1000000, 0.4)
SWE_BUDGET = budget(60, 80, 400000, 0.2)


class L1TaskFixtureTests(unittest.TestCase):
    def test_tasks_validate_and_have_initial_state(self) -> None:
        for task_id in TASKS:
            with self.subTest(task_id=task_id):
                task_dir = CODE_ROOT / "tasks" / task_id
                task_path = task_dir / "task.json"
                self.assertTrue(task_path.is_file(), f"{task_id}: task.json missing")
                task = json.loads(task_path.read_text(encoding="utf-8"))
                validate_task(task, source=task_path)
                self.assertEqual(task["task_id"], task_id)
                expected_budget = (
                    PENGUINS_BUDGET
                    if task_id == "l1-penguins-001"
                    else SWE_BUDGET
                    if task_id.startswith("l1-swe-")
                    else RESEARCH_BUDGET
                )
                self.assertEqual(task["budget"], expected_budget)
                checks = task.get("success_check") or []
                self.assertGreaterEqual(len(checks), 10)
                names = [str(item.get("name") or "") for item in checks]
                self.assertEqual(len(names), len(set(names)))
                self.assertTrue(all(names))
                source = Path(task["initial_state"]["source"])
                if not source.is_absolute():
                    source = CODE_ROOT / source
                self.assertTrue(source.is_dir(), f"{task_id}: initial state missing")
                if task_id.startswith("l1-swe-"):
                    archive = source / "repo.zip"
                    self.assertTrue(archive.is_file())
                    with zipfile.ZipFile(archive) as bundle:
                        names_in_zip = set(bundle.namelist())
                    for required in (".git/HEAD", "solution.py", "test_solution.py"):
                        self.assertIn(required, names_in_zip)
                    self.assertTrue(any(c.get("type") == "pytest" for c in checks))
                else:
                    self.assertTrue((source / "README.md").is_file())
                    self.assertTrue(any((source / "data").glob("*.csv")))
                    for required in (
                        "paper/citation.md",
                        "paper/data_dictionary.md",
                        "paper/methods_excerpt.md",
                    ):
                        self.assertTrue((source / required).is_file(), f"{task_id}: {required} missing")
                    self.assertEqual(len(task["tools"]), 4)

    def test_file_sha256_checks_match_initial_state(self) -> None:
        checked = 0
        for task_id in TASKS:
            task_path = CODE_ROOT / "tasks" / task_id / "task.json"
            task = json.loads(task_path.read_text(encoding="utf-8"))
            source = Path(task["initial_state"]["source"])
            if not source.is_absolute():
                source = CODE_ROOT / source
            for check in task.get("success_check") or []:
                if check.get("type") != "file_sha256":
                    continue
                with self.subTest(task_id=task_id, path=check["path"]):
                    target = source / str(check["path"])
                    self.assertTrue(target.is_file(), f"{task_id}: {check['path']} missing")
                    actual = hashlib.sha256(target.read_bytes()).hexdigest()
                    self.assertEqual(actual, check["sha256"])
                    checked += 1
        self.assertGreaterEqual(checked, 19)


if __name__ == "__main__":
    unittest.main()
