"""Structural tests for the generated QuixBugs code-repair fixtures."""

from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path

from runner.contracts import validate_episode, validate_task

CODE_ROOT = Path(__file__).resolve().parents[1]
TASK_IDS = [
    "code-repair-004",
    "code-repair-006",
    "code-repair-008",
    "code-repair-011",
    "code-repair-014",
    "code-repair-018",
    "code-repair-021",
    "code-repair-025",
    "code-repair-029",
    "code-repair-031",
]
LOCKED_TEST_FILES = (
    "conftest.py",
    "python_testcases/load_testdata.py",
)


def normalize(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


class QuixBugsFixtureTests(unittest.TestCase):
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
                self.assertEqual(task["source"], "quixbugs")
                self.assertEqual(
                    task["tools"],
                    ["filesystem.mcp", "git.local", "pytest.local"],
                )

                archive = task_dir / "initial" / "repo.zip"
                with zipfile.ZipFile(archive) as bundle:
                    names = set(bundle.namelist())
                    self.assertIn(".git/HEAD", names)
                    programs = sorted(
                        name
                        for name in names
                        if name.startswith("python_programs/") and name.endswith(".py")
                    )
                    self.assertEqual(len(programs), 1, programs)
                    name = Path(programs[0]).stem
                    locked = [
                        f"python_testcases/test_{name}.py",
                        f"json_testcases/{name}.json",
                        *LOCKED_TEST_FILES,
                    ]
                    for relative in [programs[0], *locked]:
                        self.assertIn(relative, names)
                    expected = {
                        check["path"]: check["expected"]
                        for check in task["success_check"]
                        if check["type"] == "file_equals"
                    }
                    self.assertEqual(set(expected), set(locked))
                    for relative in locked:
                        got = bundle.read(relative).decode("utf-8")
                        self.assertEqual(normalize(got), normalize(expected[relative]), relative)

                    pytest_checks = [
                        check for check in task["success_check"] if check["type"] == "pytest"
                    ]
                    self.assertEqual(len(pytest_checks), 1)
                    self.assertEqual(pytest_checks[0]["path"], "python_testcases")


if __name__ == "__main__":
    unittest.main()
