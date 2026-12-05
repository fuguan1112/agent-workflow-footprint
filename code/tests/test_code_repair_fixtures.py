"""Fixture tests for the three code-repair tasks."""

from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path

from runner.contracts import validate_task
from runner.eval import Evaluator
from runner.tools import FsAdapter, GitAdapter, PytestAdapter, extract_initial_archive

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "tasks"
TEMP_ROOT = ROOT / "runs" / "_tmp_code_repair"

CR1_CALC_FIXED = """def add(a: int, b: int) -> int:
    return a + b
"""

CR2_CLIENT_FIXED = """from .models import User


def build_payload(user: User) -> dict:
    return {"userId": user.userId}
"""

CR3_PARSER_FIXED = """def parse_line(line: str) -> dict:
    key, value = line.split("=")
    return {"key": key.strip(), "value": int(value.strip())}
"""


class CodeRepairFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workspace = TEMP_ROOT / uuid.uuid4().hex
        self.workspace.mkdir(parents=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)

    def load(self, task_id: str) -> tuple[dict, Path]:
        task_dir = TASKS / task_id
        task = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        validate_task(task, source=task_dir / "task.json")
        return task, task_dir

    def extract(self, task_dir: Path) -> None:
        shutil.copy2(task_dir / "initial" / "repo.zip", self.workspace / "repo.zip")
        entries = extract_initial_archive(self.workspace)
        self.assertTrue(entries)
        self.assertFalse((self.workspace / "repo.zip").exists())

    def pytest_run(self) -> dict:
        text = PytestAdapter(self.workspace).call({"op": "run", "path": "tests"})
        return json.loads(text)

    def test_code_repair_001_fixture_and_success(self) -> None:
        task, task_dir = self.load("code-repair-001")
        self.extract(task_dir)
        self.assertTrue((self.workspace / "calc.py").is_file())
        self.assertTrue((self.workspace / ".git").is_dir())
        self.assertNotEqual(self.pytest_run()["exit_code"], 0)
        (self.workspace / "calc.py").write_text(CR1_CALC_FIXED, encoding="utf-8")
        result = Evaluator(task["success_check"], self.workspace).run()
        self.assertEqual(result["status"], "pass", result)

    def test_code_repair_002_fixture_and_success(self) -> None:
        task, task_dir = self.load("code-repair-002")
        self.extract(task_dir)
        self.assertNotEqual(self.pytest_run()["exit_code"], 0)
        (self.workspace / "api" / "client.py").write_text(CR2_CLIENT_FIXED, encoding="utf-8")
        (self.workspace / "out").mkdir()
        (self.workspace / "out" / "payload.json").write_text(
            json.dumps({"userId": "u-001"}), encoding="utf-8"
        )
        result = Evaluator(task["success_check"], self.workspace).run()
        self.assertEqual(result["status"], "pass", result)

    def test_code_repair_003_fixture_history_and_success(self) -> None:
        task, task_dir = self.load("code-repair-003")
        self.extract(task_dir)
        log = GitAdapter(self.workspace).call({"op": "log", "max_lines": 5})
        self.assertIn("drop legacy flag", log)
        self.assertGreaterEqual(len(log.splitlines()), 2)
        self.assertNotEqual(self.pytest_run()["exit_code"], 0)
        (self.workspace / "parser.py").write_text(CR3_PARSER_FIXED, encoding="utf-8")
        (self.workspace / "tests" / "test_parser.py").write_text(
            (task_dir / "expected" / "test_parser.py").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        result = Evaluator(task["success_check"], self.workspace).run()
        self.assertEqual(result["status"], "pass", result)

    def test_filesystem_reset_restores_archived_repository(self) -> None:
        task, task_dir = self.load("code-repair-001")
        FsAdapter(self.workspace, task_dir / "initial").reset()
        self.assertTrue((self.workspace / "calc.py").is_file())
        self.assertTrue((self.workspace / ".git").is_dir())
        self.assertFalse((self.workspace / "repo.zip").exists())
        (self.workspace / "calc.py").write_text("broken\n", encoding="utf-8")
        FsAdapter(self.workspace, task_dir / "initial").reset()
        self.assertIn("def add", (self.workspace / "calc.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
