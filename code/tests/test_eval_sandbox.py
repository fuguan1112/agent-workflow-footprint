"""Evaluator command checks must never write into the recorded workspace."""

from __future__ import annotations

import shutil
import unittest
import uuid
from pathlib import Path

from runner.eval import Evaluator

ROOT = Path(__file__).resolve().parent.parent
TEMP_ROOT = ROOT / "runs" / "_tmp_eval_sandbox"


class EvaluatorSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.workspace = TEMP_ROOT / uuid.uuid4().hex
        self.workspace.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)

    def test_python_check_writes_only_in_copy(self) -> None:
        (self.workspace / "writer_mod.py").write_text(
            "from pathlib import Path\n"
            "Path('escaped.txt').write_text('x')\n"
            "print('ok')\n",
            encoding="utf-8",
        )
        result = Evaluator(
            [{"type": "python", "module": "writer_mod", "name": "writer"}],
            self.workspace,
        ).run()
        self.assertEqual(result["status"], "pass")
        check = result["checks"][0]
        self.assertTrue(check["sandboxed"])
        self.assertTrue(check["workspace_unchanged"])
        self.assertFalse((self.workspace / "escaped.txt").exists())

    def test_pytest_check_does_not_pollute_workspace(self) -> None:
        (self.workspace / "test_ok.py").write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8",
        )
        result = Evaluator(
            [{"type": "pytest", "path": "test_ok.py", "name": "pytest"}],
            self.workspace,
        ).run()
        self.assertEqual(result["status"], "pass")
        self.assertTrue(result["checks"][0]["sandboxed"])
        self.assertFalse((self.workspace / ".pytest_cache").exists())
        self.assertFalse((self.workspace / "__pycache__").exists())

    def test_output_tail_strips_ansi_and_control_chars(self) -> None:
        (self.workspace / "noisy_mod.py").write_text(
            "print('\\x1b[31mred\\x1b[0m\\x00 done')\n", encoding="utf-8",
        )
        result = Evaluator(
            [{"type": "python", "module": "noisy_mod", "name": "noisy"}],
            self.workspace,
        ).run()
        self.assertEqual(result["status"], "pass")
        check = result["checks"][0]
        self.assertNotIn("\x1b", check["output_tail"])
        self.assertNotIn("\x00", check["output_tail"])
        self.assertTrue(check["output_tail_sanitized"])


if __name__ == "__main__":
    unittest.main()
