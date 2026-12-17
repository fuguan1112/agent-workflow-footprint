"""Tests for family-first run directory resolution."""

from __future__ import annotations

import shutil
import importlib.util
import sys
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

spec = importlib.util.spec_from_file_location(
    "run_layout", ROOT / "scripts" / "run_layout.py",
)
assert spec is not None and spec.loader is not None
run_layout = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run_layout
spec.loader.exec_module(run_layout)
family_for = run_layout.family_for
resolve_run_dir = run_layout.resolve_run_dir

TEMP_ROOT = ROOT / "runs" / "_tmp_run_layout"


class RunLayoutTests(unittest.TestCase):
    def setUp(self) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.root = TEMP_ROOT / uuid.uuid4().hex
        self.root.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_family_prefixes(self) -> None:
        self.assertEqual(family_for("code-repair-001-deepseek-02"), "code-repair")
        self.assertEqual(family_for("customer-tickets-003-deepseek-01"), "customer-tickets")
        self.assertEqual(family_for("dr-001-deepseek-03"), "data-reconciliation")
        self.assertEqual(family_for("data-reconciliation-002-deepseek-02"), "data-reconciliation")
        self.assertIsNone(family_for("fs-001-deepseek-01"))

    def test_family_directory_wins(self) -> None:
        family_dir = self.root / "code-repair" / "code-repair-001-deepseek-02"
        family_dir.mkdir(parents=True)
        (self.root / "code-repair-001-deepseek-02").mkdir()
        self.assertEqual(
            resolve_run_dir(self.root, "code-repair-001-deepseek-02"), family_dir,
        )

    def test_legacy_top_level_fallback(self) -> None:
        legacy = self.root / "code-repair-001-deepseek-02"
        legacy.mkdir()
        self.assertEqual(resolve_run_dir(self.root, "code-repair-001-deepseek-02"), legacy)
        smoke = self.root / "fs-001-deepseek-01"
        smoke.mkdir()
        self.assertEqual(resolve_run_dir(self.root, "fs-001-deepseek-01"), smoke)


if __name__ == "__main__":
    unittest.main()
