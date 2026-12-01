"""Smoke test for the A-stage scripted episode (stdlib unittest)."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path

from runner.orchestrator import run_episode

ROOT = Path(__file__).resolve().parents[1]


class ScriptedSmokeTest(unittest.TestCase):
    def test_scripted_episode_passes_and_writes_contracts(self) -> None:
        runs_dir = ROOT / "runs" / "_smoke"
        shutil.rmtree(runs_dir, ignore_errors=True)
        result = run_episode("episodes/fs-001-scripted.yaml", runs_dir, force=True)

        self.assertEqual(result["status"], "submitted")
        self.assertEqual(result["eval"]["status"], "pass")

        run_dir = runs_dir / "fs-001-scripted-01"
        for name in ("trace.jsonl", "eval.json", "plan.json", "run_meta.json"):
            self.assertTrue((run_dir / name).is_file(), name)

        trace = [
            json.loads(line)
            for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(trace[0]["type"], "episode_start")
        self.assertEqual(trace[1]["type"], "plan")
        self.assertEqual(trace[-1]["type"], "episode_end")
        tool_calls = [row for row in trace if row["type"] == "tool_call"]
        self.assertEqual(len(tool_calls), 3)
        self.assertTrue(all(row["exec_mode"] == "local_deterministic" for row in tool_calls))

        shutil.rmtree(runs_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
