"""Regression tests for the default episode budget."""

from __future__ import annotations

import unittest

from runner.orchestrator import DEFAULT_LIMITS, _int_limit, _merge_limits


class DefaultLimitsTests(unittest.TestCase):
    def test_defaults_match_common_task_budgets(self) -> None:
        self.assertEqual(DEFAULT_LIMITS["max_steps"], 20)
        self.assertEqual(DEFAULT_LIMITS["max_tool_calls"], 25)
        self.assertEqual(_int_limit({}, "max_steps", 20), 20)
        self.assertEqual(_int_limit({}, "max_tool_calls", 25), 25)

    def test_explicit_episode_limits_still_win(self) -> None:
        limits, sources = _merge_limits(None, {"max_steps": 6})
        self.assertEqual(limits["max_steps"], 6)
        self.assertEqual(sources["max_steps"], "episode")


if __name__ == "__main__":
    unittest.main()
