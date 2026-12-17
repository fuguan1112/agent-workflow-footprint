"""S5 structural tests: 12 scripted comparisons and differential probe summaries."""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
S5_TASKS = ("l1-penguins-001", "l1-iris-001", "l1-swe-001", "l1-swe-002")
PROFILE_SUFFIX = {"oracle": "scripted-01", "pool20": "scripted-pool20", "pool40": "scripted-pool40"}
PROFILES = ("oracle", "pool20", "pool40")


def episode_file_for(task_id: str, profile: str) -> str:
    # The original S1 Penguins oracle episode file predates the -scripted-01 suffix.
    if task_id == "l1-penguins-001" and profile == "oracle":
        return f"{task_id}-scripted"
    return f"{task_id}-{PROFILE_SUFFIX[profile]}"


spec = importlib.util.spec_from_file_location(
    "probe_tool_differential", CODE_ROOT / "scripts" / "probe_tool_differential.py",
)
assert spec is not None and spec.loader is not None
probe_tool_differential = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe_tool_differential)


class S5ScriptedEpisodeTests(unittest.TestCase):
    def test_twelve_episodes_match_task_tools_and_scripts(self) -> None:
        seen_ids: set[str] = set()
        for task_id in S5_TASKS:
            task = json.loads(
                (CODE_ROOT / "tasks" / task_id / "task.json").read_text(encoding="utf-8")
            )
            for profile in PROFILES:
                with self.subTest(task_id=task_id, profile=profile):
                    episode_id = f"{task_id}-{PROFILE_SUFFIX[profile]}"
                    episode_file = episode_file_for(task_id, profile)
                    self.assertNotIn(episode_id, seen_ids)
                    seen_ids.add(episode_id)
                    episode_path = CODE_ROOT / "episodes" / f"{episode_file}.yaml"
                    self.assertTrue(episode_path.is_file())
                    episode = json.loads(episode_path.read_text(encoding="utf-8"))
                    self.assertEqual(episode["episode_id"], episode_id)
                    self.assertEqual(episode["task"], f"tasks/{task_id}/task.json")
                    self.assertEqual(episode.get("tool_profile", "oracle"), profile)
                    self.assertEqual(episode["tools"], task["tools"])
                    self.assertEqual(episode["agent"]["kind"], "scripted")
                    script_path = CODE_ROOT / "episodes" / Path(episode["agent"]["script"]).name
                    self.assertTrue(script_path.is_file())
                    actions = json.loads(script_path.read_text(encoding="utf-8"))
                    self.assertEqual(actions[0]["type"], "plan")
                    self.assertEqual(actions[-1]["type"], "submit")
                    stage_ops: list[tuple[str, str]] = []
                    for action in actions:
                        if action.get("type") != "tool_call" or action.get("tool") != "stage.mark":
                            continue
                        args = action.get("args") or {}
                        stage_ops.append((str(args.get("op")), str(args.get("stage"))))
                    starts = {name for op, name in stage_ops if op == "start"}
                    ends = {name for op, name in stage_ops if op == "end"}
                    self.assertEqual(starts, ends)
                    self.assertTrue(starts)
        self.assertEqual(len(seen_ids), 12)


class DifferentialProbeSummaryTests(unittest.TestCase):
    def _group(self, profile: str, est: int, warm: bool = True) -> dict:
        return {
            "group_id": f"l1-iris-001-{profile}",
            "task_id": "l1-iris-001",
            "profile": profile,
            "tools_count": {"oracle": 4, "pool20": 20, "pool40": 40}[profile],
            "schema_chars": {"oracle": 1837, "pool20": 5901, "pool40": 11252}[profile],
            "schema_tokens_est": est,
            "warm_cache_hit_all": warm,
            "runs": {
                "auto_cold": {"prompt_tokens": est + 86, "ttft_ms": 300.0},
                "none": {"prompt_tokens": 86},
                "auto_warm_max1": [{"cached_tokens": 128, "ttft_ms": None}] * 3,
                "auto_warm_ttft": {"cached_tokens": 128, "ttft_ms": 200.0},
            },
        }

    def test_pool40_within_ten_percent_and_warm_cache(self) -> None:
        s3 = {"prompt_tokens_delta": 3012, "schema_tokens_est_40": 2871}
        groups = [
            self._group("oracle", 687),
            self._group("pool20", 1640),
            self._group("pool40", 2943),
        ]
        summary = probe_tool_differential.summarize_probe(groups, s3)
        self.assertEqual(summary["group_count"], 3)
        self.assertTrue(summary["warm_cache_hit_all"])
        self.assertTrue(summary["pool40_within_10pct_vs_s3_prompt_delta"])
        self.assertTrue(summary["pool40_within_10pct_vs_s3_schema_est"])
        row = summary["rows"][2]
        self.assertAlmostEqual(row["vs_s3_prompt_delta_pct"], -2.291, places=3)
        self.assertEqual(row["warm_max1_cached_tokens"], [128, 128, 128])

    def test_out_of_band_and_missing_cache_fail_acceptance(self) -> None:
        s3 = {"prompt_tokens_delta": 3012, "schema_tokens_est_40": 2871}
        groups = [
            self._group("oracle", 687),
            self._group("pool20", 1640),
            self._group("pool40", 3500),
        ]
        summary = probe_tool_differential.summarize_probe(groups, s3)
        self.assertFalse(summary["pool40_within_10pct_vs_s3_prompt_delta"])
        self.assertFalse(summary["pool40_within_10pct_vs_s3_schema_est"])
        self.assertTrue(summary["warm_cache_hit_all"])
        groups[2] = self._group("pool40", 2943, warm=False)
        summary = probe_tool_differential.summarize_probe(groups, s3)
        self.assertFalse(summary["warm_cache_hit_all"])
        self.assertTrue(summary["pool40_within_10pct_vs_s3_prompt_delta"])

    def test_probe_targets_match_four_s5_tasks(self) -> None:
        self.assertEqual(tuple(probe_tool_differential.TASKS), S5_TASKS)


if __name__ == "__main__":
    unittest.main()
