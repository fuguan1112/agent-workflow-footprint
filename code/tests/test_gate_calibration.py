from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from runner.user_simulator import _rng, resolve_policy, sample_delay_ms

CODE_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate_cal = _load("run_gate_calibration", CODE_ROOT / "scripts" / "run_gate_calibration.py")


class GateCalibrationTest(unittest.TestCase):
    def test_calibration_specs_are_nine_isolated_episodes(self) -> None:
        specs = gate_cal.calibration_specs()
        self.assertEqual(len(specs), 9)
        self.assertEqual(len(set(specs)), 9)
        self.assertIn(("l1-iris-001", "llm_user", 3), specs)
        for task_id, mode, seed in specs:
            run_id = gate_cal.episode_id(task_id, mode, seed)
            self.assertIn("-gatecal-", run_id)
            self.assertNotIn("-pilot-", run_id)
            self.assertNotIn("-s65-", run_id)
            self.assertTrue(run_id.endswith(f"-s{seed}-oracle"))

    def test_build_episode_uses_real_agent_and_human_calibrated_policy(self) -> None:
        for task_id, mode, seed in gate_cal.calibration_specs():
            spec = gate_cal.build_episode(task_id, mode, seed)
            self.assertEqual(spec["agent"]["kind"], "openai")
            self.assertEqual(spec["agent"]["model"], "deepseek-flash")
            self.assertEqual(spec["planner"]["model"], "deepseek-chat")
            self.assertEqual(spec["tool_profile"], "oracle")
            self.assertEqual(spec["gate_mode"], mode)
            self.assertEqual(spec["gate_policy_id"], "human_calibrated")
            self.assertEqual(spec["seed"], seed)
            self.assertEqual(spec["limits"], gate_cal.LIMITS_BY_TASK[task_id])
            if mode == "llm_user":
                self.assertEqual(spec["gate_llm"]["model"], "deepseek-chat")
                self.assertEqual(spec["gate_llm"]["temperature"], 0.0)
            else:
                self.assertNotIn("gate_llm", spec)

    def test_chosen_seeds_match_intended_first_gate_decisions(self) -> None:
        policy = resolve_policy("human_calibrated")
        for mode, seeds in gate_cal.SEEDS_BY_MODE.items():
            decisions = []
            for seed in seeds:
                rng = _rng(int(policy["seed"]), seed, "pi_review", 0)
                sample_delay_ms(policy["delay_ms"], rng)
                decisions.append("reject" if rng.random() < policy["reject_prob"] else "approve")
            self.assertEqual(tuple(decisions), gate_cal.EXPECTED_FIRST_DECISIONS[mode])
        rng = _rng(int(policy["seed"]), 3, "pi_review", 0)
        sample_delay_ms(policy["delay_ms"], rng)
        self.assertEqual("reject" if rng.random() < policy["reject_prob"] else "approve", "approve")

    def test_generated_episode_files_exist(self) -> None:
        for task_id, mode, seed in gate_cal.calibration_specs():
            path = gate_cal.episode_path(task_id, mode, seed)
            self.assertTrue(path.is_file(), path)


if __name__ == "__main__":
    unittest.main()
