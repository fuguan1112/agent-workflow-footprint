"""Tests for S5.5 gate user simulators and gate trace fields."""

from __future__ import annotations

import hashlib
import json
import shutil
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

from runner.contracts import ContractError
from runner.orchestrator import run_episode
from runner.tools import ToolRuntime, build_registry
from runner.user_simulator import (
    GATE_MODES,
    GATE_POLICIES,
    LLMUser,
    ScriptedUser,
    _parse_llm_decision,
    _rng,
    evaluate_approve_if,
    policy_names,
    resolve_policy,
    sample_delay_ms,
    summarize_gate_events,
    validate_policy,
)

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def scratch(name: str):
    """Workspace-local scratch dir; the DSH sandbox blocks OS temp."""
    path = ROOT / "runs" / "_user_simulator_tests" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_artifact(workspace: Path, text: str = "ok\n") -> None:
    (workspace / "report").mkdir(parents=True, exist_ok=True)
    (workspace / "report" / "out.txt").write_text(text, encoding="utf-8")


OUT_CHECKS = [
    {"type": "file_exists", "name": "report_exists", "path": "report/out.txt"},
]


class PolicyValidationTest(unittest.TestCase):
    def test_builtin_policies_validate_with_stage_lists(self) -> None:
        self.assertEqual(policy_names(), ("lenient", "strict", "random", "human_calibrated"))
        for name in policy_names():
            policy = resolve_policy(name)
            self.assertEqual(validate_policy(policy)["version"], "1")
        strict = resolve_policy("strict")
        self.assertEqual(
            strict["approve_if"]["stages"],
            ["data_check", "analysis", "figure", "report"],
        )

    def test_validate_policy_accepts_named_check_and_stage_lists(self) -> None:
        policy = resolve_policy("lenient")
        policy["approve_if"] = {"checks": ["report_exists"], "stages": ["analysis"]}
        policy["delay_ms"] = {"distribution": "fixed", "ms": 5}
        self.assertEqual(validate_policy(policy)["delay_ms"]["ms"], 5)

    def test_validate_policy_rejects_bad_values(self) -> None:
        base = resolve_policy("lenient")
        cases = []
        for mutate in (
            lambda p: p.pop("version"),
            lambda p: p.update(approve_if={"bogus": "all"}),
            lambda p: p.update(approve_if={"checks": 3}),
            lambda p: p.update(reject_prob=1.5),
            lambda p: p.update(delay_ms=-1),
            lambda p: p.update(delay_ms={"distribution": "poisson"}),
            lambda p: p.update(max_revisions=-1),
            lambda p: p.update(feedback_style="  "),
            lambda p: p.update(seed=True),
        ):
            candidate = json.loads(json.dumps(base))
            mutate(candidate)
            cases.append(candidate)
        for candidate in cases:
            with self.assertRaises(ValueError):
                validate_policy(candidate)
        with self.assertRaises(ValueError):
            resolve_policy("missing")

    def test_sample_delay_and_rng_are_deterministic(self) -> None:
        spec = {"distribution": "lognormal", "median_ms": 80, "sigma": 0.4, "min_ms": 0, "max_ms": 400}
        first = [sample_delay_ms(spec, _rng(0, 1, "g", i)) for i in range(5)]
        second = [sample_delay_ms(spec, _rng(0, 1, "g", i)) for i in range(5)]
        self.assertEqual(first, second)
        self.assertTrue(all(0 <= value <= 400 for value in first))
        self.assertEqual(sample_delay_ms(7, _rng(0, 0, "g", 0)), 7.0)

    def test_empirical_delay_sampling_and_validation(self) -> None:
        spec = {"distribution": "empirical", "samples_ms": [0, 100, 300.5], "source": "unit"}
        first = [sample_delay_ms(spec, _rng(0, 1, "g", i)) for i in range(5)]
        second = [sample_delay_ms(spec, _rng(0, 1, "g", i)) for i in range(5)]
        self.assertEqual(first, second)
        self.assertTrue(all(value in {0.0, 100.0, 300.5} for value in first))
        bad = resolve_policy("lenient")
        bad["delay_ms"] = {"distribution": "empirical", "samples_ms": []}
        with self.assertRaises(ValueError):
            validate_policy(bad)
        bad["delay_ms"] = {"distribution": "empirical", "samples_ms": [1, -2]}
        with self.assertRaises(ValueError):
            validate_policy(bad)

    def test_human_calibrated_policy_embeds_s65_wait_samples(self) -> None:
        policy = resolve_policy("human_calibrated")
        delay = policy["delay_ms"]
        self.assertEqual(delay["distribution"], "empirical")
        self.assertEqual(len(delay["samples_ms"]), 23)
        self.assertEqual(round(sum(delay["samples_ms"]) / len(delay["samples_ms"]), 1), 68760.1)
        self.assertEqual(policy["reject_prob"], 0.25)
        self.assertEqual(policy["max_revisions"], 1)
        self.assertTrue(policy["force_policy_decision"])
        self.assertEqual(policy["approve_if"], {"checks": "none"})


class ApproveIfTest(unittest.TestCase):
    def test_checks_all_named_subset_and_missing(self) -> None:
        with scratch(self._testMethodName) as tmp:
            workspace = tmp / "workspace"
            workspace.mkdir()
            checks = OUT_CHECKS + [
                {"type": "contains", "name": "has_ok", "path": "report/out.txt", "text": "ok"},
            ]
            ok, detail = evaluate_approve_if({"checks": "all"}, checks, workspace)
            self.assertFalse(ok)
            self.assertEqual(detail["failed_checks"], ["report_exists", "has_ok"])
            write_artifact(workspace)
            ok, detail = evaluate_approve_if({"checks": "all"}, checks, workspace)
            self.assertTrue(ok, detail)
            self.assertEqual(detail["checks_total"], 2)
            ok, detail = evaluate_approve_if({"checks": ["has_ok"]}, checks, workspace)
            self.assertTrue(ok)
            ok, detail = evaluate_approve_if({"checks": ["missing_name"]}, checks, workspace)
            self.assertFalse(ok)
            self.assertEqual(detail["missing_checks"], ["missing_name"])
            ok, detail = evaluate_approve_if({"checks": "none"}, checks, workspace)
            self.assertTrue(ok)

    def test_stages_all_and_named_list(self) -> None:
        with scratch(self._testMethodName) as tmp:
            trace = tmp / "trace.jsonl"
            rows = [
                {"type": "stage_start", "stage": "data_check"},
                {"type": "stage_end", "stage": "data_check"},
                {"type": "stage_start", "stage": "analysis"},
            ]
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            ok, detail = evaluate_approve_if({"stages": ["data_check"]}, [], tmp, trace)
            self.assertTrue(ok, detail)
            ok, detail = evaluate_approve_if({"stages": ["analysis"]}, [], tmp, trace)
            self.assertFalse(ok)
            self.assertEqual(detail["missing_stages"], ["analysis"])
            ok, detail = evaluate_approve_if({"stages": "all"}, [], tmp, trace)
            self.assertFalse(ok)
            self.assertEqual(detail["missing_stages"], ["analysis"])


class ScriptedUserTest(unittest.TestCase):
    def _policy(self, name: str, **overrides) -> dict:
        policy = resolve_policy(name)
        policy["delay_ms"] = 0
        policy.update(overrides)
        return policy

    def test_lenient_approves_with_simulated_metadata(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            user = ScriptedUser(self._policy("lenient"), OUT_CHECKS, tmp, None, 0, "lenient")
            record = user.decide("pi_review", reason="done")
            self.assertEqual(record["decision"], "approve")
            self.assertEqual(record["by"], "scripted_user")
            self.assertEqual(record["gate_mode"], "scripted_user")
            self.assertEqual(record["gate_actor"], "simulator")
            self.assertTrue(record["gate_simulated"])
            self.assertEqual(record["gate_policy_id"], "lenient")
            self.assertEqual(record["request_index"], 0)
            self.assertEqual(record["revision_count_after_reject"], 0)
            self.assertIsNone(record["gate_reject_reason"])
            self.assertGreaterEqual(record["wait_ms"], 0)

    def test_failed_artifact_check_rejects_regardless_of_probability(self) -> None:
        with scratch(self._testMethodName) as tmp:
            user = ScriptedUser(self._policy("lenient"), OUT_CHECKS, tmp, None, 0, "lenient")
            record = user.decide("pi_review")
            self.assertEqual(record["decision"], "reject")
            self.assertEqual(record["gate_reject_reason"], "approve_if_checks_failed")
            self.assertEqual(record["revision_count_after_reject"], 1)
            self.assertFalse(record["approve_if_ok"])

    def test_random_policy_is_deterministic_across_instances(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = self._policy("random")
            first = ScriptedUser(policy, OUT_CHECKS, tmp, None, 7, "random")
            second = ScriptedUser(policy, OUT_CHECKS, tmp, None, 7, "random")
            seq_one = [first.decide("pi_review") for _ in range(4)]
            seq_two = [second.decide("pi_review") for _ in range(4)]
            self.assertEqual(
                [(r["decision"], r["request_index"], r["revision_count_after_reject"]) for r in seq_one],
                [(r["decision"], r["request_index"], r["revision_count_after_reject"]) for r in seq_two],
            )
            self.assertTrue(all(r["gate_mode"] == "scripted_user" for r in seq_one))
            self.assertTrue(all(r["gate_policy_id"] == "random" for r in seq_one))
            self.assertEqual([r["request_index"] for r in seq_one], [0, 1, 2, 3])

    def test_max_revisions_forces_approval(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = self._policy("lenient", reject_prob=1.0, max_revisions=2)
            user = ScriptedUser(policy, OUT_CHECKS, tmp, None, 0, "lenient")
            one = user.decide("pi_review")
            two = user.decide("pi_review")
            three = user.decide("pi_review")
            self.assertEqual([one["decision"], two["decision"], three["decision"]], ["reject", "reject", "approve"])
            self.assertEqual(one["gate_reject_reason"], "stochastic_reject")
            self.assertEqual(three["note"], "max_revisions_reached")
            self.assertIsNone(three["gate_reject_reason"])
            self.assertEqual(three["revision_count_after_reject"], 2)


class LLMUserTest(unittest.TestCase):
    def _make(self, tmp: Path, policy=None) -> LLMUser:
        return LLMUser(
            policy or resolve_policy("lenient"),
            OUT_CHECKS,
            tmp,
            None,
            0,
            "lenient",
            "Write a report.",
            {"model": "mock-model", "base_url": "http://127.0.0.1:9", "temperature": 0.1, "max_tokens": 64},
        )

    def test_llm_user_persists_prompt_hash_and_raw_response(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            user = self._make(tmp)
            response = {
                "id": "resp-1",
                "model": "mock-model",
                "choices": [{"message": {"content": "```json\n{\"decision\": \"approve\", \"note\": \"looks good\"}\n```"}}],
                "usage": {"total_tokens": 12},
            }
            with mock.patch.object(LLMUser, "_chat", return_value=response) as chat:
                record = user.decide("pi_review", reason="submitted")
            self.assertEqual(chat.call_count, 1)
            self.assertEqual(record["decision"], "approve")
            self.assertEqual(record["by"], "llm_user")
            self.assertEqual(record["gate_mode"], "llm_user")
            self.assertTrue(record["gate_simulated"])
            self.assertEqual(record["llm_model"], "mock-model")
            self.assertEqual(record["llm_temperature"], 0.1)
            self.assertEqual(len(record["prompt_sha256"]), 64)
            prompt = json.loads(chat.call_args.args[0][1]["content"])
            self.assertEqual(prompt["gate_id"], "pi_review")
            self.assertEqual(prompt["task_prompt"], "Write a report.")
            self.assertEqual(prompt["artifacts"][0]["path"], "report/out.txt")
            self.assertIn("ok", prompt["artifacts"][0]["preview"])
            saved = json.loads((tmp / "gates" / "pi_review.llm.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["raw_content"], response["choices"][0]["message"]["content"])
            self.assertEqual(saved["usage"], {"total_tokens": 12})
            self.assertEqual(saved["response_id"], "resp-1")
            self.assertEqual(saved["prompt_sha256"], record["prompt_sha256"])

    def test_llm_user_reject_and_unparseable_response(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = resolve_policy("lenient")
            policy["max_revisions"] = 5
            user = self._make(tmp, policy)
            reject = {"choices": [{"message": {"content": "{\"decision\": \"reject\", \"note\": \"redo analysis\"}"}}]}
            garbage = {"choices": [{"message": {"content": "not json at all"}}]}
            with mock.patch.object(LLMUser, "_chat", side_effect=[reject, garbage]):
                one = user.decide("pi_review")
                two = user.decide("pi_review")
            self.assertEqual(one["decision"], "reject")
            self.assertEqual(one["gate_reject_reason"], "llm_reject")
            self.assertEqual(one["note"], "redo analysis")
            self.assertEqual(two["decision"], "reject")
            self.assertEqual(two["gate_reject_reason"], "llm_unparseable_response")
            self.assertEqual(two["revision_count_after_reject"], 2)
            self.assertIsNone(_parse_llm_decision("{\"decision\": \"maybe\"}"))

    def test_llm_user_max_revisions_skips_model_call(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = resolve_policy("lenient")
            policy["max_revisions"] = 1
            user = self._make(tmp, policy)
            reject = {"choices": [{"message": {"content": "{\"decision\": \"reject\"}"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=reject) as chat:
                one = user.decide("pi_review")
                two = user.decide("pi_review")
            self.assertEqual([one["decision"], two["decision"]], ["reject", "approve"])
            self.assertEqual(two["note"], "max_revisions_reached")
            self.assertEqual(chat.call_count, 1)

    def test_llm_user_approve_if_failure_forces_reject_despite_model_approve(self) -> None:
        with scratch(self._testMethodName) as tmp:
            policy = resolve_policy("human_calibrated")
            policy["approve_if"] = {"checks": "all"}
            policy["delay_ms"] = 0
            user = self._make(tmp, policy)
            response = {"choices": [{"message": {"content": "{\"decision\": \"approve\", \"note\": \"looks fine\"}"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=response) as chat:
                record = user.decide("pi_review")
            self.assertEqual(chat.call_count, 1)
            prompt = json.loads(chat.call_args.args[0][1]["content"])
            self.assertEqual(prompt["forced_decision"], "reject")
            self.assertEqual(record["decision"], "reject")
            self.assertEqual(record["gate_reject_reason"], "approve_if_checks_failed")
            self.assertEqual(record["note"], "looks fine")
            self.assertEqual(record["forced_decision"], "reject")

    def test_llm_user_stochastic_rejection_uses_policy_roll(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = resolve_policy("human_calibrated")
            policy["reject_prob"] = 1.0
            policy["delay_ms"] = 0
            policy["max_revisions"] = 2
            user = self._make(tmp, policy)
            response = {"choices": [{"message": {"content": "{\"decision\": \"approve\", \"note\": \"fix the figure first\"}"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=response) as chat:
                record = user.decide("pi_review")
            self.assertEqual(chat.call_count, 1)
            self.assertEqual(record["decision"], "reject")
            self.assertEqual(record["gate_reject_reason"], "stochastic_reject")
            self.assertEqual(record["note"], "fix the figure first")

    def test_llm_user_force_policy_decision_overrides_model_approve_or_reject(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = resolve_policy("human_calibrated")
            policy["delay_ms"] = 0
            user = self._make(tmp, policy)
            response = {"choices": [{"message": {"content": "{\"decision\": \"reject\", \"note\": \"looks good actually\"}"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=response) as chat:
                record = user.decide("pi_review")
            self.assertEqual(chat.call_count, 1)
            prompt = json.loads(chat.call_args.args[0][1]["content"])
            self.assertEqual(prompt["forced_decision"], "approve")
            self.assertEqual(record["decision"], "approve")
            self.assertEqual(record["note"], "looks good actually")

    def test_llm_user_force_policy_approve_survives_unparseable_response(self) -> None:
        with scratch(self._testMethodName) as tmp:
            write_artifact(tmp)
            policy = resolve_policy("human_calibrated")
            policy["delay_ms"] = 0
            user = self._make(tmp, policy)
            garbage = {"choices": [{"message": {"content": "not json at all"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=garbage):
                record = user.decide("pi_review")
            self.assertEqual(record["decision"], "approve")
            self.assertEqual(record["gate_reject_reason"], None)
            self.assertEqual(record["note"], "approved")
            self.assertEqual(record["forced_decision"], "approve")


class GateModeEndToEndTest(unittest.TestCase):
    def _run(self, tmp: Path, gate_fields: dict, extra_checks=None, patch_llm: bool = False) -> tuple[dict, Path]:
        root = tmp / "case"
        initial = root / "initial"
        initial.mkdir(parents=True)
        task = {
            "task_id": "gate-sim-test-001",
            "version": "0.1",
            "family": "workflow",
            "prompt": "Write a report, ask the gate, then submit.",
            "initial_state": {"source": str(initial)},
            "tools": ["filesystem.mcp", "python.local", "stage.mark", "gate.request"],
            "plan_track": False,
            "success_check": [
                {"type": "file_exists", "name": "report_exists", "path": "report/out.txt"},
                {"type": "trace_assert", "name": "gate_opened", "event": "human_gate_open", "where": {"gate_id": "pi_review"}},
                {"type": "trace_assert", "name": "gate_approved", "event": "human_gate_decision", "where": {"decision": "approve"}},
            ] + (extra_checks or []),
            "budget": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0, "max_usd": 0.0},
            "source": "synthetic",
            "license": "CC-BY-4.0",
            "state_scope": "episode_local",
            "min_resource_tier": "T0",
        }
        task_path = root / "task.json"
        task_path.write_text(json.dumps(task), encoding="utf-8")
        script = [
            {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": "from pathlib import Path\nPath('report').mkdir(exist_ok=True)\nPath('report/out.txt').write_text('ok\\n', encoding='utf-8')\n"}},
            {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "pi_review", "timeout_s": 0}},
            {"type": "submit", "answer": "done"},
        ]
        script_path = root / "script.json"
        script_path.write_text(json.dumps(script), encoding="utf-8")
        episode = {
            "episode_id": "gate-sim-test-001-scripted",
            "task": str(task_path),
            "agent": {"kind": "scripted", "script": str(script_path)},
            "limits": {"max_steps": 10, "max_tool_calls": 10, "max_tokens": 0, "max_usd": 0.0},
            "tools": ["filesystem.mcp", "python.local", "stage.mark", "gate.request"],
            "seed": 0,
            "parallelism": 1,
            **gate_fields,
        }
        episode_path = root / "episode.json"
        episode_path.write_text(json.dumps(episode), encoding="utf-8")
        runs_dir = root / "runs"
        if patch_llm:
            reply = {"id": "r1", "choices": [{"message": {"content": "{\"decision\": \"approve\", \"note\": \"ok\"}"}}]}
            with mock.patch.object(LLMUser, "_chat", return_value=reply):
                result = run_episode(str(episode_path), runs_dir, force=True)
        else:
            result = run_episode(str(episode_path), runs_dir, force=True)
        return result, runs_dir / "gate-sim-test-001-scripted"

    def _trace(self, run_dir: Path) -> list[dict]:
        return [
            json.loads(line)
            for line in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_scripted_user_end_to_end_trace_eval_and_decision_file(self) -> None:
        with scratch(self._testMethodName) as tmp:
            result, run_dir = self._run(tmp, {"gate_mode": "scripted_user", "gate_policy_id": "lenient"})
            evaluation = result["eval"]
            self.assertEqual(evaluation["status"], "pass", evaluation.get("checks"))
            self.assertEqual(evaluation["gate_mode"], "scripted_user")
            self.assertEqual(evaluation["gate_policy_id"], "lenient")
            self.assertEqual(evaluation["gate_actor"], "simulator")
            self.assertTrue(evaluation["gate_simulated"])
            self.assertEqual(evaluation["gate_decision"], "approve")
            self.assertEqual(evaluation["rejection_count"], 0)
            self.assertEqual(evaluation["rework_tokens"], 0)
            self.assertEqual(evaluation["gate_summary"]["gate_requests"], 1)
            self.assertEqual(evaluation["gate_summary"]["approvals"], 1)
            decisions = [row for row in self._trace(run_dir) if row["type"] == "human_gate_decision"]
            self.assertEqual(len(decisions), 1)
            self.assertTrue(decisions[0]["gate_simulated"])
            self.assertEqual(decisions[0]["gate_actor"], "simulator")
            self.assertEqual(decisions[0]["request_index"], 0)
            self.assertEqual(decisions[0]["gate_decision_file"], "gates/pi_review.decision.json")
            decision_file = run_dir / "workspace" / "gates" / "pi_review.decision.json"
            self.assertTrue(decision_file.is_file())
            self.assertEqual(json.loads(decision_file.read_text(encoding="utf-8"))["decision"], "approve")
            trace_rows = self._trace(run_dir)
            start = next(row for row in trace_rows if row["type"] == "episode_start")
            self.assertEqual(start["gate_policy"]["version"], "1")
            gate_tool = next(
                row for row in trace_rows
                if row["type"] == "tool_call" and row["tool"] == "gate.request"
            )
            self.assertEqual(gate_tool["gate_mode"], "scripted_user")
            self.assertEqual(gate_tool["gate_actor"], "simulator")
            self.assertTrue(gate_tool["gate_simulated"])
            self.assertEqual(gate_tool["gate_decision"], "approve")
            self.assertEqual(gate_tool["request_index"], 0)
            self.assertTrue(gate_tool["approve_if_ok"])
            self.assertEqual(gate_tool["gate_decision_file"], "gates/pi_review.decision.json")
            meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["gate_mode"], "scripted_user")
            self.assertTrue(meta["gate_simulated"])

    def test_custom_policy_rejection_is_recorded_and_marks_eval_fail(self) -> None:
        with scratch(self._testMethodName) as tmp:
            custom = resolve_policy("lenient")
            custom["reject_prob"] = 1.0
            custom["max_revisions"] = 1
            custom["delay_ms"] = 0
            result, run_dir = self._run(tmp, {"gate_mode": "scripted_user", "gate_policy": custom})
            evaluation = result["eval"]
            self.assertEqual(evaluation["status"], "fail")
            failed = [check["name"] for check in evaluation["checks"] if not check["passed"]]
            self.assertEqual(failed, ["gate_approved"])
            self.assertEqual(evaluation["gate_policy_id"], "custom")
            self.assertEqual(evaluation["gate_decision"], "reject")
            self.assertEqual(evaluation["gate_reject_reason"], "stochastic_reject")
            self.assertEqual(evaluation["rejection_count"], 1)
            self.assertEqual(evaluation["revision_count_after_reject"], 1)
            self.assertEqual(evaluation["rework_tokens"], 0)
            self.assertEqual(evaluation["rework_llm_calls"], 0)
            self.assertEqual(evaluation["rework_tool_calls"], 0)
            self.assertEqual(evaluation["gate_summary"]["decisions"][0]["decision"], "reject")
            self.assertTrue((run_dir / "workspace" / "gates" / "pi_review.decision.json").is_file())

    def test_omitted_gate_mode_and_profile_default_to_llm_user_and_pool40(self) -> None:
        with scratch(self._testMethodName) as tmp:
            result, run_dir = self._run(tmp, {}, patch_llm=True)
            evaluation = result["eval"]
            self.assertEqual(evaluation["gate_mode"], "llm_user")
            self.assertEqual(evaluation["gate_actor"], "simulator")
            self.assertTrue(evaluation["gate_simulated"])
            self.assertEqual(evaluation["gate_decision"], "approve")
            meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["gate_mode"], "llm_user")
            self.assertEqual(meta["tool_profile"], "pool40")
            self.assertEqual(meta["tools_count"], 40)

    def test_auto_gate_mode_is_marked_auto_and_not_human(self) -> None:
        with scratch(self._testMethodName) as tmp:
            result, run_dir = self._run(tmp, {"gate_mode": "auto"})
            evaluation = result["eval"]
            self.assertEqual(evaluation["status"], "pass", evaluation.get("checks"))
            self.assertEqual(evaluation["gate_mode"], "auto")
            self.assertEqual(evaluation["gate_actor"], "auto")
            self.assertTrue(evaluation["gate_simulated"])
            self.assertIsNone(evaluation["gate_policy_id"])
            decisions = [row for row in self._trace(run_dir) if row["type"] == "human_gate_decision"]
            self.assertEqual(decisions[0]["decision"], "approve")
            self.assertEqual(decisions[0]["gate_source"], "gates/pi_review.decision.json")

    def test_llm_user_end_to_end_with_mocked_chat(self) -> None:
        with scratch(self._testMethodName) as tmp:
            fields = {
                "gate_mode": "llm_user",
                "gate_policy_id": "lenient",
                "gate_llm": {"model": "mock-model", "base_url": "http://127.0.0.1:9", "temperature": 0.0, "max_tokens": 32},
            }
            result, run_dir = self._run(tmp, fields, patch_llm=True)
            evaluation = result["eval"]
            self.assertEqual(evaluation["status"], "pass", evaluation.get("checks"))
            self.assertEqual(evaluation["gate_mode"], "llm_user")
            self.assertEqual(evaluation["gate_actor"], "simulator")
            self.assertTrue(evaluation["gate_simulated"])
            decisions = [row for row in self._trace(run_dir) if row["type"] == "human_gate_decision"]
            self.assertEqual(decisions[0]["decision"], "approve")
            self.assertEqual(decisions[0]["llm_model"], "mock-model")
            self.assertEqual(len(decisions[0]["prompt_sha256"]), 64)
            self.assertTrue((run_dir / "workspace" / "gates" / "pi_review.llm.json").is_file())
            meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["gate_wait_ms"], evaluation["gate_wait_ms"])

    def test_contract_rejects_bad_gate_mode_and_policy_id(self) -> None:
        with scratch(self._testMethodName) as tmp:
            for i, fields in enumerate((
                {"gate_mode": "robot"},
                {"gate_mode": "scripted_user", "gate_policy_id": "nope"},
                {"gate_mode": "llm_user", "gate_llm": {"temperature": 9}},
            )):
                root = tmp / f"bad-{i}"
                initial = root / "initial"
                initial.mkdir(parents=True)
                task = {
                    "task_id": "gate-contract-001",
                    "version": "0.1",
                    "family": "workflow",
                    "prompt": "x",
                    "initial_state": {"source": str(initial)},
                    "tools": ["python.local"],
                    "success_check": [{"type": "file_exists", "path": "out.txt"}],
                    "source": "synthetic",
                    "license": "CC-BY-4.0",
                    "state_scope": "episode_local",
                    "min_resource_tier": "T0",
                }
                task_path = root / "task.json"
                task_path.write_text(json.dumps(task), encoding="utf-8")
                script_path = root / "script.json"
                script_path.write_text(json.dumps([{"type": "submit", "answer": "x"}]), encoding="utf-8")
                episode = {
                    "episode_id": f"gate-contract-001-bad-{i}",
                    "task": str(task_path),
                    "agent": {"kind": "scripted", "script": str(script_path)},
                    "limits": {"max_steps": 5, "max_tool_calls": 5, "max_tokens": 0, "max_usd": 0.0},
                    "tools": ["python.local"],
                    "seed": 0,
                    "parallelism": 1,
                    **fields,
                }
                episode_path = root / "episode.json"
                episode_path.write_text(json.dumps(episode), encoding="utf-8")
                with self.assertRaises(ContractError):
                    run_episode(str(episode_path), root / "runs", force=True)

    def test_summarize_gate_events_rework_after_rejection(self) -> None:
        events = [
            {"type": "human_gate_open", "gate_id": "g", "gate_mode": "scripted_user", "gate_simulated": True},
            {"type": "human_gate_decision", "gate_id": "g", "decision": "reject", "gate_wait_ms": 10.0, "gate_reject_reason": "stochastic_reject", "revision_count_after_reject": 1},
            {"type": "llm_call", "total_tokens": 25},
            {"type": "tool_call", "tool": "python.local"},
            {"type": "human_gate_open", "gate_id": "g"},
            {"type": "human_gate_decision", "gate_id": "g", "decision": "approve", "gate_wait_ms": 20.0, "revision_count_after_reject": 1},
        ]
        summary = summarize_gate_events(events)
        self.assertEqual(summary["gate_requests"], 2)
        self.assertEqual(summary["approvals"], 1)
        self.assertEqual(summary["rejection_count"], 1)
        self.assertEqual(summary["gate_wait_ms_total"], 30.0)
        self.assertEqual(summary["gate_decision"], "approve")
        self.assertEqual(summary["rework_tokens"], 25)
        self.assertEqual(summary["rework_llm_calls"], 1)
        self.assertEqual(summary["rework_tool_calls"], 1)
        self.assertEqual(summary["gate_simulated"], True)

    def test_summarize_gate_events_counts_edit_rework_without_incrementing_rejects(self) -> None:
        events = [
            {"type": "human_gate_open", "gate_id": "g", "gate_mode": "human", "gate_simulated": False},
            {"type": "human_gate_decision", "gate_id": "g", "decision": "edit", "wait_ms": 15.0},
            {"type": "llm_call", "total_tokens": 42},
            {"type": "tool_call", "tool": "python.local"},
            {"type": "tool_call", "tool": "gate.request"},
            {"type": "human_gate_open", "gate_id": "g"},
            {"type": "human_gate_decision", "gate_id": "g", "decision": "approve", "wait_ms": 25.0},
        ]
        summary = summarize_gate_events(events)
        self.assertEqual(summary["edits"], 1)
        self.assertEqual(summary["rejection_count"], 0)
        self.assertEqual(summary["rework_tokens"], 42)
        self.assertEqual(summary["rework_llm_calls"], 1)
        self.assertEqual(summary["rework_tool_calls"], 2)


class GateAdapterModeTest(unittest.TestCase):
    def test_auto_and_scripted_decisions_are_written_to_workspace(self) -> None:
        with scratch(self._testMethodName) as tmp:
            for mode in ("auto", "scripted_user"):
                workspace = tmp / mode
                registry = build_registry(
                    workspace, None, ["gate.request"],
                    gate_options={"mode": mode, "policy_id": "lenient", "checks": OUT_CHECKS},
                )
                runtime = ToolRuntime(workspace, registry=registry)
                write_artifact(workspace)
                result = runtime.call("gate.request", {"op": "request", "gate_id": "g1", "timeout_s": 0})
                self.assertEqual(result.status, "ok", result.error)
                self.assertEqual(result.meta.get("gate_decision"), "approve")
                self.assertTrue(result.meta.get("gate_simulated"))
                self.assertEqual(result.meta.get("gate_mode"), mode)
                self.assertTrue((workspace / "gates" / "g1.decision.json").is_file())


if __name__ == "__main__":
    unittest.main()
