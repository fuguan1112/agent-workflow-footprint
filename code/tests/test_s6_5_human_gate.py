"""Tests for S6.5 human gates, watcher helpers, collector and S9 calibration."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

from runner.contracts import validate_episode
from runner.human_gate import (
    DECISIONS,
    decision_path,
    find_consumed_decision,
    gate_decisions,
    gate_requests,
    pending_gate_requests,
    read_trace_events,
    review_artifacts,
    validate_gate_id,
    validate_operator_id,
    write_decision,
)
from runner.orchestrator import run_episode
from runner.tools import ToolRuntime, build_registry

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_s65_test", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prepare_s6_5 = load_script("prepare_s6_5")
collect_human_gate_log = load_script("collect_human_gate_log")
s9 = load_script("s9_go_nogo")


@contextmanager
def scratch(name: str):
    path = ROOT / "runs" / "_s6_5_tests" / name
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class HumanGateHelpersTest(unittest.TestCase):
    def test_write_decision_validates_and_writes_atomically(self) -> None:
        with scratch(self._testMethodName) as tmp:
            payload = write_decision(tmp, "pi_review", "reject", "H1", "缺方法说明")
            self.assertEqual(payload["decision"], "reject")
            self.assertEqual(payload["by"], "H1")
            self.assertEqual(payload["note"], "缺方法说明")
            path = decision_path(tmp, "pi_review")
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["gate_id"], "pi_review")
            for decision in ("reject", "edit"):
                with self.assertRaises(ValueError):
                    write_decision(tmp, "pi_review", decision, "H1", "   ")
            with self.assertRaises(ValueError):
                write_decision(tmp, "pi_review", "maybe", "H1", "x")
            with self.assertRaises(ValueError):
                write_decision(tmp, "pi_review", "approve", "真人姓名", "")
            with self.assertRaises(ValueError):
                write_decision(tmp, "pi_review", "approve", "H1", "x" * 2001)
            with self.assertRaises(ValueError):
                write_decision(tmp, "../bad", "approve", "H1", "")
            self.assertEqual(DECISIONS, ("approve", "reject", "edit"))
            self.assertEqual(validate_gate_id("gate-1"), "gate-1")
            self.assertEqual(validate_operator_id(" H1 "), "H1")

    def test_trace_helpers_tolerate_noise_and_track_pending(self) -> None:
        with scratch(self._testMethodName) as tmp:
            trace = tmp / "trace.jsonl"
            events = [
                {"type": "human_gate_open", "step_id": 2, "gate_id": "pi_review", "ts": "t1"},
                {"type": "human_gate_decision", "step_id": 2, "gate_id": "pi_review", "decision": "reject", "decided_at": "t2", "gate_decided_at": "t2"},
                {"type": "human_gate_open", "step_id": 5, "gate_id": "pi_review", "ts": "t3"},
            ]
            trace.write_text("\n".join(json.dumps(e) for e in events) + "\nnot-json\n", encoding="utf-8")
            parsed = read_trace_events(trace)
            self.assertEqual(len(parsed), 3)
            self.assertEqual(len(gate_requests(parsed)), 2)
            self.assertEqual(len(gate_decisions(parsed)), 1)
            pending = pending_gate_requests(parsed)
            self.assertEqual([event["step_id"] for event in pending], [5])
            consumed = find_consumed_decision(parsed, "t2")
            assert consumed is not None
            self.assertEqual(consumed["decision"], "reject")
            self.assertIsNone(find_consumed_decision(parsed, "nope"))
            self.assertEqual(read_trace_events(tmp / "missing.jsonl"), [])
            workspace = tmp / "workspace"
            (workspace / "analysis").mkdir(parents=True)
            (workspace / "figures").mkdir()
            (workspace / "report").mkdir()
            (workspace / "analysis" / "results.json").write_text("{}", encoding="utf-8")
            (workspace / "figures" / "a.svg").write_text("<svg/>", encoding="utf-8")
            (workspace / "report" / "report.md").write_text("# r", encoding="utf-8")
            names = [p.relative_to(workspace).as_posix() for p in review_artifacts(workspace)]
            self.assertEqual(names, ["analysis/results.json", "figures/a.svg", "report/report.md"])


class HumanGateAdapterTest(unittest.TestCase):
    def test_reads_archives_and_waits_for_new_decision(self) -> None:
        with scratch(self._testMethodName) as tmp:
            workspace = tmp / "workspace"
            registry = build_registry(workspace, None, ["gate.request"], gate_options={"mode": "human"})
            tools = ToolRuntime(workspace, registry=registry)

            def first_reject() -> None:
                time.sleep(0.15)
                write_decision(tmp, "g1", "reject", "H1", "需要补充图表")

            thread = threading.Thread(target=first_reject)
            thread.start()
            try:
                result = tools.call("gate.request", {"op": "request", "gate_id": "g1", "timeout_s": 5})
            finally:
                thread.join(timeout=5)
            self.assertEqual(result.status, "ok", result.error)
            payload = json.loads(result.content)
            self.assertEqual(payload["decision"], "reject")
            self.assertEqual(payload["by"], "H1")
            self.assertEqual(payload["note"], "需要补充图表")
            self.assertEqual(payload["request_index"], 0)
            self.assertEqual(payload["revision_count_after_reject"], 1)
            self.assertFalse(payload["timed_out"])
            self.assertFalse(payload["gate_simulated"])
            self.assertEqual(payload["gate_source"], "gates/decisions/g1-request-0.json")
            self.assertEqual(result.meta.get("gate_decided_by"), "H1")
            self.assertEqual(result.meta.get("gate_note"), "需要补充图表")
            self.assertFalse(result.meta.get("timed_out"))
            self.assertTrue((workspace / "gates" / "decisions" / "g1-request-0.json").is_file())
            self.assertFalse((workspace / "gates" / "g1.json").exists())
            # A re-request with no new operator file must not consume the archived reject.
            second = tools.call("gate.request", {"op": "request", "gate_id": "g1", "timeout_s": 0})
            second_payload = json.loads(second.content)
            self.assertEqual(second_payload["decision"], "pending")
            self.assertTrue(second_payload["timed_out"])
            self.assertEqual(second_payload["request_index"], 1)
            self.assertEqual(second_payload["revision_count_after_reject"], 1)
            self.assertEqual(second.meta.get("gate_decision"), "pending")
            thread2 = threading.Thread(target=lambda: (time.sleep(0.15), write_decision(tmp, "g1", "approve", "H1", "已补充")))
            thread2.start()
            try:
                third = tools.call("gate.request", {"op": "request", "gate_id": "g1", "timeout_s": 5})
            finally:
                thread2.join(timeout=5)
            third_payload = json.loads(third.content)
            self.assertEqual(third_payload["decision"], "approve")
            self.assertEqual(third_payload["request_index"], 2)
            self.assertEqual(third_payload["revision_count_after_reject"], 1)
            self.assertEqual(third_payload["gate_source"], "gates/decisions/g1-request-2.json")
            self.assertFalse(third_payload["gate_reject_reason"])


class HumanGateEndToEndTest(unittest.TestCase):
    def test_scripted_agent_reject_rework_approve_with_human_gate(self) -> None:
        with scratch(self._testMethodName) as tmp:
            case = tmp / "case"
            initial = case / "initial"
            initial.mkdir(parents=True)
            task = {
                "task_id": "human-gate-e2e-001",
                "version": "0.1",
                "family": "workflow",
                "prompt": "Write a report, ask the human gate, rework if rejected, then submit.",
                "initial_state": {"source": str(initial)},
                "tools": ["python.local", "gate.request"],
                "plan_track": False,
                "success_check": [
                    {"type": "file_exists", "name": "report_exists", "path": "report/out.txt"},
                    {"type": "trace_assert", "name": "gate_opened", "event": "human_gate_open", "where": {"gate_id": "pi_review"}},
                    {"type": "trace_assert", "name": "gate_approved", "event": "human_gate_decision", "where": {"decision": "approve"}},
                ],
                "budget": {"max_steps": 12, "max_tool_calls": 12, "max_tokens": 0, "max_usd": 0.0},
                "source": "synthetic",
                "license": "CC-BY-4.0",
                "state_scope": "episode_local",
                "min_resource_tier": "T0",
            }
            task_path = case / "task.json"
            write_json(task_path, task)
            write_code = lambda text: (
                "from pathlib import Path\n"
                "Path('report').mkdir(exist_ok=True)\n"
                f"Path('report/out.txt').write_text({text!r}, encoding='utf-8')\n"
            )
            script = [
                {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": write_code("v1")}},
                {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "pi_review", "timeout_s": 10}},
                {"type": "tool_call", "tool": "python.local", "args": {"op": "run", "code": write_code("v2")}},
                {"type": "tool_call", "tool": "gate.request", "args": {"op": "request", "gate_id": "pi_review", "timeout_s": 10}},
                {"type": "submit", "answer": "done"},
            ]
            script_path = case / "script.json"
            write_json(script_path, script)
            episode = {
                "episode_id": "human-gate-e2e-001-human",
                "task": str(task_path),
                "agent": {"kind": "scripted", "script": str(script_path)},
                "limits": {"max_steps": 12, "max_tool_calls": 12, "max_tokens": 0, "max_usd": 0.0},
                "tools": ["python.local", "gate.request"],
                "tool_profile": "oracle",
                "gate_mode": "human",
                "seed": 0,
                "parallelism": 1,
            }
            episode_path = case / "episode.json"
            write_json(episode_path, episode)
            runs_dir = case / "runs"
            run_dir = runs_dir / "human-gate-e2e-001-human"
            errors: list[str] = []

            def operator() -> None:
                try:
                    deadline = time.monotonic() + 10
                    decisions = [("reject", "图缺少说明"), ("approve", "已补充，通过")]
                    handled_steps: set[object] = set()
                    index = 0
                    while time.monotonic() < deadline and index < len(decisions):
                        events = read_trace_events(run_dir / "trace.jsonl")
                        pending = pending_gate_requests(events)
                        if pending and pending[0].get("step_id") not in handled_steps:
                            step = pending[0].get("step_id")
                            decision, note = decisions[index]
                            write_decision(run_dir, str(pending[0]["gate_id"]), decision, "H2", note)
                            handled_steps.add(step)
                            index += 1
                        else:
                            time.sleep(0.03)
                    if index != len(decisions):
                        errors.append(f"operator only handled {index} of {len(decisions)} gates")
                except Exception as exc:  # pragma: no cover - diagnostic path
                    errors.append(repr(exc))

            thread = threading.Thread(target=operator)
            thread.start()
            try:
                result = run_episode(str(episode_path), str(runs_dir), force=True)
            finally:
                thread.join(timeout=12)
            self.assertEqual(errors, [])
            self.assertEqual(result["status"], "submitted", result.get("error"))
            evaluation = result["eval"]
            self.assertEqual(evaluation["status"], "pass", evaluation.get("checks"))
            self.assertEqual(evaluation["gate_mode"], "human")
            self.assertEqual(evaluation["gate_actor"], "human")
            self.assertFalse(evaluation["gate_simulated"])
            self.assertEqual(evaluation["gate_decision"], "approve")
            self.assertEqual(evaluation["rejection_count"], 1)
            events = read_trace(run_dir / "trace.jsonl")
            opens = [e for e in events if e["type"] == "human_gate_open"]
            decisions = [e for e in events if e["type"] == "human_gate_decision"]
            self.assertEqual([e["decision"] for e in decisions], ["reject", "approve"])
            self.assertEqual(opens[0]["step_id"], decisions[0]["step_id"])
            self.assertEqual(decisions[0]["by"], "H2")
            self.assertEqual(decisions[0]["note"], "图缺少说明")
            self.assertEqual(decisions[0]["request_index"], 0)
            self.assertEqual(decisions[0]["revision_count_after_reject"], 1)
            self.assertEqual(decisions[0]["gate_source"], "gates/decisions/pi_review-request-0.json")
            self.assertTrue(decisions[0]["decided_at"])
            self.assertEqual(decisions[1]["request_index"], 1)
            self.assertEqual(decisions[1]["gate_source"], "gates/decisions/pi_review-request-1.json")
            gate_tools = [e for e in events if e["type"] == "tool_call" and e.get("tool") == "gate.request"]
            self.assertEqual(len(gate_tools), 2)
            self.assertEqual(gate_tools[0]["gate_decided_by"], "H2")
            self.assertEqual(gate_tools[0]["gate_note"], "图缺少说明")
            self.assertFalse(gate_tools[0]["timed_out"])
            for index in (0, 1):
                archived = run_dir / "workspace" / "gates" / "decisions" / f"pi_review-request-{index}.json"
                self.assertTrue(archived.is_file())
            self.assertFalse((run_dir / "workspace" / "gates" / "pi_review.json").exists())
            workflow = json.loads((run_dir / "workflow.json").read_text(encoding="utf-8"))
            nodes = [n for n in workflow.get("nodes", []) if n.get("kind") == "gate_wait"]
            self.assertEqual(len(nodes), 2)
            self.assertEqual(nodes[0].get("note"), "图缺少说明")
            self.assertEqual(nodes[1].get("note"), "已补充，通过")
            self.assertEqual(nodes[0].get("by"), "H2")
            self.assertEqual(nodes[1].get("by"), "H2")


class CollectHumanGateLogTest(unittest.TestCase):
    def _write_run(self, runs_root: Path, run_id: str) -> None:
        run_dir = runs_root / run_id
        run_dir.mkdir(parents=True)
        events = [
            {"type": "episode_start", "ts": "2026-12-17T00:00:00+00:00"},
            {"type": "human_gate_open", "step_id": 2, "gate_id": "pi_review", "reason": "请审批", "timeout_s": 600, "gate_mode": "human", "gate_simulated": False, "ts": "2026-12-17T00:00:01+00:00"},
            {"type": "human_gate_decision", "step_id": 2, "gate_id": "pi_review", "decision": "reject", "by": "H1", "note": "缺方法", "decided_at": "2026-12-17T00:00:02+00:00", "gate_decided_by": "H1", "gate_note": "缺方法", "gate_decided_at": "2026-12-17T00:00:02+00:00", "wait_ms": 1200.0, "timed_out": False, "request_index": 0, "revision_count_after_reject": 1, "gate_source": "gates/decisions/pi_review-request-0.json", "gate_reject_reason": "human_reject", "gate_simulated": False, "ts": "2026-12-17T00:00:02+00:00"},
            {"type": "llm_call", "step_id": 3, "total_tokens": 100},
            {"type": "tool_call", "step_id": 4, "tool": "python.local"},
            {"type": "human_gate_open", "step_id": 5, "gate_id": "pi_review", "reason": "请复审", "timeout_s": 600, "gate_mode": "human", "gate_simulated": False, "ts": "2026-12-17T00:00:05+00:00"},
            {"type": "human_gate_decision", "step_id": 5, "gate_id": "pi_review", "decision": "approve", "by": "H1", "note": "通过", "decided_at": "2026-12-17T00:00:06+00:00", "gate_decided_by": "H1", "gate_note": "通过", "gate_decided_at": "2026-12-17T00:00:06+00:00", "wait_ms": 800.0, "timed_out": False, "request_index": 1, "gate_source": "gates/decisions/pi_review-request-1.json", "gate_simulated": False, "ts": "2026-12-17T00:00:06+00:00"},
            {"type": "episode_end", "ts": "2026-12-17T00:00:07+00:00"},
        ]
        (run_dir / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        write_json(run_dir / "run_meta.json", {
            "gate_mode": "human", "gate_simulated": False, "task_id": "l1-penguins-001", "status": "pass",
            "model": "deepseek-flash", "agent": "openai", "tool_profile": "oracle", "steps": 6,
            "tool_calls": 5, "llm_calls": 3, "tokens": 1000, "rework_tokens": 100,
            "rework_llm_calls": 1, "rework_tool_calls": 1, "rejection_count": 1, "gate_wait_ms": 2000,
            "gate_decision": "approve",
        })
        write_json(run_dir / "eval.json", {
            "status": "pass", "score": 1.0, "gate_mode": "human", "gate_decision": "approve",
            "task_id": "l1-penguins-001",
        })

    def test_collects_human_runs_and_ignores_scripted(self) -> None:
        with scratch(self._testMethodName) as tmp:
            runs_root = tmp / "runs"
            self._write_run(runs_root, "l1-penguins-001-s65-H1-01")
            scripted_dir = runs_root / "l1-penguins-001-gate-lenient-s0"
            scripted_dir.mkdir(parents=True)
            write_json(scripted_dir / "run_meta.json", {"gate_mode": "scripted_user", "gate_decision": "approve"})
            write_json(scripted_dir / "eval.json", {"status": "pass", "gate_mode": "scripted_user"})
            smoke_dir = runs_root / "l1-penguins-001-scripted-01"
            smoke_dir.mkdir(parents=True)
            write_json(smoke_dir / "run_meta.json", {
                "gate_mode": "human", "gate_simulated": False, "gate_decision": "approve",
                "agent": {"kind": "scripted"},
            })
            write_json(smoke_dir / "eval.json", {"status": "pass", "gate_mode": "human"})
            (smoke_dir / "trace.jsonl").write_text("", encoding="utf-8")
            out = tmp / "analysis" / "human_gate_log.json"
            code = collect_human_gate_log.main(["--runs-root", str(runs_root), "--out", str(out)])
            self.assertEqual(code, 0)
            log = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(log["schema_version"], "human_gate_log.v1")
            self.assertEqual([run["run_id"] for run in log["runs"]], ["l1-penguins-001-s65-H1-01"])
            run = log["runs"][0]
            self.assertEqual(run["task_id"], "l1-penguins-001")
            self.assertEqual(run["approver"], "H1")
            self.assertEqual(run["trial"], "01")
            self.assertEqual(run["gate_requests"], 2)
            self.assertEqual(run["gate_decisions"], 2)
            self.assertEqual(run["rejection_count"], 1)
            self.assertEqual(run["gates"][0]["note"], "缺方法")
            self.assertEqual(run["gates"][0]["by"], "H1")
            self.assertEqual(run["gates"][0]["rework_after_reject"]["llm_calls"], 1)
            self.assertEqual(run["gates"][0]["rework_after_reject"]["tokens"], 100)
            self.assertTrue(run["gates"][0]["rework_after_reject"]["window_complete"])
            self.assertEqual(run["gates"][0]["rework_after_reject"]["end_reason"], "next_gate_open")
            self.assertEqual(run["issues"], [])
            summary = log["summary"]
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["runs"], 1)
            self.assertEqual(summary["gates"], 2)
            self.assertEqual(summary["decisions"], 2)
            self.assertEqual(summary["decision_counts"], {"approve": 1, "reject": 1, "edit": 0})
            self.assertEqual(summary["reject_rate"], 0.5)
            self.assertEqual(summary["mean_wait_ms"], 1000.0)
            self.assertEqual(summary["max_wait_ms"], 1200.0)
            self.assertEqual(summary["by_approver"]["H1"]["runs"], 1)
            self.assertEqual(summary["by_task"]["l1-penguins-001"]["reject"], 1)

    def test_collects_edit_rework_from_trace_even_if_old_meta_zero(self) -> None:
        with scratch(self._testMethodName) as tmp:
            runs_root = tmp / "runs"
            run_dir = runs_root / "l1-iris-001-s65-H1-01"
            run_dir.mkdir(parents=True)
            events = [
                {"type": "human_gate_open", "step_id": 1, "gate_id": "pi_review", "gate_mode": "human", "gate_simulated": False, "ts": "2026-12-17T00:00:01+00:00"},
                {"type": "human_gate_decision", "step_id": 1, "gate_id": "pi_review", "decision": "edit", "by": "H1", "note": "refine", "wait_ms": 500.0, "timed_out": False, "ts": "2026-12-17T00:00:02+00:00"},
                {"type": "llm_call", "step_id": 2, "total_tokens": 250},
                {"type": "tool_call", "step_id": 3, "tool": "python.local"},
                {"type": "human_gate_open", "step_id": 4, "gate_id": "pi_review", "gate_mode": "human", "gate_simulated": False, "ts": "2026-12-17T00:00:03+00:00"},
                {"type": "human_gate_decision", "step_id": 4, "gate_id": "pi_review", "decision": "approve", "by": "H1", "note": "ok", "wait_ms": 300.0, "timed_out": False, "ts": "2026-12-17T00:00:04+00:00"},
                {"type": "episode_end", "ts": "2026-12-17T00:00:05+00:00"},
            ]
            (run_dir / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            write_json(run_dir / "run_meta.json", {
                "gate_mode": "human", "gate_simulated": False, "task_id": "l1-iris-001", "status": "pass",
                "rework_tokens": 0, "rework_llm_calls": 0, "rework_tool_calls": 0, "rejection_count": 0,
            })
            write_json(run_dir / "eval.json", {"status": "pass", "score": 1.0, "gate_mode": "human", "task_id": "l1-iris-001"})
            out = tmp / "analysis" / "human_gate_log.json"
            self.assertEqual(collect_human_gate_log.main(["--runs-root", str(runs_root), "--out", str(out)]), 0)
            log = json.loads(out.read_text(encoding="utf-8"))
            run = log["runs"][0]
            self.assertEqual(run["rework_tokens"], 250)
            self.assertEqual(run["rework_llm_calls"], 1)
            self.assertEqual(run["rework_tool_calls"], 1)
            self.assertEqual(run["gates"][0]["rework_after_edit"]["tokens"], 250)
            self.assertEqual(run["gates"][0]["rework_after_decision"]["tokens"], 250)


class PrepareS65Test(unittest.TestCase):
    def test_build_episode_uses_real_models_and_human_gate(self) -> None:
        for task_id, approver, trial in (
            ("l1-penguins-001", "H1", 1),
            ("l1-iris-001", "H2", 3),
        ):
            episode = prepare_s6_5.build_episode(task_id, approver, trial)
            self.assertEqual(episode["episode_id"], f"{task_id}-s65-{approver}-{trial:02d}")
            self.assertEqual(episode["gate_mode"], "human")
            self.assertNotIn("gate_policy_id", episode)
            self.assertNotIn("gate_llm", episode)
            self.assertEqual(episode["agent"]["kind"], "openai")
            self.assertEqual(episode["agent"]["model"], "deepseek-flash")
            self.assertEqual(episode["agent"]["api_key_env"], "DEEPSEEK_API_KEY")
            self.assertEqual(episode["planner"]["model"], "deepseek-chat")
            self.assertTrue(episode["planner"]["enabled"])
            self.assertEqual(episode["tool_profile"], "oracle")
            self.assertEqual(episode["seed"], 0)
            expected_tokens = 1200000 if task_id == "l1-penguins-001" else 1000000
            self.assertEqual(episode["limits"]["max_tokens"], expected_tokens)
            for key in ("gate_policy_id", "gate_policy", "gate_llm"):
                self.assertNotIn(key, episode)
            validate_episode(episode)
        with self.assertRaises(ValueError):
            prepare_s6_5.build_episode("l1-unknown-001", "H1", 1)
        with self.assertRaises(ValueError):
            prepare_s6_5.build_episode("l1-penguins-001", "not an id", 1)
        with self.assertRaises(ValueError):
            prepare_s6_5.build_episode("l1-penguins-001", "H1", 0)

    def test_generate_writes_twelve_configs_and_does_not_overwrite(self) -> None:
        with scratch(self._testMethodName) as tmp:
            out_dir = tmp / "episodes"
            paths = prepare_s6_5.generate(out_dir=out_dir)
            self.assertEqual(len(paths), 12)
            self.assertEqual(len({path.name for path in paths}), 12)
            self.assertTrue(all(path.is_file() for path in paths))
            self.assertIn("l1-penguins-001-s65-H1-01.yaml", {path.name for path in paths})
            first = paths[0]
            original = first.read_text(encoding="utf-8")
            first.write_text(original + "\n", encoding="utf-8")
            prepare_s6_5.generate(out_dir=out_dir)
            self.assertEqual(first.read_text(encoding="utf-8"), original + "\n")
            prepare_s6_5.generate(out_dir=out_dir, force=True)
            self.assertEqual(first.read_text(encoding="utf-8"), original)


class S9HumanCalibrationTest(unittest.TestCase):
    def _sample(self, runs_root: Path, run_id: str, mode: str, decision: str, rework: float) -> None:
        run_dir = runs_root / run_id
        payload = {
            "gate_mode": mode,
            "gate_simulated": mode != "human",
            "gate_decision": decision,
            "rejection_count": 1 if decision == "reject" else 0,
            "rework_tokens": rework,
            "rework_llm_calls": 1 if rework else 0,
            "rework_tool_calls": 1 if rework else 0,
            "gate_wait_ms": 100.0,
            "task_id": "l1-penguins-001",
            "agent": {"kind": "openai"},
            "llm_calls": 5,
        }
        write_json(run_dir / "run_meta.json", payload)
        write_json(run_dir / "eval.json", {**payload, "status": "pass", "score": 1.0})

    def _log(self, runs_root: Path, *, complete: bool = True) -> None:
        write_json(runs_root / "analysis" / "human_gate_log.json", {
            "schema_version": "human_gate_log.v1",
            "runs": [{"run_id": "l1-penguins-001-s65-H1-01", "gates": [{"gate_id": "pi_review", "decision": "approve"}]}],
            "summary": {"complete": complete, "runs": 1, "gates": 1, "decisions": 1},
        })

    def test_comparable_human_and_simulated_baselines_pass(self) -> None:
        with scratch(self._testMethodName) as tmp:
            runs_root = tmp / "runs"
            self._sample(runs_root, "l1-penguins-001-s65-H1-01", "human", "approve", 0.0)
            # A human-mode scripted/smoke run without an S6.5 id must not enter calibration.
            self._sample(runs_root, "l1-penguins-001-scripted-01", "human", "reject", 0.0)
            self._sample(runs_root, "l1-penguins-001-pilot-s0-oracle", "scripted_user", "approve", 0.0)
            self._sample(runs_root, "l1-penguins-001-llmuser-lenient-s0", "llm_user", "approve", 0.0)
            self._log(runs_root)
            analysis = s9.analyze_simulated_user({"rows": []}, runs_root)
            self.assertEqual(analysis["status"], "pass", analysis.get("note"))
            self.assertTrue(analysis["checks"]["human_calibration_s6_5_present"])
            self.assertTrue(analysis["checks"]["human_gate_log_present"])
            self.assertTrue(analysis["checks"]["human_gate_log_complete"])
            self.assertTrue(analysis["checks"]["comparable_reject_and_rework_across_modes"])
            self.assertEqual(analysis["human_decided_runs"], 1)
            self.assertEqual(analysis["human_gate_log_gate_entries"], 1)
            self.assertEqual(len(analysis["comparisons"]), 2)
            for comparison in analysis["comparisons"]:
                self.assertTrue(comparison["comparable"], comparison)
                self.assertEqual(comparison["reason"], "ok")
            self.assertEqual(analysis["samples_by_mode"]["human"]["runs"], 1)
            self.assertEqual(analysis["samples_by_mode"]["human"]["decided_runs"], 1)
            self.assertIn("小样本", analysis["note"])

    def test_human_reject_rate_outside_baseline_fails(self) -> None:
        with scratch(self._testMethodName) as tmp:
            runs_root = tmp / "runs"
            self._sample(runs_root, "l1-penguins-001-s65-H1-01", "human", "reject", 0.0)
            self._sample(runs_root, "l1-penguins-001-pilot-s0-oracle", "scripted_user", "approve", 0.0)
            self._sample(runs_root, "l1-penguins-001-llmuser-lenient-s0", "llm_user", "approve", 0.0)
            self._log(runs_root)
            analysis = s9.analyze_simulated_user({"rows": []}, runs_root)
            self.assertEqual(analysis["status"], "fail", analysis.get("note"))
            self.assertFalse(analysis["checks"]["comparable_reject_and_rework_across_modes"])
            reasons = {c["reason"] for c in analysis["comparisons"]}
            self.assertEqual(reasons, {"reject_rate_diff_too_large"})

    def test_human_samples_without_log_are_not_checked(self) -> None:
        with scratch(self._testMethodName) as tmp:
            runs_root = tmp / "runs"
            self._sample(runs_root, "l1-penguins-001-s65-H1-01", "human", "approve", 0.0)
            analysis = s9.analyze_simulated_user({"rows": []}, runs_root)
            self.assertEqual(analysis["status"], "not_checked")
            self.assertFalse(analysis["checks"]["human_calibration_s6_5_present"])
            self.assertFalse(analysis["checks"]["human_gate_log_present"])


if __name__ == "__main__":
    unittest.main()
