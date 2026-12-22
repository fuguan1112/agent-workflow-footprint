"""Tests for the S7 pilot report and workflow/load figures."""

from __future__ import annotations

import importlib.util
import json
import shutil
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pilot_report_script", ROOT / "scripts" / "pilot_report.py")
assert spec is not None and spec.loader is not None
pilot_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot_report)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_trace(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")


def make_node(node_id: str, kind: str, **fields) -> dict:
    base = {
        "id": node_id, "kind": kind, "seq": 1, "step_id": 1, "parent_id": None, "stage": None,
        "tool": None, "model": None, "phase": None, "status": "ok", "start_ts": None,
        "duration_ms": 0.0, "active_ms": 0.0, "wait_ms": None, "latency_ms": 0.0,
        "ttft_ms": None, "prompt_tokens": None, "completion_tokens": None,
        "cached_tokens": None, "total_tokens": None, "schema_chars": None, "tools_count": None,
        "error": "", "gate_id": None, "gate_decision": None, "gate_simulated": None,
    }
    base.update(fields)
    return base


def make_workflow(episode_id: str, profile: str, tokens: int, stage_analysis_tokens: int, extra_tool: bool = False) -> dict:
    nodes = [
        make_node("plan-1", "plan", seq=2, step_id=0, model="deepseek-chat", phase="plan", duration_ms=100.0, ttft_ms=20.0, prompt_tokens=60, completion_tokens=40, cached_tokens=20, total_tokens=100),
        make_node("l1", "llm_call", seq=3, step_id=1, parent_id="plan-1", stage="data_check", model="deepseek-flash", phase="exec", duration_ms=500.0, ttft_ms=100.0, prompt_tokens=200, completion_tokens=100, cached_tokens=100, total_tokens=300),
        make_node("l2", "llm_call", seq=4, step_id=2, parent_id="l1", stage="analysis", model="deepseek-flash", phase="exec", duration_ms=800.0, ttft_ms=200.0, prompt_tokens=400, completion_tokens=300, cached_tokens=300, total_tokens=stage_analysis_tokens),
        make_node("n1", "tool_call", seq=5, step_id=2, parent_id="l1", stage="analysis", tool="python.local", duration_ms=50.0, latency_ms=50.0),
    ]
    if extra_tool:
        nodes.append(make_node("n2", "tool_call", seq=6, step_id=2, parent_id="n1", stage="analysis", tool="mock.alpha", duration_ms=10.0, latency_ms=10.0))
    nodes.append(make_node("g1", "gate_wait", seq=7, step_id=3, parent_id="n1", duration_ms=5.0, wait_ms=5.0, gate_id="pi_review", gate_decision="approve", gate_simulated=True))
    edges = [{"from": "plan-1", "to": "l1", "type": "parent"}, {"from": "l1", "to": "l2", "type": "parent"}, {"from": "l1", "to": "n1", "type": "parent"}, {"from": "n1", "to": "g1", "type": "gate_wait"}]
    return {
        "schema": "workflow.v1",
        "nodes": nodes,
        "edges": edges,
        "summary": {
            "episode_id": episode_id, "tool_profile": profile, "model": "deepseek-flash", "status": "submitted",
            "tokens": tokens, "plan_tokens": 100, "exec_tokens": tokens - 100,
            "steps": 4, "tool_calls": len([n for n in nodes if n["kind"] == "tool_call"]), "llm_calls": 2,
            "node_count": len(nodes), "edge_count": len(edges), "gate_mode": "scripted_user",
            "gate_simulated": True, "gate_decision": "approve", "gate_wait_ms": 5.0, "tools_count": 4 if profile == "oracle" else 20,
        },
        "derived": {
            "depth": 4, "max_width": 2, "gate_wait_ratio": 0.02,
            "critical_path": {"duration_ms": 950.0, "node_ids": ["plan-1", "l1", "l2"]},
            "stage_spans": [
                {"stage": "data_check", "start_seq": 3, "end_seq": 3, "duration_ms": 500.0, "status": "closed"},
                {"stage": "analysis", "start_seq": 4, "end_seq": 5, "duration_ms": 800.0, "status": "closed"},
            ],
        },
    }


def make_run(run_dir: Path, *, status: str, profile: str, tokens: int, stage_analysis_tokens: int, seed: int = 0, error_class: str | None = None, extra_tool: bool = False) -> None:
    episode_id = run_dir.name
    task = "l1-alpha-001"
    eval_payload = {
        "episode_id": episode_id, "status": status, "score": 1.0 if status == "pass" else 0.0,
        "plan_alignment": {
            "plan_relation": "diverged" if status != "error" else "undefined",
            "plan_coverage": 0.75 if profile == "oracle" and status != "error" else (1.0 if status != "error" else 0.0),
            "depth_ratio": 2.0 if profile == "oracle" else 1.2,
            "order_violations": 1 if profile == "oracle" else 0,
            "unplanned_tool_calls": 4 if profile == "oracle" else 2,
            "unmatched_plan_steps": 1, "plan_nodes": 4, "exec_nodes": 6,
        },
        "error": "budget exhausted" if status == "error" else None,
    }
    write_json(run_dir / "eval.json", eval_payload)
    meta = {
        "episode_id": episode_id, "tool_profile": profile, "seed": seed, "seed_sent": True,
        "tokens": tokens,
        "tools_distractors": ["mock.alpha"] if profile == "pool20" else [],
        "gate_mode": "scripted_user", "gate_simulated": True,
    }
    if error_class:
        meta["error_class"] = error_class
    write_json(run_dir / "run_meta.json", meta)
    if status != "error":
        write_json(run_dir / "workflow.json", make_workflow(episode_id, profile, tokens, stage_analysis_tokens, extra_tool=extra_tool))
    events = [
        {"type": "tool_call", "seq": 5, "tool": "python.local", "args": {"op": "run"}, "status": "ok"},
        {"type": "tool_call", "seq": 7, "tool": "python.local", "args": {"op": "run"}, "status": "ok"},
        {"type": "tool_call", "seq": 8, "tool": "python.local", "args": {"op": "bad"}, "status": "error", "error": "boom"},
        {"type": "stage_start", "stage": "analysis"},
        {"type": "stage_start", "stage": "analysis"},
        {"type": "plan", "parse_retries": 1},
    ]
    if status == "error":
        events.append({"type": "error", "error_class": error_class or "budget"})
    write_trace(run_dir / "trace.jsonl", events)
    if status != "error":
        plan = {
            "steps": [
                {"id": "s1", "tool": "filesystem.mcp", "depends_on": []},
                {"id": "s2", "tool": "python.local", "depends_on": ["s1"]},
            ],
            "edges": [["s1", "s2"]],
        }
        write_json(run_dir / "plan.json", plan)


class PilotReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = ROOT / "runs" / "_report_tests" / self._testMethodName
        shutil.rmtree(self.root, ignore_errors=True)
        (self.root / "runs").mkdir(parents=True)
        self.runs_root = self.root / "runs"

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def build_fixture(self) -> None:
        make_run(self.runs_root / "l1-alpha-001-pilot-s0-oracle", status="pass", profile="oracle", tokens=700, stage_analysis_tokens=700)
        make_run(self.runs_root / "l1-alpha-001-pilot-s0-pool20", status="fail", profile="pool20", tokens=500, stage_analysis_tokens=500, extra_tool=True)
        make_run(self.runs_root / "l1-alpha-001-pilot-s1-oracle", status="error", profile="oracle", tokens=300, stage_analysis_tokens=0, seed=1, error_class="budget")

    def test_aggregation_separates_status_and_traceable_ids(self) -> None:
        self.build_fixture()
        report = pilot_report.load_report(self.runs_root, pattern="l1-*-pilot-s*-*")
        summary = report["summary"]
        self.assertEqual(summary["total_runs"], 3)
        self.assertEqual(summary["by_status"], {"error": 1, "fail": 1, "pass": 1})
        oracle = summary["by_profile"]["oracle"]
        self.assertEqual(oracle["runs"], 2)
        self.assertEqual(oracle["pass"], 1)
        self.assertEqual(oracle["error"], 1)
        self.assertEqual(oracle["tokens_mean_success"], 700)
        self.assertEqual(oracle["pass_rate_overall"], 0.5)
        self.assertEqual(oracle["pass_rate_valid"], 1.0)
        self.assertEqual(oracle["goodput_success_per_million_tokens"], 1000.0)
        pool = summary["by_profile"]["pool20"]
        self.assertEqual(pool["fail"], 1)
        self.assertIsNone(pool["tokens_mean_success"])
        self.assertEqual(pool["goodput_success_per_million_tokens"], 0.0)
        self.assertEqual(report["summary"]["deviation"]["valid_runs"], 2)
        self.assertEqual(report["summary"]["deviation"]["nontrivial_diverged_runs"], 1)
        self.assertEqual(report["summary"]["deviation"]["nontrivial_diverged_ratio"], 0.5)
        error_row = next(row for row in report["rows"] if row["status"] == "error")
        self.assertEqual(error_row["error_class"], "budget")
        oracle_rows = [row for row in report["rows"] if row["profile"] == "oracle" and row["status"] == "pass"]
        self.assertEqual(oracle_rows[0]["run_id"], "l1-alpha-001-pilot-s0-oracle")
        stage = report["load"]["by_stage"]["oracle"]
        self.assertTrue(any(item["stage"] == "analysis" and item["run_ids"] == ["l1-alpha-001-pilot-s0-oracle"] for item in stage))
        requests = report["load"]["by_request"]["oracle"]
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["run_ids"], ["l1-alpha-001-pilot-s0-oracle"])
        self.assertEqual(report["summary"]["tool_profile_stats"]["pool20"]["distractor_tool_calls"], 1)
        self.assertEqual(report["summary"]["tool_profile_stats"]["pool20"]["distractor_call_ratio"], 0.5)

    def test_rework_buckets_and_traceability(self) -> None:
        self.build_fixture()
        report = pilot_report.load_report(self.runs_root, pattern="l1-*-pilot-s*-*")
        counts = report["summary"]["rework_reason_counts"]
        self.assertGreaterEqual(counts.get("repeated_execution", 0), 3)
        self.assertEqual(counts.get("tool_error"), 3)
        self.assertEqual(counts.get("stage_reopen"), 3)
        self.assertEqual(counts.get("plan_parse_retry"), 3)
        self.assertTrue(all(event.get("run_id") for event in report["rework_events"]))
        self.assertEqual(report["summary"]["rework_execution_total"], report["summary"]["rework_total"])
        self.assertEqual(report["summary"]["rework_interaction_total"], 0)
        self.assertEqual(report["summary"]["rework_by_layer"]["interaction"]["count"], 0)
        self.assertTrue(all(event.get("layer") == "execution" for event in report["rework_events"]))

    def test_rework_layers_split_execution_and_interaction(self) -> None:
        run_dir = self.runs_root / "l1-alpha-001-pilot-s0-oracle"
        make_run(run_dir, status="pass", profile="oracle", tokens=700, stage_analysis_tokens=700)
        events = [
            {"type": "tool_call", "seq": 1, "tool": "python.local", "args": {"op": "run"}, "status": "error", "error": "boom"},
            {"type": "human_gate_decision", "seq": 2, "gate_id": "pi_review", "decision": "reject", "gate_reject_reason": "fix_methods"},
            {"type": "plan", "parse_retries": 1},
        ]
        write_trace(run_dir / "trace.jsonl", events)
        report = pilot_report.load_report(self.runs_root, pattern="l1-*-pilot-s*-*")
        summary = report["summary"]
        self.assertEqual(summary["rework_execution_total"], 2)
        self.assertEqual(summary["rework_interaction_total"], 1)
        self.assertEqual(summary["rework_by_layer"]["execution"]["reason_counts"].get("tool_error"), 1)
        self.assertEqual(summary["rework_by_layer"]["execution"]["reason_counts"].get("plan_parse_retry"), 1)
        self.assertEqual(summary["rework_by_layer"]["interaction"]["reason_counts"], {"gate_rejection": 1})
        self.assertEqual(summary["rework_by_layer"]["interaction"]["runs_with_rework"], 1)
        row = report["rows"][0]
        self.assertEqual(row["rework_execution_count"], 2)
        self.assertEqual(row["rework_interaction_count"], 1)
        self.assertEqual(row["rework_interaction_reasons"], {"gate_rejection": 1})
        layers = {event["reason"]: event["layer"] for event in report["rework_events"]}
        self.assertEqual(layers["tool_error"], "execution")
        self.assertEqual(layers["plan_parse_retry"], "execution")
        self.assertEqual(layers["gate_rejection"], "interaction")

    def test_outputs_deterministic_and_svgs_valid(self) -> None:
        self.build_fixture()
        report = pilot_report.load_report(self.runs_root, pattern="l1-*-pilot-s*-*")
        out_a = self.root / "out_a"
        out_b = self.root / "out_b"
        pilot_report.write_outputs(report, out_a)
        pilot_report.write_outputs(report, out_b)
        for name in ["pilot_report.json", "pilot_report.md", "fig1_plan_vs_execution.svg", "fig2_stage_waterfall.svg", "fig3_rework_deviation.svg", "fig4_load_profile.svg"]:
            self.assertTrue((out_a / name).is_file(), name)
            self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(), name)
        for name in ["fig1_plan_vs_execution.svg", "fig2_stage_waterfall.svg", "fig3_rework_deviation.svg", "fig4_load_profile.svg"]:
            xml = ET.fromstring((out_a / name).read_text(encoding="utf-8"))
            self.assertEqual(xml.tag, "{http://www.w3.org/2000/svg}svg")
        parsed = json.loads((out_a / "pilot_report.json").read_text(encoding="utf-8"))
        self.assertEqual(parsed["representative"]["run_id"], "l1-alpha-001-pilot-s0-oracle")
        self.assertIn("pilot_report.json", (out_a / "pilot_report.md").read_text(encoding="utf-8"))

    def test_representative_override_and_empty_report(self) -> None:
        self.build_fixture()
        report = pilot_report.load_report(self.runs_root, pattern="l1-*-pilot-s*-*", representative="l1-alpha-001-pilot-s0-pool20")
        self.assertEqual(report["representative"]["run_id"], "l1-alpha-001-pilot-s0-pool20")
        self.assertTrue(report["representative"]["selection_reason"].startswith("显式"))
        empty_root = self.root / "empty"
        empty_root.mkdir()
        empty = pilot_report.load_report(empty_root, pattern="nothing-*")
        self.assertEqual(empty["summary"]["total_runs"], 0)
        out = self.root / "empty_out"
        pilot_report.write_outputs(empty, out)
        for name in ["fig1_plan_vs_execution.svg", "fig2_stage_waterfall.svg", "fig3_rework_deviation.svg", "fig4_load_profile.svg"]:
            ET.fromstring((out / name).read_text(encoding="utf-8"))
        rc = pilot_report.main(["--runs-root", str(empty_root), "--pattern", "nothing-*", "--output-dir", str(out)])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
