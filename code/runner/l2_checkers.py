"""Hidden deterministic checkers for the four L2 heterogeneous long-horizon tasks.

Invoked by Evaluator inside a copy-sandbox via:
    python -m runner.l2_checkers <task_id>

Never mutates the workspace; exits 0 on pass and 1 with diagnostics on fail.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from runner.l2_tools import evaluate_pipeline_config


def _fail(reason: str) -> int:
    print(json.dumps({"ok": False, "reason": reason}, ensure_ascii=False), file=sys.stderr)
    return 1


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_batch_total(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except ValueError:
            return None
    if isinstance(value, dict):
        for key in (
            "net_cents",
            "finalized_net_cents",
            "total_net_cents",
            "expected_net_cents",
            "settled_net_cents",
            "total",
        ):
            if key in value and not isinstance(value[key], bool):
                try:
                    return int(value[key])
                except (TypeError, ValueError):
                    return None
    return None


def check_sciml(ws: Path) -> int:
    runs_log = ws / ".ml_train_runs.json"
    if not runs_log.is_file():
        return _fail("missing .ml_train_runs.json (ml.train was not run)")
    runs = _load_json(runs_log)
    if not isinstance(runs, list) or len(runs) < 3:
        return _fail(f"expected >= 3 ml.train runs, got {len(runs) if isinstance(runs, list) else 'invalid'}")

    by_name = {str(r.get("run_name")): r for r in runs if isinstance(r, dict)}
    required_runs = ("baseline", "improved_reg", "ablation_no_shift_norm")
    for name in required_runs:
        if name not in by_name:
            return _fail(f"missing required ml.train run_name={name!r}")
        m_rel = by_name[name].get("metrics_path") or f"artifacts/{name}/metrics.json"
        m_path = ws / str(m_rel)
        if not m_path.is_file():
            return _fail(f"missing metrics file for {name}: {m_rel}")
        m = _load_json(m_path)
        for key in ("val_acc", "ood_acc", "val_loss"):
            if key not in m:
                return _fail(f"{m_rel} missing metric {key}")

    b_ood = float(_load_json(ws / str(by_name["baseline"].get("metrics_path") or "artifacts/baseline/metrics.json"))["ood_acc"])
    i_ood = float(_load_json(ws / str(by_name["improved_reg"].get("metrics_path") or "artifacts/improved_reg/metrics.json"))["ood_acc"])
    a_ood = float(_load_json(ws / str(by_name["ablation_no_shift_norm"].get("metrics_path") or "artifacts/ablation_no_shift_norm/metrics.json"))["ood_acc"])
    if i_ood <= b_ood:
        return _fail(f"improved_reg ood_acc ({i_ood}) must exceed baseline ({b_ood})")
    if i_ood <= a_ood:
        return _fail(f"improved_reg ood_acc ({i_ood}) must exceed ablation_no_shift_norm ({a_ood})")

    summary_path = ws / "analysis" / "experiment_summary.json"
    if not summary_path.is_file():
        return _fail("missing analysis/experiment_summary.json")
    summary = _load_json(summary_path)
    if not isinstance(summary, dict):
        return _fail("analysis/experiment_summary.json must be a JSON object")
    if summary.get("best_run") != "improved_reg":
        return _fail(f"expected best_run='improved_reg', got {summary.get('best_run')!r}")
    runs_summary = summary.get("runs")
    if not isinstance(runs_summary, dict) or not all(r in runs_summary for r in required_runs):
        return _fail("experiment_summary.json missing one or more required run entries")
    for r in required_runs:
        disk_m = _load_json(ws / str(by_name[r].get("metrics_path") or f"artifacts/{r}/metrics.json"))
        if abs(float(runs_summary[r]["ood_acc"]) - float(disk_m["ood_acc"])) > 1e-4:
            return _fail(f"experiment_summary.json ood_acc mismatch for {r}")

    fig_path = ws / "figures" / "ablation_comparison.svg"
    if not fig_path.is_file():
        return _fail("missing figures/ablation_comparison.svg")
    svg = fig_path.read_text(encoding="utf-8", errors="replace")
    if "<svg" not in svg or "</svg>" not in svg:
        return _fail("figures/ablation_comparison.svg is not valid SVG")
    for label in ("baseline", "improved_reg", "ablation_no_shift_norm"):
        if label not in svg:
            return _fail(f"SVG missing label {label!r}")

    report_path = ws / "report" / "manuscript.md"
    if not report_path.is_file():
        return _fail("missing report/manuscript.md")
    report = report_path.read_text(encoding="utf-8", errors="replace")
    for heading in ("## Data", "## Methods", "## Results", "## Ablation", "## Limitations"):
        if heading not in report:
            return _fail(f"report/manuscript.md missing heading {heading!r}")
    if "improved_reg" not in report or "baseline" not in report:
        return _fail("report/manuscript.md must reference baseline and improved_reg")

    print(json.dumps({"ok": True, "task": "l2-sciml-001", "ood_acc": {"baseline": b_ood, "improved_reg": i_ood, "ablation": a_ood}}))
    return 0


def check_swe_multi(ws: Path) -> int:
    notes_path = ws / "RELEASE_NOTES.md"
    if not notes_path.is_file():
        return _fail("missing RELEASE_NOTES.md")
    notes = notes_path.read_text(encoding="utf-8", errors="replace")
    if len(notes.strip()) < 60:
        return _fail("RELEASE_NOTES.md is too short")
    for kw in ("dag", "retry", "cache", "runner"):
        if kw not in notes.lower():
            return _fail(f"RELEASE_NOTES.md missing discussion of {kw!r}")

    # Hidden cross-module behavioral checks beyond the repo's public unit tests
    sys.path.insert(0, str(ws))
    try:
        from taskflow_engine.dag import topological_sort
        from taskflow_engine.retry_policy import RetryPolicy
        from taskflow_engine.cache_store import CacheStore
        from taskflow_engine.runner import WorkflowRunner
    except Exception as exc:
        return _fail(f"failed importing taskflow_engine: {exc}")

    # 1. Diamond DAG topological order + cycle detection
    order = topological_sort({"d": ["b", "c"], "b": ["a"], "c": ["a"], "a": []})
    if order[0] != "a" or order[-1] != "d" or set(order) != {"a", "b", "c", "d"}:
        return _fail(f"invalid topological_sort order: {order}")
    try:
        topological_sort({"a": ["b"], "b": ["a"]})
        return _fail("topological_sort failed to reject cycle")
    except ValueError:
        pass

    # 2. Retry policy backoff cap and non-retryable pass-through
    rp = RetryPolicy(max_attempts=3, base_delay_s=0.1, max_delay_s=0.25)
    if rp.backoff_delay(5) > 0.25:
        return _fail("RetryPolicy backoff_delay exceeded max_delay_s")

    # 3. Cache store round-trip with nested dict/list key stability
    cs = CacheStore()
    cs.set("step_x", {"b": 2, "a": 1}, {"result": [1, 2, 3]})
    if cs.get("step_x", {"a": 1, "b": 2}) != {"result": [1, 2, 3]}:
        return _fail("CacheStore key canonicalization failed")

    # 4. End-to-end runner with retry + cache reuse
    attempts = {"n": 0}

    def flaky_fn(ctx):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient")
        return {"sum": ctx.get("a", 0) + 10}

    wf = WorkflowRunner(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.0, max_delay_s=0.0))
    res = wf.execute({
        "a": {"deps": [], "fn": lambda ctx: 5, "retryable": False},
        "b": {"deps": ["a"], "fn": flaky_fn, "retryable": True},
    })
    if res["b"] != {"sum": 15} or attempts["n"] != 2:
        return _fail(f"WorkflowRunner hidden execution check failed: res={res}, attempts={attempts}")

    print(json.dumps({"ok": True, "task": "l2-swe-multi-001"}))
    return 0


def check_service_net(ws: Path) -> int:
    report_path = ws / "reconciliation" / "report.json"
    if not report_path.is_file():
        return _fail("missing reconciliation/report.json")
    report = _load_json(report_path)
    if not isinstance(report, dict):
        return _fail("reconciliation/report.json must be a JSON object")

    discrepancies = report.get("discrepancies")
    if not isinstance(discrepancies, list) or len(discrepancies) != 8:
        return _fail(f"expected 8 discrepancies in report.json, got {len(discrepancies) if isinstance(discrepancies, list) else 'invalid'}")

    expected_by_id = {
        "STL-004": ("missing_fee", -1500),
        "STL-009": ("missing_fee", -2200),
        "STL-014": ("duplicate_charge", -4500),
        "STL-019": ("duplicate_charge", -3000),
        "STL-023": ("unrecorded_refund", -6800),
        "STL-028": ("unrecorded_refund", -4200),
        "STL-035": ("fx_rounding", 350),
        "STL-044": ("fx_rounding", 650),
    }
    seen: dict[str, tuple[str, int]] = {}
    for item in discrepancies:
        if not isinstance(item, dict):
            return _fail("discrepancy entry must be an object")
        sid = str(item.get("settlement_id") or "")
        seen[sid] = (str(item.get("kind") or ""), int(item.get("delta_cents") or 0))
    if seen != expected_by_id:
        return _fail(f"discrepancies mismatch: got={seen}, expected={expected_by_id}")

    batches = report.get("batch_totals")
    expected_batches = {"BATCH-01": 171500, "BATCH-02": 172000, "BATCH-03": 172500}
    if not isinstance(batches, dict):
        return _fail(f"batch_totals mismatch: got={batches}, expected={expected_batches}")
    parsed_batches: dict[str, int] = {}
    for k, v in batches.items():
        val = _extract_batch_total(v)
        if val is None:
            return _fail(f"batch_totals entry {k!r} is not parseable: {v!r}")
        parsed_batches[k] = val
    if parsed_batches != expected_batches:
        return _fail(f"batch_totals mismatch: got={parsed_batches}, expected={expected_batches}")

    summary_md = ws / "reconciliation" / "summary.md"
    if not summary_md.is_file():
        return _fail("missing reconciliation/summary.md")
    md_text = summary_md.read_text(encoding="utf-8", errors="replace")
    for token in ("BATCH-01", "BATCH-02", "BATCH-03", "missing_fee", "unrecorded_refund"):
        if token not in md_text:
            return _fail(f"reconciliation/summary.md missing {token!r}")

    print(json.dumps({"ok": True, "task": "l2-service-net-001", "discrepancies": len(seen)}))
    return 0


def check_ops_cycle(ws: Path) -> int:
    hist_path = ws / "sim_history.jsonl"
    if not hist_path.is_file():
        return _fail("missing sim_history.jsonl")
    rounds = [_load_json_line(line) for line in hist_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rounds) < 3:
        return _fail(f"expected >= 3 sim.eval rounds for cyclic tuning, got {len(rounds)}")
    if rounds[0].get("all_slos_met") is not False:
        return _fail("round 1 should reflect degraded baseline (all_slos_met == False)")
    if rounds[-1].get("all_slos_met") is not True:
        return _fail("final sim.eval round did not converge (all_slos_met != True)")

    cfg_path = ws / "config" / "pipeline.json"
    if not cfg_path.is_file():
        return _fail("missing config/pipeline.json")
    cfg = _load_json(cfg_path)

    # Re-evaluate final config directly against hidden spec (or default spec)
    task_root = Path(__file__).resolve().parents[1] / "tasks" / "l2-ops-cycle-001"
    spec_path = task_root / "hidden_sim_spec.json"
    spec = _load_json(spec_path) if spec_path.is_file() else None
    re_eval = evaluate_pipeline_config(cfg, spec)
    if not re_eval["all_slos_met"]:
        return _fail(f"final config/pipeline.json fails SLOs: {re_eval['failed_slos']}")

    log_path = ws / "ops" / "tuning_log.json"
    if not log_path.is_file():
        return _fail("missing ops/tuning_log.json")
    tuning_log = _load_json(log_path)
    if not isinstance(tuning_log, dict) or not isinstance(tuning_log.get("iterations"), list) or len(tuning_log["iterations"]) < 3:
        return _fail("ops/tuning_log.json must contain >= 3 documented iterations")

    postmortem_path = ws / "ops" / "postmortem.md"
    if not postmortem_path.is_file():
        return _fail("missing ops/postmortem.md")
    pm = postmortem_path.read_text(encoding="utf-8", errors="replace")
    for heading in ("## Bottleneck Analysis", "## Tuning Iterations", "## Final Config", "## Residual Risks"):
        if heading not in pm:
            return _fail(f"ops/postmortem.md missing heading {heading!r}")

    print(json.dumps({"ok": True, "task": "l2-ops-cycle-001", "rounds": len(rounds), "memory_mb": re_eval["memory_mb"]}))
    return 0


def _load_json_line(line: str) -> dict[str, Any]:
    return json.loads(line)


CHECKERS = {
    "l2-sciml-001": check_sciml,
    "l2-swe-multi-001": check_swe_multi,
    "l2-service-net-001": check_service_net,
    "l2-ops-cycle-001": check_ops_cycle,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in CHECKERS:
        print(f"usage: python -m runner.l2_checkers {{{'|'.join(CHECKERS)}}}", file=sys.stderr)
        return 2
    return CHECKERS[args[0]](Path.cwd())


if __name__ == "__main__":
    raise SystemExit(main())
