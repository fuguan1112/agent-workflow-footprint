"""S9 Go/No-Go checks for the L1 pilot (section 6 of the plan).

Reads the S7 pilot report, S3 calibration, S5 differential probe, and
available simulated-user runs. Writes deterministic JSON and Markdown under
runs/analysis/. No figures, no new model calls. Every number is traceable to
an input file and, where applicable, to run_ids.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

RUNS_ROOT = CODE_ROOT / "runs"
ANALYSIS_DIR = RUNS_ROOT / "analysis"
REPORT_PATH = ANALYSIS_DIR / "pilot_report.json"
CALIBRATION_DIR = RUNS_ROOT / "_calibration"
SCHEMA_VERSION = "s9_go_nogo.v1"
EXPECTED_PROFILES = ("oracle", "pool20", "pool40")


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _latest(directory: Path, pattern: str, exclude_prefix: str = "_") -> Path | None:
    candidates = sorted(p for p in directory.glob(pattern) if not p.name.startswith(exclude_prefix))
    return candidates[-1] if candidates else None


def find_inputs(runs_root: Path = RUNS_ROOT, report_path: Path | None = None) -> dict[str, Any]:
    report_path = report_path or (runs_root / "analysis" / "pilot_report.json")
    calibration_dir = runs_root / "_calibration"
    return {
        "report": report_path,
        "calibration": _latest(calibration_dir, "calibration_*.json"),
        "probe": _latest(calibration_dir, "schema_probe_*.json"),
        "runs_root": runs_root,
    }


def analyze_workflow(report: dict[str, Any]) -> dict[str, Any]:
    rows = [r for r in (report.get("rows") or []) if isinstance(r, dict)]
    valid = [r for r in rows if r.get("status") in {"pass", "fail"}]
    errors = [r for r in rows if r.get("status") == "error"]
    deviations = []
    for r in valid:
        if r.get("plan_relation") != "diverged":
            continue
        coverage = _num(r.get("plan_coverage")) or 0.0
        depth_ratio = _num(r.get("depth_ratio")) or 0.0
        order_violations = _num(r.get("order_violations")) or 0.0
        if coverage < 0.8 or depth_ratio > 1.5 or order_violations > 0:
            deviations.append(r.get("run_id"))
    deviation_ratio = len(deviations) / len(valid) if valid else None
    reason_counts = Counter()
    for r in valid:
        reasons = r.get("rework_reasons")
        if isinstance(reasons, dict):
            for name, count in reasons.items():
                reason_counts[str(name)] += int(_num(count) or 0)
    total_rework = sum(reason_counts.values())
    top3 = sum(count for _, count in reason_counts.most_common(3))
    top3_coverage = top3 / total_rework if total_rework else None
    gate_runs = [r for r in valid if r.get("gate_simulated") is True]
    nonzero_gate = [r.get("run_id") for r in gate_runs if (_num(r.get("gate_wait_ms")) or 0.0) > 0]
    gate_waits = [_num(r.get("gate_wait_ms")) for r in gate_runs if _num(r.get("gate_wait_ms")) is not None]
    gate_mean = sum(gate_waits) / len(gate_waits) if gate_waits else None
    checks = {
        "deviation_ratio_ge_0_6": deviation_ratio is not None and deviation_ratio >= 0.6,
        "rework_classes_ge_3": len(reason_counts) >= 3,
        "rework_top3_coverage_ge_0_8": top3_coverage is not None and top3_coverage >= 0.8,
        "nonzero_simulated_gate_wait": len(nonzero_gate) > 0,
    }
    status = "pass" if all(checks.values()) else "fail"
    return {
        "status": status,
        "checks": checks,
        "valid_runs": len(valid),
        "error_runs": len(errors),
        "deviation_runs": len(deviations),
        "deviation_ratio": deviation_ratio,
        "deviation_run_ids": deviations,
        "error_run_ids": [r.get("run_id") for r in errors],
        "rework_counts": dict(sorted(reason_counts.items())),
        "rework_total": total_rework,
        "rework_top3_coverage": top3_coverage,
        "gate_simulated_runs": len(gate_runs),
        "gate_nonzero_wait_runs": len(nonzero_gate),
        "gate_nonzero_wait_run_ids": nonzero_gate,
        "gate_wait_ms_mean": round(gate_mean, 3) if gate_mean is not None else None,
        "note": "Non-trivial deviation = plan_relation diverged and (coverage<0.8 or depth_ratio>1.5 or order_violations>0); valid runs are pass/fail only.",
    }


def analyze_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    rows = ((calibration.get("summary") or {}).get("rows") or [])
    by_size = {int(r["size"]): r for r in rows if isinstance(r, dict) and "size" in r}
    row0 = by_size.get(0)
    row40 = by_size.get(40)
    p0 = _num((row0 or {}).get("cold_prompt_tokens")) or 0.0
    p40 = _num((row40 or {}).get("cold_prompt_tokens")) or 0.0
    ratio = p40 / p0 if p0 else None
    warm_ratios: dict[str, float] = {}
    warm_failures: list[str] = []
    ttft_stratified = True
    for size in sorted(by_size):
        row = by_size[size]
        if int(row.get("tools_count") or 0) <= 0:
            continue
        prompt = row.get("prompt_tokens") or []
        cached = row.get("cached_tokens") or []
        if len(prompt) < 2 or len(cached) < 2 or not prompt[1]:
            warm_failures.append("size_%d_missing_repeats" % size)
            continue
        hit = float(cached[1]) / float(prompt[1])
        warm_ratios[str(size)] = round(hit, 4)
        if hit < 0.5:
            warm_failures.append("size_%d_warm_hit_below_0_5" % size)
        if row.get("cold_ttft_ms") is None or row.get("warm_ttft_ms") is None:
            ttft_stratified = False
    checks = {
        "prompt_40_to_0_ratio_ge_3": ratio is not None and ratio >= 3.0,
        "warm_cache_hit_ge_0_5_all_tool_sizes": bool(warm_ratios) and not warm_failures,
        "ttft_first_vs_cache_hit_reported": ttft_stratified,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "prompt_tokens_size_0": p0,
        "prompt_tokens_size_40": p40,
        "prompt_40_to_0_ratio": round(ratio, 3) if ratio is not None else None,
        "warm_cache_hit_ratios_by_size": warm_ratios,
        "warm_failures": warm_failures,
        "ttft_stratified": ttft_stratified,
        "sizes": [
            {
                "size": int(r.get("size")),
                "tools_count": r.get("tools_count"),
                "schema_chars": r.get("schema_chars"),
                "cold_prompt_tokens": r.get("cold_prompt_tokens"),
                "cached_tokens": r.get("cached_tokens"),
                "cold_ttft_ms": r.get("cold_ttft_ms"),
                "warm_ttft_ms": r.get("warm_ttft_ms"),
            }
            for r in sorted(rows, key=lambda x: int(x.get("size", 0)))
        ],
        "note": "Warm TTFT is reported separately from first-request TTFT; cache hits are not claimed to make TTFT lower. Engine-side KV/TTFT replay (S8) was not run.",
    }


def _scripted_runs(runs_root: Path) -> dict[str, Any]:
    groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(runs_root.glob("l1-*-scripted-*")):
        if not path.is_dir() or path.name.endswith("_test"):
            continue
        name = path.name
        if name.endswith("-scripted-01"):
            task = name[: -len("-scripted-01")]
            profile = "oracle"
        else:
            match = re.match(r"^(?P<task>l1-.+)-scripted-(?P<profile>pool20|pool40)$", name)
            if not match:
                continue
            task = match.group("task")
            profile = match.group("profile")
        run_meta = _read_json(path / "run_meta.json") or {}
        evaluation = _read_json(path / "eval.json") or {}
        groups[task][profile] = {
            "run_id": name,
            "status": evaluation.get("status"),
            "steps": run_meta.get("steps"),
            "tool_calls": run_meta.get("tool_calls"),
            "llm_calls": run_meta.get("llm_calls"),
            "tools_count": run_meta.get("tools_count"),
        }
    comparisons = []
    complete = bool(groups)
    for task in sorted(groups):
        profiles = groups[task]
        missing = [p for p in EXPECTED_PROFILES if p not in profiles]
        steps = {profiles[p].get("steps") for p in EXPECTED_PROFILES if p in profiles}
        tools = {profiles[p].get("tool_calls") for p in EXPECTED_PROFILES if p in profiles}
        all_pass = all(profiles[p].get("status") == "pass" for p in EXPECTED_PROFILES if p in profiles)
        no_llm = all(profiles[p].get("llm_calls") == 0 for p in EXPECTED_PROFILES if p in profiles)
        same_calls = len(steps) == 1 and len(tools) == 1
        if missing or not all_pass or not no_llm or not same_calls:
            complete = False
        comparisons.append({
            "task_id": task,
            "profiles": sorted(profiles),
            "missing_profiles": missing,
            "steps_identical": len(steps) == 1,
            "tool_calls_identical": len(tools) == 1,
            "all_pass": all_pass,
            "llm_calls_zero": no_llm,
            "runs": [profiles[p] for p in EXPECTED_PROFILES if p in profiles],
        })
    return {"task_groups": len(groups), "complete": complete, "comparisons": comparisons}


def analyze_separation(report: dict[str, Any], probe: dict[str, Any], scripted: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary") or {}
    by_profile = summary.get("by_profile") or {}
    profile_fields = {}
    separation_reported = True
    for profile in ("oracle", "pool20"):
        entry = by_profile.get(profile) or {}
        fields = {
            "pass_rate_overall": entry.get("pass_rate_overall"),
            "pass_rate_valid": entry.get("pass_rate_valid"),
            "tokens_mean_success": entry.get("tokens_mean_success"),
            "goodput_success_per_million_tokens": entry.get("goodput_success_per_million_tokens"),
            "tokens_mean_all": entry.get("tokens_mean_all"),
        }
        profile_fields[profile] = fields
        if fields["pass_rate_overall"] is None or fields["tokens_mean_success"] is None or fields["goodput_success_per_million_tokens"] is None:
            separation_reported = False
    probe_summary = probe.get("summary") or {}
    probe_rows = probe_summary.get("rows") or []
    declaration_tax = []
    for row in probe_rows:
        if not isinstance(row, dict):
            continue
        auto_tokens = _num(row.get("auto_prompt_tokens"))
        none_tokens = _num(row.get("none_prompt_tokens"))
        if auto_tokens is None or none_tokens is None:
            continue
        declaration_tax.append({
            "group_id": row.get("group_id"),
            "task_id": row.get("task_id"),
            "profile": row.get("profile"),
            "declaration_tokens": auto_tokens - none_tokens,
            "warm_cache_hit_all": row.get("warm_cache_hit_all"),
        })
    checks = {
        "llm_separation_reported": separation_reported,
        "scripted_arm_complete": bool(scripted.get("complete")),
        "probe_has_12_groups": probe_summary.get("group_count") == 12,
        "probe_warm_cache_hit_all": probe_summary.get("warm_cache_hit_all") is True,
        "probe_pool40_matches_s3": probe_summary.get("pool40_within_10pct_vs_s3_prompt_delta") is True and probe_summary.get("pool40_within_10pct_vs_s3_schema_est") is True,
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "llm_profile_fields": profile_fields,
        "scripted": scripted,
        "declaration_tax": declaration_tax,
        "probe_group_count": probe_summary.get("group_count"),
        "note": "Scripted arm reports schema declaration tax only (no LLM success rate); LLM arm reports pass rate, conditional tokens on successful runs, and goodput per million tokens separately.",
    }


def analyze_tool_utilization(report: dict[str, Any]) -> dict[str, Any]:
    stats = (report.get("summary") or {}).get("tool_profile_stats") or {}
    pool = stats.get("pool20") or {}
    oracle = stats.get("oracle") or {}
    tool_calls = _num(pool.get("tool_calls")) or 0.0
    measurable = all(k in pool for k in ("distractor_tool_calls", "distractor_call_ratio", "invalid_tool_calls", "invalid_call_ratio")) and tool_calls > 0
    distractor_ratio = _num(pool.get("distractor_call_ratio"))
    invalid_ratio = _num(pool.get("invalid_call_ratio"))
    warning = bool(measurable and ((distractor_ratio is not None and distractor_ratio < 0.05) or not (pool.get("distractor_tool_calls") or 0)))
    status = "pass_with_warning" if (measurable and warning) else ("pass" if measurable else "fail")
    return {
        "status": status,
        "checks": {
            "pool20_distractor_and_invalid_rates_measurable": measurable,
            "distractor_call_ratio_at_least_5pct": bool(distractor_ratio is not None and distractor_ratio >= 0.05),
        },
        "pool20": {k: pool.get(k) for k in ("runs", "tool_calls", "distractor_tool_calls", "distractor_call_ratio", "invalid_tool_calls", "invalid_call_ratio", "tools_count_mean")},
        "oracle": {k: oracle.get(k) for k in ("runs", "tool_calls", "distractor_tool_calls", "distractor_call_ratio", "invalid_tool_calls", "invalid_call_ratio", "tools_count_mean")},
        "warning": warning,
        "note": "Distractor and invalid call rates are measurable, but low distractor usage means the pool20 manipulation is weak on behavior; schema tax is reported separately.",
    }


def analyze_simulated_user(report: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    rows = [r for r in (report.get("rows") or []) if isinstance(r, dict) and r.get("status") in {"pass", "fail"}]
    s6_gate_rows = [r for r in rows if r.get("gate_mode") == "scripted_user"]
    s6_decisions = Counter(str(r.get("gate_decision")) for r in s6_gate_rows if r.get("gate_decision") is not None)
    samples = []
    for prefix, pattern in (("gate_policy", "l1-*-gate-*"), ("llm_user", "l1-*-llmuser-*")):
        for path in sorted(runs_root.glob(pattern)):
            if not path.is_dir():
                continue
            run_meta = _read_json(path / "run_meta.json") or {}
            evaluation = _read_json(path / "eval.json") or {}
            mode = run_meta.get("gate_mode") or evaluation.get("gate_mode")
            if not mode:
                continue
            samples.append({
                "sample": prefix,
                "run_id": path.name,
                "gate_mode": mode,
                "gate_policy_id": run_meta.get("gate_policy_id") or evaluation.get("gate_policy_id"),
                "gate_decision": run_meta.get("gate_decision") or evaluation.get("gate_decision"),
                "rejection_count": run_meta.get("rejection_count") or evaluation.get("rejection_count"),
                "status": evaluation.get("status"),
            })
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted({s["gate_mode"] for s in samples}):
        group = [s for s in samples if s["gate_mode"] == mode]
        rejects = sum(1 for s in group if s.get("gate_decision") == "reject" or (s.get("rejection_count") or 0) > 0)
        by_mode[mode] = {"runs": len(group), "rejects": rejects, "approve_or_no_reject": len(group) - rejects, "reject_rate": round(rejects / len(group), 4) if group else None}
    human_samples = [s for s in samples if s["gate_mode"] == "human"]
    return {
        "status": "not_checked",
        "checks": {
            "s6_scripted_user_gate_decisions_present": bool(s6_decisions),
            "human_calibration_s6_5_present": bool(human_samples),
            "comparable_reject_and_rework_across_modes": False,
        },
        "s6_scripted_user_decisions": dict(sorted(s6_decisions.items())),
        "s6_scripted_user_runs_without_gate": len([r for r in s6_gate_rows if r.get("gate_decision") is None]),
        "samples_by_mode": by_mode,
        "sample_runs": samples,
        "note": "S6.5 human gate calibration was skipped by user scope, so reject-rate and rework comparability across scripted_user/llm_user/human is not testable. S6 waits are simulated-user waits (gate_simulated=true) and must not be reported as human waits.",
    }


def decide(criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    statuses = {name: entry.get("status") for name, entry in criteria.items()}
    failed = [name for name, status in statuses.items() if status == "fail"]
    not_checked = [name for name, status in statuses.items() if status == "not_checked"]
    warned = [name for name, status in statuses.items() if status == "pass_with_warning"]
    if not failed and not not_checked and not warned:
        decision = "go_expand"
    elif failed:
        decision = "no_go_fix_measurement"
    else:
        decision = "no_go_for_expansion_pending_checks"
    return {
        "decision": decision,
        "failed_criteria": failed,
        "not_checked_criteria": not_checked,
        "warning_criteria": warned,
        "scope_skipped": ["S6.5 human gate calibration (user scope)", "S8 engine replay / GPU rent (user scope)"],
        "reporting_permitted": True,
        "notes": [
            "Current S6 results may be reported with waits labeled simulated and errors separated from fails.",
            "Do not expand task families until failed/not_checked criteria are resolved; S6.5 and S8 were intentionally skipped, so criterion 5 and engine-side KV claims remain open.",
        ],
    }


def run_checks(report: dict[str, Any], calibration: dict[str, Any], probe: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    scripted = _scripted_runs(runs_root)
    criteria = {
        "workflow_signal": analyze_workflow(report),
        "calibration_signal": analyze_calibration(calibration),
        "capability_load_separation": analyze_separation(report, probe, scripted),
        "tool_utilization": analyze_tool_utilization(report),
        "simulated_user_credibility": analyze_simulated_user(report, runs_root),
    }
    return {
        "schema": SCHEMA_VERSION,
        "generated_by": "scripts/s9_go_nogo.py",
        "decision": decide(criteria),
        "criteria": criteria,
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# S9 Go/No-Go checks", ""]
    decision = result.get("decision") or {}
    lines.append("**Decision:** `%s`" % decision.get("decision"))
    lines.append("")
    lines.append("Failed criteria: %s" % (", ".join(decision.get("failed_criteria") or []) or "none"))
    lines.append("Not checked: %s" % (", ".join(decision.get("not_checked_criteria") or []) or "none"))
    lines.append("Warnings: %s" % (", ".join(decision.get("warning_criteria") or []) or "none"))
    lines.append("Scope skipped: %s" % ("; ".join(decision.get("scope_skipped") or []) or "none"))
    lines.append("")
    for name, entry in (result.get("criteria") or {}).items():
        lines.append("## %s: %s" % (name, entry.get("status")))
        for check, ok in (entry.get("checks") or {}).items():
            lines.append("- %s: %s" % (check, "pass" if ok else "not met"))
        if entry.get("note"):
            lines.append("- note: %s" % entry["note"])
        if name == "workflow_signal":
            lines.append("- valid/error/deviation runs: %s / %s / %s (ratio=%s)" % (entry.get("valid_runs"), entry.get("error_runs"), entry.get("deviation_runs"), entry.get("deviation_ratio")))
            lines.append("- rework classes=%s total=%s top3_coverage=%s" % (len(entry.get("rework_counts") or {}), entry.get("rework_total"), entry.get("rework_top3_coverage")))
            lines.append("- simulated gate nonzero wait runs: %s/%s (mean ms=%s)" % (entry.get("gate_nonzero_wait_runs"), entry.get("gate_simulated_runs"), entry.get("gate_wait_ms_mean")))
            lines.append("- deviation run_ids: %s" % (", ".join(entry.get("deviation_run_ids") or []) or "none"))
            lines.append("- error run_ids: %s" % (", ".join(entry.get("error_run_ids") or []) or "none"))
        elif name == "calibration_signal":
            lines.append("- prompt 0->40 token ratio: %s (%s -> %s)" % (entry.get("prompt_40_to_0_ratio"), entry.get("prompt_tokens_size_0"), entry.get("prompt_tokens_size_40")))
            lines.append("- warm cache hit ratios by size: %s" % json.dumps(entry.get("warm_cache_hit_ratios_by_size"), sort_keys=True))
        elif name == "capability_load_separation":
            lines.append("- LLM profile fields: %s" % json.dumps(entry.get("llm_profile_fields"), sort_keys=True))
            lines.append("- scripted task groups: %s complete=%s" % ((entry.get("scripted") or {}).get("task_groups"), (entry.get("scripted") or {}).get("complete")))
            lines.append("- declaration tax rows: %s" % json.dumps(entry.get("declaration_tax"), sort_keys=True))
        elif name == "tool_utilization":
            lines.append("- pool20: %s" % json.dumps(entry.get("pool20"), sort_keys=True))
            lines.append("- oracle: %s" % json.dumps(entry.get("oracle"), sort_keys=True))
        elif name == "simulated_user_credibility":
            lines.append("- S6 scripted_user decisions: %s" % json.dumps(entry.get("s6_scripted_user_decisions"), sort_keys=True))
            lines.append("- samples by mode: %s" % json.dumps(entry.get("samples_by_mode"), sort_keys=True))
        lines.append("")
    if decision.get("notes"):
        lines.append("## Notes")
        for note in decision["notes"]:
            lines.append("- %s" % note)
        lines.append("")
    return "\n".join(lines)


def write_outputs(result: dict[str, Any], out_dir: Path = ANALYSIS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "s9_go_nogo.json"
    md_path = out_dir / "s9_go_nogo.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(result) + "\n", encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--report", default=None)
    parser.add_argument("--calibration", default=None)
    parser.add_argument("--probe", default=None)
    parser.add_argument("--out-dir", default=str(ANALYSIS_DIR))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    runs_root = Path(args.runs_root)
    inputs = find_inputs(runs_root, Path(args.report) if args.report else None)
    paths = {
        "report": Path(args.report) if args.report else inputs["report"],
        "calibration": Path(args.calibration) if args.calibration else inputs["calibration"],
        "probe": Path(args.probe) if args.probe else inputs["probe"],
    }
    loaded = {}
    for key, path in paths.items():
        if path is None:
            print("missing %s input" % key, file=sys.stderr)
            return 1
        data = _read_json(Path(path))
        if data is None:
            print("cannot read %s input: %s" % (key, path), file=sys.stderr)
            return 1
        loaded[key] = data
    result = run_checks(loaded["report"], loaded["calibration"], loaded["probe"], runs_root)
    result["inputs"] = {k: str(Path(v).relative_to(CODE_ROOT)) if Path(v).is_relative_to(CODE_ROOT) else str(v) for k, v in paths.items()}
    json_path, md_path = write_outputs(result, Path(args.out_dir))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("wrote %s" % json_path)
        print("wrote %s" % md_path)
        print("decision: %s" % result["decision"]["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
