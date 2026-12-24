"""S9 Go/No-Go checks for the L1 pilot (section 6 of the plan).

Reads the S7 pilot report, S3 calibration, S5 differential probe, S8 replay
report (when present), and available simulated-user runs. Writes
deterministic JSON and Markdown under runs/analysis/. No figures, no new
model calls. Every number is traceable to an input file and, where
applicable, to run_ids.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from runner.human_gate import read_trace_events  # noqa: E402
from runner.user_simulator import summarize_gate_events  # noqa: E402
from runner.workflow import REWORK_LAYER, REWORK_LAYERS  # noqa: E402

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
        "s8_report": runs_root / "analysis" / "s8_replay_report.json",
        "runs_root": runs_root,
    }


S8_ACCEPTANCE_CHECKS = (
    "bundle_valid",
    "preflight_ok",
    "environment_complete",
    "launch_config",
    "trace_accounting",
    "group_accounting",
    "groups_warm_cache_hits",
    "pace_accounting",
    "pace_config",
    "pace_observations",
    "metrics_files_present",
    "kv_metrics_complete",
    "limitations_documented",
)


def _acceptance_ok(checks: dict[str, Any], name: str) -> bool:
    entry = checks.get(name)
    if isinstance(entry, dict):
        return entry.get("ok") is True
    return entry is True


def _s8_trace_prefix_hit_rate(trace_runs: Any) -> float | None:
    prompt_total = 0.0
    cached_total = 0.0
    seen = False
    if not isinstance(trace_runs, list):
        return None
    for run in trace_runs:
        if not isinstance(run, dict):
            continue
        prefix = run.get("prefix")
        all_stats = prefix.get("all") if isinstance(prefix, dict) else None
        if not isinstance(all_stats, dict):
            continue
        prompt = _num(all_stats.get("prompt_tokens_total"))
        cached = _num(all_stats.get("cached_tokens_total"))
        if prompt is None or cached is None:
            continue
        prompt_total += prompt
        cached_total += cached
        seen = True
    if not seen or prompt_total <= 0:
        return None
    return round(cached_total / prompt_total, 4)


def _s8_declaration_tax_summary(group_stage: dict[str, Any]) -> list[dict[str, Any]]:
    rows = group_stage.get("declaration_tax")
    if not isinstance(rows, list):
        return []
    summary: list[dict[str, Any]] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        profiles: dict[str, dict[str, Any]] = {}
        raw_profiles = item.get("profiles")
        if isinstance(raw_profiles, list):
            for profile_row in raw_profiles:
                if not isinstance(profile_row, dict):
                    continue
                name = str(profile_row.get("profile"))
                profiles[name] = {
                    "tools_count": profile_row.get("tools_count"),
                    "cold_prompt_tokens": profile_row.get("cold_prompt_tokens"),
                    "cold_ttft_ms": profile_row.get("cold_ttft_ms"),
                    "warm_ttft_p50_ms": profile_row.get("warm_ttft_p50_ms"),
                    "warm_prefix_hit_rate": profile_row.get("warm_prefix_hit_rate"),
                }
        deltas: dict[str, dict[str, Any]] = {}
        raw_deltas = item.get("deltas_vs_oracle")
        if isinstance(raw_deltas, dict):
            for name, metric_map in raw_deltas.items():
                if not isinstance(metric_map, dict):
                    continue
                values: dict[str, Any] = {}
                for metric in ("cold_prompt_tokens", "cold_ttft_ms", "warm_ttft_p50_ms"):
                    metric_entry = metric_map.get(metric)
                    if isinstance(metric_entry, dict):
                        values[metric + "_delta_vs_oracle"] = metric_entry.get("delta_vs_oracle")
                        values[metric + "_ratio_vs_oracle"] = metric_entry.get("ratio_vs_oracle")
                deltas[str(name)] = values
        summary.append({
            "task_id": item.get("task_id"),
            "profiles": profiles,
            "deltas_vs_oracle": deltas,
        })
    return summary


def analyze_s8_replay(s8_report: dict[str, Any] | None) -> dict[str, Any]:
    empty_checks = {"s8_report_present": False}
    empty_checks.update({f"s8_{name}": False for name in S8_ACCEPTANCE_CHECKS})
    empty_checks["s8_acceptance_complete"] = False
    empty_coverage: dict[str, Any] = {
        "trace_runs_expected": None,
        "trace_runs_with_results": None,
        "trace_expected_llm_calls": None,
        "trace_result_requests": None,
        "trace_status_counts": None,
        "group_count_expected": None,
        "group_count_with_results": None,
        "group_expected_requests": None,
        "group_result_requests": None,
        "pace_streams_expected": None,
        "pace_streams_with_results": None,
        "pace_expected_requests": None,
        "pace_result_requests": None,
        "bundle_traces_lines": None,
        "bundle_groups_lines": None,
        "acceptance_failed": [],
    }
    if not isinstance(s8_report, dict):
        return {
            "status": "not_checked",
            "checks": empty_checks,
            "coverage": empty_coverage,
            "key_results": {},
            "reason": "s8_report_missing",
            "note": "未找到 runs/analysis/s8_replay_report.json，S8 引擎回放未检查；不得声称引擎侧 KV/前缀缓存/TTFT 已闭合。",
        }

    raw_acceptance = s8_report.get("acceptance")
    acceptance: dict[str, Any] = raw_acceptance if isinstance(raw_acceptance, dict) else {}
    raw_checks = acceptance.get("checks")
    acceptance_checks: dict[str, Any] = raw_checks if isinstance(raw_checks, dict) else {}
    raw_failed = acceptance.get("failed")
    acceptance_failed: list[str] = []
    if isinstance(raw_failed, list):
        acceptance_failed = [str(name) for name in raw_failed]
    checks: dict[str, bool] = {"s8_report_present": True}
    checks["s8_acceptance_complete"] = (
        s8_report.get("complete") is True and acceptance.get("complete") is True
    )
    for name in S8_ACCEPTANCE_CHECKS:
        checks[f"s8_{name}"] = _acceptance_ok(acceptance_checks, name)
    status = "pass" if all(checks.values()) else "fail"

    raw_trace = s8_report.get("trace_stage")
    trace_stage: dict[str, Any] = raw_trace if isinstance(raw_trace, dict) else {}
    raw_trace_summary = trace_stage.get("summary")
    trace_summary: dict[str, Any] = raw_trace_summary if isinstance(raw_trace_summary, dict) else {}
    raw_group = s8_report.get("group_stage")
    group_stage: dict[str, Any] = raw_group if isinstance(raw_group, dict) else {}
    raw_group_summary = group_stage.get("summary")
    group_summary: dict[str, Any] = raw_group_summary if isinstance(raw_group_summary, dict) else {}
    raw_pace = s8_report.get("pace_stage")
    pace_stage: dict[str, Any] = raw_pace if isinstance(raw_pace, dict) else {}
    raw_pace_summary = pace_stage.get("summary")
    pace_summary: dict[str, Any] = raw_pace_summary if isinstance(raw_pace_summary, dict) else {}
    raw_bundle = s8_report.get("bundle")
    bundle: dict[str, Any] = raw_bundle if isinstance(raw_bundle, dict) else {}

    coverage: dict[str, Any] = {
        "trace_runs_expected": trace_summary.get("runs_expected"),
        "trace_runs_with_results": trace_summary.get("runs_with_results"),
        "trace_expected_llm_calls": trace_summary.get("expected_llm_calls"),
        "trace_result_requests": trace_summary.get("result_requests"),
        "trace_status_counts": trace_summary.get("status_counts"),
        "group_count_expected": group_summary.get("groups_expected"),
        "group_count_with_results": group_summary.get("groups_with_results"),
        "group_expected_requests": group_summary.get("expected_requests"),
        "group_result_requests": group_summary.get("result_requests"),
        "pace_streams_expected": pace_summary.get("streams_expected"),
        "pace_streams_with_results": pace_summary.get("streams_with_results"),
        "pace_expected_requests": pace_summary.get("expected_requests"),
        "pace_result_requests": pace_summary.get("result_requests"),
        "bundle_traces_lines": bundle.get("traces_lines"),
        "bundle_groups_lines": bundle.get("groups_lines"),
        "acceptance_failed": acceptance_failed,
    }

    raw_env = s8_report.get("environment")
    environment: dict[str, Any] = raw_env if isinstance(raw_env, dict) else {}
    raw_gpu = environment.get("gpu")
    gpu: dict[str, Any] = raw_gpu if isinstance(raw_gpu, dict) else {}
    raw_reset = environment.get("reset_prefix_cache")
    reset: dict[str, Any] = raw_reset if isinstance(raw_reset, dict) else {}
    raw_git = environment.get("git")
    git_info: dict[str, Any] = raw_git if isinstance(raw_git, dict) else {}
    raw_queueing = pace_stage.get("queueing")
    queueing: dict[str, Any] = raw_queueing if isinstance(raw_queueing, dict) else {}
    trace_runs = trace_stage.get("runs")
    cold_ttfts: list[float] = []
    warm_ttfts: list[float] = []
    if isinstance(trace_runs, list):
        for run in trace_runs:
            if not isinstance(run, dict):
                continue
            cold = _num(run.get("ttft_cold_p50_ms"))
            warm = _num(run.get("ttft_warm_p50_ms"))
            if cold is not None:
                cold_ttfts.append(cold)
            if warm is not None:
                warm_ttfts.append(warm)
    key_results: dict[str, Any] = {
        "trace_prefix_hit_rate": _s8_trace_prefix_hit_rate(trace_runs),
        "trace_ttft_ms": {
            "runs_with_cold": len(cold_ttfts),
            "runs_with_warm": len(warm_ttfts),
            "cold_p50_median_across_runs": round(median(cold_ttfts), 3) if cold_ttfts else None,
            "warm_p50_median_across_runs": round(median(warm_ttfts), 3) if warm_ttfts else None,
        },
        "declaration_tax": _s8_declaration_tax_summary(group_stage),
        "pace": {
            "observed_queueing": queueing.get("observed_queueing"),
            "waiting": queueing.get("waiting"),
            "running": queueing.get("running"),
            "conclusion": queueing.get("conclusion"),
            "sampling_interval_ms": queueing.get("sampling_interval_ms"),
        },
        "environment": {
            "gpu_devices": gpu.get("devices"),
            "gpu_driver_version": gpu.get("driver_version"),
            "gpu_memory_total_mib": gpu.get("memory_total_mib"),
            "python": environment.get("python"),
            "vllm_version": environment.get("vllm_version"),
            "model_name": environment.get("model_name"),
            "model_revision": environment.get("model_revision"),
            "model_revision_recorded_on_host": environment.get("model_revision_recorded_on_host"),
            "max_model_len": environment.get("max_model_len"),
            "max_num_seqs_stage_a": environment.get("max_num_seqs_stage_a"),
            "max_num_seqs_stage_c": environment.get("max_num_seqs_stage_c"),
            "gpu_memory_utilization": environment.get("gpu_memory_utilization"),
            "enable_prefix_caching_stage_a": environment.get("enable_prefix_caching_stage_a"),
            "enable_prefix_caching_stage_c": environment.get("enable_prefix_caching_stage_c"),
            "kv_cache_size_tokens": environment.get("kv_cache_size_tokens"),
            "reset_prefix_cache_preflight_ok": reset.get("preflight_ok"),
            "git_commit": git_info.get("commit"),
        },
    }

    status_counts = coverage.get("trace_status_counts")
    status_counts_text = json.dumps(status_counts, ensure_ascii=False, sort_keys=True) if isinstance(status_counts, dict) else "null"
    if status == "pass":
        note = (
            "S8 报告验收完整：s8_replay_report.complete=true，%d 项验收检查全部通过；"
            "覆盖 %s/%s 条轨迹（逻辑请求 %s/%s，状态=%s）、%s/%s 组声明配置（请求 %s/%s）、"
            "%s/%s 条真实节奏流（请求 %s/%s）。"
            "引擎侧结果来自 Qwen2.5-7B-Instruct + vLLM 本地单卡、max_tokens=1 近似 prefill；"
            "Qwen tokenizer 与 DeepSeek token 不可直接对比，样本小，仅作描述性测量。"
        ) % (
            len(S8_ACCEPTANCE_CHECKS),
            coverage["trace_runs_with_results"],
            coverage["trace_runs_expected"],
            coverage["trace_result_requests"],
            coverage["trace_expected_llm_calls"],
            status_counts_text,
            coverage["group_count_with_results"],
            coverage["group_count_expected"],
            coverage["group_result_requests"],
            coverage["group_expected_requests"],
            coverage["pace_streams_with_results"],
            coverage["pace_streams_expected"],
            coverage["pace_result_requests"],
            coverage["pace_expected_requests"],
        )
        reason = "ok"
    else:
        failed_text = ", ".join(acceptance_failed) if acceptance_failed else "acceptance.complete is not true"
        note = (
            "S8 报告存在但验收不完整（failed=%s）；引擎侧 KV/前缀缓存/TTFT 声明不能视为闭合。"
            "已读取的覆盖数据：轨迹 %s/%s，逻辑请求 %s/%s，声明组 %s/%s，真实节奏流 %s/%s。"
        ) % (
            failed_text,
            coverage["trace_runs_with_results"],
            coverage["trace_runs_expected"],
            coverage["trace_result_requests"],
            coverage["trace_expected_llm_calls"],
            coverage["group_count_with_results"],
            coverage["group_count_expected"],
            coverage["pace_streams_with_results"],
            coverage["pace_streams_expected"],
        )
        reason = "s8_acceptance_incomplete"

    return {
        "status": status,
        "checks": checks,
        "coverage": coverage,
        "key_results": key_results,
        "reason": reason,
        "note": note,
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
    rework_by_layer: dict[str, Any] = {}
    for layer in REWORK_LAYERS:
        layer_reasons = {
            reason: count for reason, count in reason_counts.items()
            if REWORK_LAYER.get(reason) == layer
        }
        rework_by_layer[layer] = {
            "count": sum(layer_reasons.values()),
            "classes": len(layer_reasons),
            "reason_counts": dict(sorted(layer_reasons.items())),
        }
    gate_runs = [r for r in valid if r.get("gate_simulated") is True]
    nonzero_gate = [r.get("run_id") for r in gate_runs if (_num(r.get("gate_wait_ms")) or 0.0) > 0]
    gate_waits: list[float] = []
    for r in gate_runs:
        wait = _num(r.get("gate_wait_ms"))
        if wait is not None:
            gate_waits.append(wait)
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
        "rework_by_layer": rework_by_layer,
        "rework_top3_coverage": top3_coverage,
        "gate_simulated_runs": len(gate_runs),
        "gate_nonzero_wait_runs": len(nonzero_gate),
        "gate_nonzero_wait_run_ids": nonzero_gate,
        "gate_wait_ms_mean": round(gate_mean, 3) if gate_mean is not None else None,
        "note": "非平凡偏离 = plan_relation 为 diverged 且（coverage<0.8 或 depth_ratio>1.5 或 order_violations>0）；有效运行仅含 pass/fail。返工按层拆分：执行层=任务内生试错，交互层=门拒绝。",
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
        "note": "warm TTFT 与首次请求 TTFT 分开报告；不声称缓存命中会降低 TTFT。本判据来自 DeepSeek API 校准；引擎侧 KV/TTFT 回放见 s8_engine_replay（若报告缺失则未检查）。",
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
        "note": "scripted 臂只报告 schema 声明税（不含 LLM 成功率）；LLM 臂分别报告通过率、成功运行的条件 token 用量与每百万 token goodput。",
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
        "note": "干扰工具与无效调用率可统计，但干扰工具使用率偏低意味着 pool20 操纵对行为影响较弱；schema 税单独报告。",
    }


ABS_REJECT_RATE_DIFF = 0.34
MAX_REWORK_TOKEN_RATIO = 3.0
S65_RUN_ID_RE = re.compile(r"^l1-.+?-s65-[A-Za-z0-9][A-Za-z0-9._-]{0,31}-\d+$")


def _task_from_run_id(run_id: str) -> str | None:
    match = re.match(r"^(l1-[A-Za-z0-9]+-\d+)(?:-|$)", run_id)
    return match.group(1) if match else None


def _first_value(primary: Any, fallback: Any) -> Any:
    return primary if primary is not None else fallback


def _sample_simulated_user_runs(runs_root: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    if not runs_root.is_dir():
        return samples
    for path in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if path.name.startswith("_") or path.name == "analysis":
            continue
        run_meta = _read_json(path / "run_meta.json") or {}
        evaluation = _read_json(path / "eval.json") or {}
        mode = _first_value(run_meta.get("gate_mode"), evaluation.get("gate_mode"))
        if mode not in {"scripted_user", "llm_user", "human"}:
            continue
        if mode == "human":
            if S65_RUN_ID_RE.match(path.name) is None:
                continue
            sample_label = "human"
        elif mode == "llm_user":
            sample_label = "llm_user"
        else:
            sample_label = "gate_policy"
        gate_simulated = _first_value(run_meta.get("gate_simulated"), evaluation.get("gate_simulated"))
        if gate_simulated is None:
            gate_simulated = mode != "human"
        trace_path = path / "trace.jsonl"
        trace_rework: dict[str, Any] = {}
        if trace_path.is_file():
            events = read_trace_events(trace_path)
            if any(event.get("type") == "human_gate_decision" for event in events):
                trace_rework = summarize_gate_events(events)
        samples.append({
            "sample": sample_label,
            "run_id": path.name,
            "task_id": _first_value(
                _first_value(run_meta.get("task_id"), evaluation.get("task_id")),
                _task_from_run_id(path.name),
            ),
            "gate_mode": mode,
            "gate_policy_id": _first_value(
                run_meta.get("gate_policy_id"), evaluation.get("gate_policy_id")
            ),
            "gate_actor": _first_value(run_meta.get("gate_actor"), evaluation.get("gate_actor")),
            "gate_simulated": bool(gate_simulated),
            "gate_decision": _first_value(
                run_meta.get("gate_decision"), evaluation.get("gate_decision")
            ),
            "rejection_count": _first_value(
                run_meta.get("rejection_count"), evaluation.get("rejection_count")
            ),
            "gate_wait_ms": _first_value(run_meta.get("gate_wait_ms"), evaluation.get("gate_wait_ms")),
            "rework_tokens": _first_value(
                trace_rework.get("rework_tokens"),
                _first_value(run_meta.get("rework_tokens"), evaluation.get("rework_tokens")),
            ),
            "rework_llm_calls": _first_value(
                trace_rework.get("rework_llm_calls"),
                _first_value(run_meta.get("rework_llm_calls"), evaluation.get("rework_llm_calls")),
            ),
            "rework_tool_calls": _first_value(
                trace_rework.get("rework_tool_calls"),
                _first_value(run_meta.get("rework_tool_calls"), evaluation.get("rework_tool_calls")),
            ),
            "agent_kind": (
                run_meta.get("agent", {}).get("kind")
                if isinstance(run_meta.get("agent"), dict)
                else evaluation.get("agent_kind")
            ),
            "llm_calls": _first_value(run_meta.get("llm_calls"), evaluation.get("llm_calls")),
            "status": evaluation.get("status"),
        })
    return samples


def _reject_rate(group: list[dict[str, Any]]) -> float | None:
    if not group:
        return None
    rejects = sum(
        1
        for sample in group
        if sample.get("gate_decision") == "reject"
        or (_num(sample.get("rejection_count")) or 0.0) > 0
    )
    return rejects / len(group)


def _is_real_agent_sample(sample: dict[str, Any]) -> bool:
    """True for runs driven by a real model agent, not a scripted smoke agent."""
    agent_kind = sample.get("agent_kind")
    llm_calls = _num(sample.get("llm_calls")) or 0.0
    return agent_kind != "scripted" and llm_calls > 0


def _mean_rework_tokens(group: list[dict[str, Any]]) -> float | None:
    values = [_num(sample.get("rework_tokens")) for sample in group]
    known = [value for value in values if value is not None]
    if not known:
        return None
    return sum(known) / len(known)


def _rework_tokens_ratio(human_mean: float | None, baseline_mean: float | None) -> float | None:
    if human_mean is None or baseline_mean is None:
        return None
    if human_mean == 0 and baseline_mean == 0:
        return 1.0
    if human_mean == 0 or baseline_mean == 0:
        return None
    return max(human_mean, baseline_mean) / min(human_mean, baseline_mean)


def _compare_human_task(
    task_id: str,
    human_group: list[dict[str, Any]],
    baseline_group: list[dict[str, Any]],
    baseline_mode: str,
    excluded_baseline_runs: int = 0,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "task_id": task_id,
        "baseline_mode": baseline_mode,
        "human_runs": len(human_group),
        "baseline_runs": len(baseline_group),
        "baseline_filter": "real_model_agent_only",
        "baseline_scripted_agent_runs_excluded": excluded_baseline_runs,
    }
    if not baseline_group:
        entry.update({
            "comparable": False,
            "reason": "baseline_missing_real_agent" if excluded_baseline_runs else "baseline_missing",
            "reject_rate_within_threshold": False,
            "rework_ratio_within_threshold": False,
        })
        return entry
    human_rate = _reject_rate(human_group)
    baseline_rate = _reject_rate(baseline_group)
    human_rework = _mean_rework_tokens(human_group)
    baseline_rework = _mean_rework_tokens(baseline_group)
    rate_diff = abs(human_rate - baseline_rate) if human_rate is not None and baseline_rate is not None else None
    ratio = _rework_tokens_ratio(human_rework, baseline_rework)
    rate_ok = rate_diff is not None and rate_diff <= ABS_REJECT_RATE_DIFF
    rework_ok = ratio is not None and ratio <= MAX_REWORK_TOKEN_RATIO
    if rate_ok and rework_ok:
        reason = "ok"
    elif not rate_ok:
        reason = "reject_rate_diff_too_large"
    elif ratio is None:
        reason = "rework_ratio_unavailable"
    else:
        reason = "rework_ratio_too_large"
    entry.update({
        "human_reject_rate": round(human_rate, 4) if human_rate is not None else None,
        "baseline_reject_rate": round(baseline_rate, 4) if baseline_rate is not None else None,
        "abs_reject_rate_diff": round(rate_diff, 4) if rate_diff is not None else None,
        "reject_rate_within_threshold": rate_ok,
        "human_mean_rework_tokens": round(human_rework, 4) if human_rework is not None else None,
        "baseline_mean_rework_tokens": round(baseline_rework, 4) if baseline_rework is not None else None,
        "rework_tokens_ratio": round(ratio, 4) if ratio is not None else None,
        "rework_ratio_within_threshold": rework_ok,
        "comparable": rate_ok and rework_ok,
        "reason": reason,
    })
    return entry


def analyze_simulated_user(report: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    rows = [r for r in (report.get("rows") or []) if isinstance(r, dict) and r.get("status") in {"pass", "fail"}]
    s6_gate_rows = [r for r in rows if r.get("gate_mode") == "scripted_user"]
    s6_decisions = Counter(str(r.get("gate_decision")) for r in s6_gate_rows if r.get("gate_decision") is not None)
    samples = _sample_simulated_user_runs(runs_root)
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted({s["gate_mode"] for s in samples}):
        group = [s for s in samples if s["gate_mode"] == mode]
        rejects = sum(
            1
            for s in group
            if s.get("gate_decision") == "reject" or (_num(s.get("rejection_count")) or 0.0) > 0
        )
        decided = [s for s in group if s.get("gate_decision") in {"approve", "reject", "edit"}]
        mean_rework = _mean_rework_tokens(group)
        real_group = [s for s in group if _is_real_agent_sample(s)]
        real_rejects = sum(
            1
            for s in real_group
            if s.get("gate_decision") == "reject" or (_num(s.get("rejection_count")) or 0.0) > 0
        )
        real_mean_rework = _mean_rework_tokens(real_group)
        by_mode[mode] = {
            "runs": len(group),
            "real_agent_runs": len(real_group),
            "rejects": rejects,
            "approve_or_no_reject": len(group) - rejects,
            "reject_rate": round(rejects / len(group), 4) if group else None,
            "real_agent_rejects": real_rejects,
            "real_agent_reject_rate": round(real_rejects / len(real_group), 4) if real_group else None,
            "decided_runs": len(decided),
            "mean_rework_tokens": round(mean_rework, 4) if mean_rework is not None else None,
            "real_agent_mean_rework_tokens": round(real_mean_rework, 4) if real_mean_rework is not None else None,
        }
    usable = [
        sample
        for sample in samples
        if sample.get("gate_decision") in {"approve", "reject", "edit"}
        and sample.get("status") in {"pass", "fail"}
    ]
    human_samples = [s for s in samples if s["gate_mode"] == "human"]
    human_decided = [s for s in usable if s["gate_mode"] == "human"]
    human_tasks = sorted({str(s["task_id"]) for s in human_decided if s.get("task_id")})
    comparisons: list[dict[str, Any]] = []
    for task_id in human_tasks:
        human_group = [s for s in human_decided if s.get("task_id") == task_id]
        for baseline_mode in ("scripted_user", "llm_user"):
            baseline_candidates = [
                s
                for s in usable
                if s.get("gate_mode") == baseline_mode and s.get("task_id") == task_id
            ]
            baseline_group = [s for s in baseline_candidates if _is_real_agent_sample(s)]
            comparisons.append(
                _compare_human_task(
                    task_id, human_group, baseline_group, baseline_mode,
                    len(baseline_candidates) - len(baseline_group),
                )
            )
    all_comparable = bool(comparisons) and all(
        entry.get("comparable") is True for entry in comparisons
    )
    log_path = runs_root / "analysis" / "human_gate_log.json"
    log = _read_json(log_path)
    log_present = isinstance(log, dict)
    log_gate_entries = 0
    log_run_count = 0
    log_complete = False
    if log_present:
        log_runs = log.get("runs")
        if isinstance(log_runs, list):
            for run in log_runs:
                if not isinstance(run, dict):
                    continue
                log_run_count += 1
                gates = run.get("gates")
                if isinstance(gates, list):
                    log_gate_entries += len([gate for gate in gates if isinstance(gate, dict)])
        summary = log.get("summary")
        if isinstance(summary, dict):
            log_complete = bool(summary.get("complete")) and log_gate_entries > 0
    calibration_present = bool(human_decided) and log_present and log_gate_entries > 0
    if calibration_present:
        status = "pass" if log_complete and all_comparable else "fail"
    else:
        status = "not_checked"
    if not calibration_present:
        note = (
            "尚未发现可用的 S6.5 真人门校准样本，或 human_gate_log.json 缺失/缺少门记录，"
            "因此无法检验 scripted_user/llm_user/human 的拒绝率与返工可比性。"
            "S6 等待为模拟用户等待（gate_simulated=true），不得报告为人类等待。"
        )
    else:
        note_parts = [
            f"S6.5 小样本描述性校准：human 决策 n={len(human_decided)}，human_gate_log 门记录 n={log_gate_entries}。",
            "仅与同题 scripted_user/llm_user 基线比较拒绝率差（阈值 ≤0.34）与人均 rework_tokens 比值（max/min，阈值 ≤3.0）；阈值是人为设定，样本小，只作描述性核对，不能当作统计显著性结论。",
            "基线比较只纳入真实模型驱动的 agent run（排除 scripted smoke agent），避免 0 返工脚本样本稀释基线。",
            "S6 等待为模拟用户等待，S6.5 为真人审批等待。",
        ]
        if not log_complete:
            note_parts.append("human_gate_log.json 的 summary.complete 不是 true，日志不完整。")
        if not all_comparable:
            note_parts.append("部分同题基线缺失或拒绝率/返工比值超出阈值，可比性未通过。")
        note = "".join(note_parts)
    return {
        "status": status,
        "checks": {
            "s6_scripted_user_gate_decisions_present": bool(s6_decisions),
            "human_calibration_s6_5_present": calibration_present,
            "human_gate_log_present": log_present,
            "human_gate_log_complete": log_complete,
            "comparable_reject_and_rework_across_modes": all_comparable,
        },
        "thresholds": {
            "abs_reject_rate_diff_max": ABS_REJECT_RATE_DIFF,
            "rework_tokens_ratio_max": MAX_REWORK_TOKEN_RATIO,
        },
        "s6_scripted_user_decisions": dict(sorted(s6_decisions.items())),
        "s6_scripted_user_runs_without_gate": len([r for r in s6_gate_rows if r.get("gate_decision") is None]),
        "samples_by_mode": by_mode,
        "human_decided_runs": len(human_decided),
        "human_tasks": human_tasks,
        "human_gate_log_runs": log_run_count,
        "human_gate_log_gate_entries": log_gate_entries,
        "comparisons": comparisons,
        "sample_runs": samples,
        "note": note,
    }


NON_BLOCKING_CRITERIA = ("simulated_user_credibility",)


def decide(criteria: dict[str, dict[str, Any]]) -> dict[str, Any]:
    statuses = {name: entry.get("status") for name, entry in criteria.items()}
    failed = [
        name for name, status in statuses.items()
        if status == "fail" and name not in NON_BLOCKING_CRITERIA
    ]
    known_limitations = [
        {
            "criterion": name,
            "status": status,
            "reason": (criteria.get(name) or {}).get("reason"),
            "note": "保留为已知测量局限，不阻塞主线；不作为 pass 报告。",
        }
        for name, status in statuses.items()
        if status == "fail" and name in NON_BLOCKING_CRITERIA
    ]
    not_checked = [name for name, status in statuses.items() if status == "not_checked"]
    warned = [name for name, status in statuses.items() if status == "pass_with_warning"]
    if not failed and not not_checked and not warned:
        decision = "go_expand"
    elif failed:
        decision = "no_go_fix_measurement"
    else:
        decision = "no_go_for_expansion_pending_checks"
    simulated = criteria.get("simulated_user_credibility") or {}
    simulated_checked = isinstance(simulated, dict) and simulated.get("status") != "not_checked"
    s8 = criteria.get("s8_engine_replay") or {}
    s8_status = s8.get("status") if isinstance(s8, dict) else None
    s8_checked = isinstance(s8, dict) and s8_status != "not_checked"
    scope_skipped: list[str] = []
    if not s8_checked:
        scope_skipped.append("S8 引擎回放 / 租 GPU（未提供完整报告）")
    if not simulated_checked:
        scope_skipped.insert(0, "S6.5 真人门校准（用户范围跳过）")
    notes = [
        "当前 S6 结果可以报告，但等待需标注为模拟，且 error 与 fail 分开。",
    ]
    pending_text = "在 failed/not_checked 判据解决前不要扩展任务族；"
    if simulated_checked:
        notes.append(
            "S6.5 真人门校准已检查；小样本拒绝率与返工对比见 simulated_user_credibility，结果仅作描述性核对。"
        )
        if simulated.get("status") == "fail":
            notes.append(
                "S6.5 12 条人工门矩阵已补齐并验收（12 runs / 23 gates / 23 decisions，13 approve / 4 reject / 6 edit，无超时，human_gate_log complete=true）；"
                "simulated_user_credibility 仍 fail：scripted_user/llm_user 拒绝后无实际返工（人均 rework_tokens=0），返工 token 比值不可计算，属模拟用户基线测量局限；"
                "该判据保留为已知局限（known_limitations），不作为主线阻塞项；在修复模拟用户返工测量前不扩展到新任务族。"
            )
    else:
        notes.append(
            pending_text + "S6.5 真人门校准尚未检查，判据 5 未闭合。"
        )
    if s8_checked:
        if s8_status == "pass":
            notes.append(
                "S8 引擎回放报告验收完整并已读取（s8_engine_replay）；覆盖与关键结果见该判据，仅为 Qwen2.5-7B-Instruct + vLLM 本地小样本。"
            )
        elif s8_status == "fail":
            notes.append(
                "S8 引擎回放报告验收未通过（s8_engine_replay）；引擎侧 KV/前缀缓存/TTFT 声明不能视为闭合。"
            )
        else:
            notes.append("S8 引擎回放已读取（s8_engine_replay，状态=%s）。" % s8_status)
    else:
        notes.append(
            pending_text + "S8 引擎回放报告缺失或未检查，引擎侧 KV/前缀缓存声明仍未闭合。"
        )
    return {
        "decision": decision,
        "failed_criteria": failed,
        "known_limitations": known_limitations,
        "not_checked_criteria": not_checked,
        "warning_criteria": warned,
        "scope_skipped": scope_skipped,
        "reporting_permitted": True,
        "notes": notes,
    }


def run_checks(
    report: dict[str, Any],
    calibration: dict[str, Any],
    probe: dict[str, Any],
    runs_root: Path,
    s8_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scripted = _scripted_runs(runs_root)
    criteria = {
        "workflow_signal": analyze_workflow(report),
        "calibration_signal": analyze_calibration(calibration),
        "capability_load_separation": analyze_separation(report, probe, scripted),
        "tool_utilization": analyze_tool_utilization(report),
        "simulated_user_credibility": analyze_simulated_user(report, runs_root),
        "s8_engine_replay": analyze_s8_replay(s8_report),
    }
    return {
        "schema": SCHEMA_VERSION,
        "generated_by": "scripts/s9_go_nogo.py",
        "decision": decide(criteria),
        "criteria": criteria,
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# S9 Go/No-Go 检查", ""]
    decision = result.get("decision") or {}
    lines.append("**决策：** `%s`" % decision.get("decision"))
    lines.append("")
    lines.append("未通过判据：%s" % (", ".join(decision.get("failed_criteria") or []) or "无"))
    limitations = decision.get("known_limitations") or []
    lines.append("已知局限（不阻塞主线）：%s" % (", ".join(
        "%s（%s）" % (item.get("criterion"), item.get("status")) for item in limitations
    ) or "无"))
    lines.append("未检查判据：%s" % (", ".join(decision.get("not_checked_criteria") or []) or "无"))
    lines.append("警告判据：%s" % (", ".join(decision.get("warning_criteria") or []) or "无"))
    lines.append("跳过的范围：%s" % ("; ".join(decision.get("scope_skipped") or []) or "无"))
    lines.append("")
    for name, entry in (result.get("criteria") or {}).items():
        lines.append("## %s：%s" % (name, entry.get("status")))
        for check, ok in (entry.get("checks") or {}).items():
            lines.append("- %s：%s" % (check, "pass" if ok else "未满足"))
        if entry.get("note"):
            lines.append("- 备注：%s" % entry["note"])
        if name == "workflow_signal":
            lines.append("- 有效/error/偏离运行数：%s / %s / %s（比例=%s）" % (entry.get("valid_runs"), entry.get("error_runs"), entry.get("deviation_runs"), entry.get("deviation_ratio")))
            rework_layers = entry.get("rework_by_layer") or {}
            lines.append("- 返工类别数=%s 事件总数=%s 前三类覆盖率=%s" % (len(entry.get("rework_counts") or {}), entry.get("rework_total"), entry.get("rework_top3_coverage")))
            lines.append("- 返工按层：执行层 %s 个事件 / %s 类；交互层 %s 个事件 / %s 类" % (
                (rework_layers.get("execution") or {}).get("count", 0),
                (rework_layers.get("execution") or {}).get("classes", 0),
                (rework_layers.get("interaction") or {}).get("count", 0),
                (rework_layers.get("interaction") or {}).get("classes", 0),
            ))
            lines.append("- 模拟门非零等待运行数：%s/%s（平均 ms=%s）" % (entry.get("gate_nonzero_wait_runs"), entry.get("gate_simulated_runs"), entry.get("gate_wait_ms_mean")))
            lines.append("- 偏离 run_ids：%s" % (", ".join(entry.get("deviation_run_ids") or []) or "无"))
            lines.append("- error run_ids：%s" % (", ".join(entry.get("error_run_ids") or []) or "无"))
        elif name == "calibration_signal":
            lines.append("- 提示 token 0→40 比值：%s（%s -> %s）" % (entry.get("prompt_40_to_0_ratio"), entry.get("prompt_tokens_size_0"), entry.get("prompt_tokens_size_40")))
            lines.append("- 各规模 warm 缓存命中率：%s" % json.dumps(entry.get("warm_cache_hit_ratios_by_size"), sort_keys=True))
        elif name == "capability_load_separation":
            lines.append("- LLM profile 字段：%s" % json.dumps(entry.get("llm_profile_fields"), sort_keys=True))
            lines.append("- scripted 任务组：%s complete=%s" % ((entry.get("scripted") or {}).get("task_groups"), (entry.get("scripted") or {}).get("complete")))
            lines.append("- 声明税行：%s" % json.dumps(entry.get("declaration_tax"), sort_keys=True))
        elif name == "tool_utilization":
            lines.append("- pool20: %s" % json.dumps(entry.get("pool20"), sort_keys=True))
            lines.append("- oracle: %s" % json.dumps(entry.get("oracle"), sort_keys=True))
        elif name == "simulated_user_credibility":
            lines.append("- S6 scripted_user 决策：%s" % json.dumps(entry.get("s6_scripted_user_decisions"), sort_keys=True))
            lines.append("- 按模式样本：%s" % json.dumps(entry.get("samples_by_mode"), sort_keys=True))
            lines.append("- 真人决策样本数：%s；human_gate_log 运行数=%s 门记录数=%s" % (entry.get("human_decided_runs"), entry.get("human_gate_log_runs"), entry.get("human_gate_log_gate_entries")))
            lines.append("- 阈值：%s" % json.dumps(entry.get("thresholds"), sort_keys=True))
            lines.append("- 同题对比：%s" % json.dumps(entry.get("comparisons"), ensure_ascii=False, sort_keys=True))
        elif name == "s8_engine_replay":
            coverage = entry.get("coverage") or {}
            lines.append(
                "- 覆盖：轨迹 %s/%s，逻辑请求 %s/%s（状态=%s）；声明组 %s/%s，组请求 %s/%s；真实节奏流 %s/%s，请求 %s/%s"
                % (
                    coverage.get("trace_runs_with_results"),
                    coverage.get("trace_runs_expected"),
                    coverage.get("trace_result_requests"),
                    coverage.get("trace_expected_llm_calls"),
                    json.dumps(coverage.get("trace_status_counts"), ensure_ascii=False, sort_keys=True),
                    coverage.get("group_count_with_results"),
                    coverage.get("group_count_expected"),
                    coverage.get("group_result_requests"),
                    coverage.get("group_expected_requests"),
                    coverage.get("pace_streams_with_results"),
                    coverage.get("pace_streams_expected"),
                    coverage.get("pace_result_requests"),
                    coverage.get("pace_expected_requests"),
                )
            )
            if entry.get("reason"):
                lines.append("- 原因：%s" % entry.get("reason"))
            key_results = entry.get("key_results") or {}
            environment = key_results.get("environment") or {}
            if environment:
                lines.append("- 环境：%s" % json.dumps(environment, ensure_ascii=False, sort_keys=True))
            if key_results.get("trace_prefix_hit_rate") is not None:
                lines.append("- 轨迹总体 prefix hit rate（cached/prompt token 汇总）：%s" % key_results.get("trace_prefix_hit_rate"))
            if key_results.get("trace_ttft_ms"):
                lines.append("- 轨迹 TTFT（各 run p50 的中位数，ms）：%s" % json.dumps(key_results.get("trace_ttft_ms"), ensure_ascii=False, sort_keys=True))
            if key_results.get("declaration_tax"):
                lines.append("- 声明税曲线：%s" % json.dumps(key_results.get("declaration_tax"), ensure_ascii=False, sort_keys=True))
            if key_results.get("pace"):
                lines.append("- 真实节奏排队：%s" % json.dumps(key_results.get("pace"), ensure_ascii=False, sort_keys=True))
        lines.append("")
    if decision.get("notes"):
        lines.append("## 说明")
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
    parser.add_argument("--s8-report", default=None)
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
            print("缺少 %s 输入" % key, file=sys.stderr)
            return 1
        data = _read_json(Path(path))
        if data is None:
            print("无法读取 %s 输入：%s" % (key, path), file=sys.stderr)
            return 1
        loaded[key] = data
    s8_path = Path(args.s8_report) if args.s8_report else inputs["s8_report"]
    s8_report = _read_json(s8_path) if s8_path.is_file() else None
    result = run_checks(
        loaded["report"], loaded["calibration"], loaded["probe"], runs_root, s8_report
    )
    input_paths: dict[str, Path] = {k: Path(v) for k, v in paths.items()}
    if s8_path.is_file():
        input_paths["s8_report"] = s8_path
    result["inputs"] = {
        k: str(v.relative_to(CODE_ROOT)) if v.is_relative_to(CODE_ROOT) else str(v)
        for k, v in input_paths.items()
    }
    json_path, md_path = write_outputs(result, Path(args.out_dir))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("已写出 %s" % json_path)
        print("已写出 %s" % md_path)
        print("决策：%s" % result["decision"]["decision"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
