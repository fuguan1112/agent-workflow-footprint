"""Lightweight Engine-Load Coupling & Trace-Driven HITL/KV Retention Case Study."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

RUNS_ROOT = CODE_ROOT / "runs"
OUT_DIR = RUNS_ROOT / "analysis"
DEFAULT_HBM_KV_TOKENS = 123776


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 4)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def _classify_vllm_arm(run_id: str) -> str | None:
    if "-modelcmp-qwen7b-" in run_id:
        return "qwen7b_l1"
    if "-modelcmp-qwen14b-" in run_id:
        return "qwen14b_l1"
    if "-modelcmp-qwen3_30b-" in run_id:
        return "qwen3_30b_l1"
    if run_id.startswith("l2-") and "-qwen14b-" in run_id:
        return "qwen14b_l2"
    return None


def analyze_vllm_telemetry(runs_root: Path = RUNS_ROOT) -> dict[str, Any]:
    arm_labels = {
        "qwen7b_l1": "Qwen2.5-7B-Instruct L1 (16 runs)",
        "qwen14b_l1": "Qwen2.5-14B-AWQ L1 (16 runs)",
        "qwen3_30b_l1": "Qwen3-30B-A3B-Instruct L1 (16 runs)",
        "qwen14b_l2": "Qwen2.5-14B-AWQ L2 (8 runs)",
    }
    buckets: dict[str, dict[str, Any]] = {
        k: {
            "label": lbl,
            "runs": 0,
            "samples": 0,
            "sample_errors": 0,
            "preemptions_total": 0,
            "kv_peaks": [],
            "cold_cache": [],
            "warm_cache": [],
            "prompt_tokens": [],
            "req_kv_peaks": [],
            "rework_lat": [],
            "normal_lat": [],
            "rework_kv": [],
            "normal_kv": [],
        }
        for k, lbl in arm_labels.items()
    }

    if runs_root.is_dir():
        for rdir in sorted(runs_root.iterdir()):
            em_path = rdir / "engine_metrics.jsonl"
            if not rdir.is_dir() or not em_path.is_file():
                continue
            arm = _classify_vllm_arm(rdir.name)
            if arm is None:
                continue
            b = buckets[arm]
            b["runs"] += 1
            first_preempt: float | None = None
            last_preempt: float | None = None
            for line in em_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                b["samples"] += 1
                if not rec.get("ok", True):
                    b["sample_errors"] += 1
                kv = rec.get("kv_cache_usage_perc")
                if isinstance(kv, (int, float)):
                    b["kv_peaks"].append(float(kv))
                pr = rec.get("num_preemptions_total")
                if isinstance(pr, (int, float)):
                    if first_preempt is None:
                        first_preempt = float(pr)
                    last_preempt = float(pr)
            if first_preempt is not None and last_preempt is not None and last_preempt >= first_preempt:
                b["preemptions_total"] += int(round(last_preempt - first_preempt))

            wf = _read_json(rdir / "workflow.json")
            rework_steps: set[int] = set()
            if isinstance(wf, dict):
                seq_to_step = {
                    int(n["seq"]): int(n["step_id"])
                    for n in (wf.get("nodes") or [])
                    if isinstance(n, dict) and n.get("seq") is not None and n.get("step_id") is not None
                }
                rw = ((wf.get("derived") or {}).get("rework") or {}).get("events") or []
                for ev in rw:
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("step_id") is not None:
                        rework_steps.add(int(ev["step_id"]) + 1)
                    elif ev.get("seq") is not None and int(ev["seq"]) in seq_to_step:
                        rework_steps.add(seq_to_step[int(ev["seq"])] + 1)

            req_data = _read_json(rdir / "requests.json")
            reqs = req_data.get("requests") if isinstance(req_data, dict) else []
            for r in reqs or []:
                if not isinstance(r, dict):
                    continue
                pt = r.get("prompt_tokens")
                ch = r.get("cache_hit_ratio")
                ekv = r.get("engine_kv_peak_perc")
                lat = r.get("latency_ms")
                step_id = r.get("step_id")
                idx = int(r.get("request_index") or 0)
                if idx == 1 and isinstance(ch, (int, float)):
                    b["cold_cache"].append(float(ch))
                elif idx >= 3 and isinstance(ch, (int, float)):
                    b["warm_cache"].append(float(ch))
                if isinstance(pt, (int, float)) and isinstance(ekv, (int, float)):
                    b["prompt_tokens"].append(float(pt))
                    b["req_kv_peaks"].append(float(ekv))
                if step_id is not None and int(step_id) in rework_steps:
                    if isinstance(lat, (int, float)):
                        b["rework_lat"].append(float(lat))
                    if isinstance(ekv, (int, float)):
                        b["rework_kv"].append(float(ekv))
                else:
                    if isinstance(lat, (int, float)):
                        b["normal_lat"].append(float(lat))
                    if isinstance(ekv, (int, float)):
                        b["normal_kv"].append(float(ekv))

    summary: dict[str, Any] = {}
    for arm, b in buckets.items():
        summary[arm] = {
            "label": b["label"],
            "runs": b["runs"],
            "samples": b["samples"],
            "sample_errors": b["sample_errors"],
            "preemptions_total": b["preemptions_total"],
            "kv_mean_perc": _mean(b["kv_peaks"]),
            "kv_p95_perc": _percentile(b["kv_peaks"], 0.95),
            "kv_max_perc": _percentile(b["kv_peaks"], 1.00),
            "cold_cache_hit_mean": _mean(b["cold_cache"]),
            "warm_cache_hit_mean": _mean(b["warm_cache"]),
            "prompt_kv_pearson_r": _pearson(b["prompt_tokens"], b["req_kv_peaks"]),
            "normal_req_count": len(b["normal_lat"]),
            "rework_req_count": len(b["rework_lat"]),
            "normal_req_mean_latency_ms": _mean(b["normal_lat"]),
            "rework_req_mean_latency_ms": _mean(b["rework_lat"]),
            "normal_req_mean_kv_perc": _mean(b["normal_kv"]),
            "rework_req_mean_kv_perc": _mean(b["rework_kv"]),
        }
    return summary


def simulate_hitl_kv_policies(
    runs_root: Path = RUNS_ROOT,
    concurrencies: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> dict[str, Any]:
    s8 = _read_json(runs_root / "analysis" / "s8_replay_report.json")
    hbm_cap = DEFAULT_HBM_KV_TOKENS
    if isinstance(s8, dict):
        env = s8.get("environment") or {}
        if isinstance(env.get("kv_cache_size_tokens"), (int, float)):
            hbm_cap = int(env["kv_cache_size_tokens"])

    gate_log = _read_json(runs_root / "analysis" / "human_gate_log.json")
    waits_s: list[float] = []
    if isinstance(gate_log, dict):
        for r in gate_log.get("runs") or []:
            for g in r.get("gates") or []:
                if isinstance(g, dict) and isinstance(g.get("wait_ms"), (int, float)):
                    waits_s.append(float(g["wait_ms"]) / 1000.0)
    mean_wait_s = round(sum(waits_s) / len(waits_s), 2) if waits_s else 68.76
    max_wait_s = round(max(waits_s), 2) if waits_s else 303.37

    # Collect real passing 3-family L1+L2 context footprints (max_prompt_tokens) and rework ratios.
    l1_contexts: list[float] = []
    l2_contexts: list[float] = []
    total_tokens_all = 0.0
    exec_rework_tok_est = 0.0
    inter_rework_tok_est = 0.0
    pass_count = 0

    if runs_root.is_dir():
        for rdir in sorted(runs_root.iterdir()):
            if not rdir.is_dir():
                continue
            name = rdir.name
            is_l1_pass = (
                ("-pilot-s" in name or "-modelcmp-" in name)
                and name.startswith("l1-")
                and "qwen7b" not in name
                and "qwen14b" not in name
            )
            is_l2_pass = name.startswith("l2-") and "qwen14b" not in name and "scripted" not in name
            if not (is_l1_pass or is_l2_pass):
                continue
            ev = _read_json(rdir / "eval.json")
            req = _read_json(rdir / "requests.json")
            wf = _read_json(rdir / "workflow.json")
            if not isinstance(ev, dict) or ev.get("status") != "pass":
                continue
            pass_count += 1
            reqs = req.get("requests") if isinstance(req, dict) else []
            pts = [float(r["prompt_tokens"]) for r in (reqs or []) if isinstance(r, dict) and r.get("prompt_tokens")]
            if pts:
                (l2_contexts if is_l2_pass else l1_contexts).append(max(pts))
            run_tok = float((ev.get("token_usage") or {}).get("total_tokens") or 0.0)
            total_tokens_all += run_tok
            inter_tok = float(ev.get("rework_tokens") or 0.0)
            exec_tok = 0.0
            if isinstance(wf, dict):
                seq_to_step = {
                    int(n["seq"]): int(n["step_id"])
                    for n in (wf.get("nodes") or [])
                    if isinstance(n, dict) and n.get("seq") is not None and n.get("step_id") is not None
                }
                rw = (wf.get("derived") or {}).get("rework") or {}
                rw_next_steps: set[int] = set()
                for rw_ev in rw.get("events") or []:
                    if not isinstance(rw_ev, dict) or rw_ev.get("layer") != "execution":
                        continue
                    if rw_ev.get("step_id") is not None:
                        rw_next_steps.add(int(rw_ev["step_id"]) + 1)
                    elif rw_ev.get("seq") is not None and int(rw_ev["seq"]) in seq_to_step:
                        rw_next_steps.add(seq_to_step[int(rw_ev["seq"])] + 1)
                for r in reqs or []:
                    if isinstance(r, dict) and r.get("step_id") is not None and int(r["step_id"]) in rw_next_steps:
                        exec_tok += float(r.get("total_tokens") or 0.0)
            inter_tok = min(inter_tok, run_tok)
            exec_tok = min(exec_tok, max(0.0, run_tok - inter_tok))
            exec_rework_tok_est += exec_tok
            inter_rework_tok_est += inter_tok

    l1_ctx_mean = round(sum(l1_contexts) / len(l1_contexts), 1) if l1_contexts else 18500.0
    l2_ctx_mean = round(sum(l2_contexts) / len(l2_contexts), 1) if l2_contexts else 42000.0
    mixed_ctx = round(0.75 * l1_ctx_mean + 0.25 * l2_ctx_mean, 1)

    # Active vs gate-waiting split under 68.76s human wait vs ~25s active execution per turn-window.
    gate_frac = round(mean_wait_s / (mean_wait_s + 25.0), 4)
    policies_rows: list[dict[str, Any]] = []
    for c in concurrencies:
        waiting_sessions = round(c * gate_frac, 2)
        active_sessions = round(c - waiting_sessions, 2)
        active_kv = round(active_sessions * mixed_ctx, 1)
        waiting_kv = round(waiting_sessions * mixed_ctx, 1)
        total_kv = round(active_kv + waiting_kv, 1)

        # Policy A: HBM-LRU evicts waiting sessions whenever total_kv > hbm_cap.
        overflow_lru = max(0.0, total_kv - hbm_cap)
        evicted_wait_kv = min(waiting_kv, overflow_lru)
        lru_eviction_rate = round(evicted_wait_kv / waiting_kv, 4) if waiting_kv > 0 else 0.0
        lru_cold_reprefill_tokens = round(evicted_wait_kv, 1)

        # Policy B: Naive-Pin keeps waiting KV in HBM, squeezing active KV headroom.
        pin_hbm_util = round(total_kv / hbm_cap, 4)
        pin_active_preempt_risk = round(max(0.0, (total_kv - hbm_cap) / max(1.0, active_kv)), 4)

        # Policy C: Gate-Aware-Offload moves waiting KV to CPU DRAM, keeping HBM for active sessions.
        offload_hbm_util = round(active_kv / hbm_cap, 4)
        offload_dram_mb = round((waiting_kv * 2 * 40 * 8 * 128) / (1024 * 1024), 1)  # GQA ~8 KV heads est.

        policies_rows.append({
            "concurrency": c,
            "active_sessions": active_sessions,
            "waiting_sessions": waiting_sessions,
            "total_kv_tokens": total_kv,
            "hbm_capacity_tokens": hbm_cap,
            "lru_eviction_rate": lru_eviction_rate,
            "lru_cold_reprefill_tokens": lru_cold_reprefill_tokens,
            "pin_hbm_util": pin_hbm_util,
            "pin_active_preempt_pressure": pin_active_preempt_risk,
            "offload_hbm_util": offload_hbm_util,
            "offload_dram_est_mb": offload_dram_mb,
        })

    goodput_all = round(pass_count / (total_tokens_all / 1_000_000.0), 4) if total_tokens_all > 0 else None
    goodput_no_exec = (
        round(pass_count / ((total_tokens_all - exec_rework_tok_est) / 1_000_000.0), 4)
        if total_tokens_all > exec_rework_tok_est else None
    )
    goodput_no_any_rw = (
        round(pass_count / ((total_tokens_all - exec_rework_tok_est - inter_rework_tok_est) / 1_000_000.0), 4)
        if total_tokens_all > (exec_rework_tok_est + inter_rework_tok_est) else None
    )

    window_sensitivity: list[dict[str, Any]] = []
    for active_s in (15.0, 25.0, 45.0):
        g_frac = round(mean_wait_s / (mean_wait_s + active_s), 4)
        for c in (8, 16):
            w_sess = round(c * g_frac, 2)
            a_sess = round(c - w_sess, 2)
            a_kv = round(a_sess * mixed_ctx, 1)
            w_kv = round(w_sess * mixed_ctx, 1)
            tot_kv = round(a_kv + w_kv, 1)
            evict_kv = min(w_kv, max(0.0, tot_kv - hbm_cap))
            window_sensitivity.append({
                "active_window_s": active_s,
                "concurrency": c,
                "gate_wait_duty_fraction": g_frac,
                "lru_eviction_rate": round(evict_kv / w_kv, 4) if w_kv > 0 else 0.0,
                "pin_hbm_util": round(tot_kv / hbm_cap, 4),
                "offload_hbm_util": round(a_kv / hbm_cap, 4),
            })

    return {
        "hbm_kv_capacity_tokens": hbm_cap,
        "human_gate_samples": len(waits_s),
        "human_gate_mean_wait_s": mean_wait_s,
        "human_gate_max_wait_s": max_wait_s,
        "l1_passing_mean_max_prompt_tokens": l1_ctx_mean,
        "l2_passing_mean_max_prompt_tokens": l2_ctx_mean,
        "mixed_session_kv_tokens": mixed_ctx,
        "gate_wait_duty_fraction": gate_frac,
        "policies": policies_rows,
        "window_sensitivity": window_sensitivity,
        "goodput_sensitivity": {
            "passing_runs": pass_count,
            "total_tokens": round(total_tokens_all, 1),
            "goodput_all_passes_per_mtok": goodput_all,
            "goodput_excl_exec_rework": goodput_no_exec,
            "goodput_excl_all_rework": goodput_no_any_rw,
        },
    }


def load_real_hitl_vllm_benchmark(runs_root: Path = RUNS_ROOT) -> dict[str, Any] | None:
    data = _read_json(runs_root / "analysis" / "hitl_kv_real_vllm.json")
    return data if isinstance(data, dict) and isinstance(data.get("modes"), dict) else None


def build_engine_coupling_report(runs_root: Path = RUNS_ROOT) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": "engine_load_coupling.v1",
        "vllm_telemetry": analyze_vllm_telemetry(runs_root=runs_root),
        "hitl_kv_simulation": simulate_hitl_kv_policies(runs_root=runs_root),
    }
    real_bench = load_real_hitl_vllm_benchmark(runs_root=runs_root)
    if real_bench is not None:
        report["hitl_kv_real_vllm"] = real_bench
    return report


def _fmt(v: Any, d: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{d}f}"
    return str(v)


def render_engine_coupling_markdown(report: dict[str, Any]) -> str:
    vt = report["vllm_telemetry"]
    sim = report["hitl_kv_simulation"]
    gs = sim["goodput_sensitivity"]
    lines = [
        "# 轻量化推理引擎负载耦合与 HITL/KV 保留实证报告",
        "",
        "## 1. 40 条真实 vLLM GPU 遥测汇总（150ms 物理采样对齐）",
        "",
        "| 实验臂 | 运行数 | 引擎样本 | 抢占 | KV 均值 / P95 / Max | 冷启缓存命中 | 预热缓存命中 | Prompt-KV 相关 r | 正常请求均值延迟(ms) | 返工请求均值延迟(ms) |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("qwen7b_l1", "qwen14b_l1", "qwen3_30b_l1", "qwen14b_l2"):
        c = vt.get(arm)
        if not c:
            continue
        kv_str = f"{_fmt((c['kv_mean_perc'] or 0)*100, 1)}% / {_fmt((c['kv_p95_perc'] or 0)*100, 1)}% / {_fmt((c['kv_max_perc'] or 0)*100, 1)}%"
        lines.append(
            f"| {c['label']} | {c['runs']} | {c['samples']:,} | {c['preemptions_total']} | {kv_str} | "
            f"{_fmt((c['cold_cache_hit_mean'] or 0)*100, 1)}% | {_fmt((c['warm_cache_hit_mean'] or 0)*100, 1)}% | "
            f"{_fmt(c['prompt_kv_pearson_r'], 4)} | {_fmt(c['normal_req_mean_latency_ms'], 0)} (n={c.get('normal_req_count', 0)}) | {_fmt(c['rework_req_mean_latency_ms'], 0)} (n={c.get('rework_req_count', 0)}) |"
        )
    lines.extend([
        "",
        "## 2. Trace 驱动 HITL 长等待 × KV-Cache 保留策略对比（分析模型，RTX 4090 容量：`{:,}` tokens）".format(sim["hbm_kv_capacity_tokens"]),
        "",
        f"- 校准参数（分析模型）：基于 S6.5 23 次真人审批等待均值 **{sim['human_gate_mean_wait_s']} s**（最大 {sim['human_gate_max_wait_s']} s）与单轮活跃执行窗口 `25 s` 假设，"
        f"结合实测 3 家族通过轨迹单会话峰值上下文 **{sim['mixed_session_kv_tokens']:,.0f} tokens**（L1 均值 {sim['l1_passing_mean_max_prompt_tokens']:,.0f}，L2 均值 {sim['l2_passing_mean_max_prompt_tokens']:,.0f}）与 8-KV-head GQA 估算 DRAM 占用。",
        "",
        "| 并发路数 C | 活跃 / 等待会话 | 总 KV 需求 (tokens) | `HBM-LRU` 驱逐率 | `HBM-LRU` 冷重算 tokens | `Naive-Pin` HBM 利用率 | `Gate-Aware-Offload` HBM 利用率 | Offload DRAM 占用 (MB) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in sim["policies"]:
        lines.append(
            f"| {p['concurrency']} | {p['active_sessions']} / {p['waiting_sessions']} | {p['total_kv_tokens']:,.0f} | "
            f"{p['lru_eviction_rate']*100:.1f}% | {p['lru_cold_reprefill_tokens']:,.0f} | "
            f"{p['pin_hbm_util']*100:.1f}% | **{p['offload_hbm_util']*100:.1f}%** | {p['offload_dram_est_mb']} |"
        )
    lines.extend([
        "",
        "### 2.1 活跃执行窗口假设敏感度扫参（15s / 25s / 45s，C ∈ {8, 16}）",
        "",
        "| 活跃窗口假设 | 并发 C | 门等待占空比 | `HBM-LRU` 驱逐率 | `Naive-Pin` HBM 利用率 | `Gate-Aware-Offload` HBM 利用率 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ws in sim.get("window_sensitivity") or []:
        lines.append(
            f"| {ws['active_window_s']:.0f} s | {ws['concurrency']} | {ws['gate_wait_duty_fraction']*100:.1f}% | "
            f"{ws['lru_eviction_rate']*100:.1f}% | {ws['pin_hbm_util']*100:.1f}% | **{ws['offload_hbm_util']*100:.1f}%** |"
        )
    real_bench = report.get("hitl_kv_real_vllm")
    if isinstance(real_bench, dict) and real_bench.get("modes"):
        kv_cap = real_bench.get("kv_capacity_tokens")
        cap_str = f"{kv_cap:,} tokens" if isinstance(kv_cap, int) else "bounded HBM"
        lines.extend([
            "",
            f"### 2.2 真实并发 vLLM 物理实测对比（`{real_bench.get('model') or 'Qwen3-30B-A3B'}`, HBM KV 容量：{cap_str}）",
            "",
            "| 并发 C | 引擎模式 | 恢复 TTFT 均值 (ms) | 恢复 TTFT P95 (ms) | 前缀命中率 | HBM KV 峰值 | 抢占数 | 吞吐 (tok/s) |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        mode_labels = {
            "no_cache": "No-Cache",
            "hbm_lru": "HBM-LRU (APC)",
            "cpu_kv_offload": "CPU-KV-Offload",
        }
        for c in real_bench.get("concurrencies") or []:
            for m_key in ("no_cache", "hbm_lru", "cpu_kv_offload"):
                m_obj = (real_bench.get("modes") or {}).get(m_key) or {}
                row = next((r for r in (m_obj.get("results") or []) if r.get("concurrency") == c), None)
                if not row:
                    continue
                em = row.get("engine_metrics") or {}
                hit_pct = (
                    f"{row['post_gate_cache_hit_mean']*100:.1f}%"
                    if row.get("post_gate_cache_hit_mean") is not None
                    else "-"
                )
                kv_max_pct = (
                    f"{em['kv_cache_usage_max']*100:.1f}%"
                    if em.get("kv_cache_usage_max") is not None
                    else "-"
                )
                lines.append(
                    f"| {c} | `{mode_labels.get(m_key, m_key)}` | {_fmt(row.get('post_gate_ttft_mean_ms'), 1)} | "
                    f"{_fmt(row.get('post_gate_ttft_p95_ms'), 1)} | {hit_pct} | {kv_max_pct} | "
                    f"{_fmt(em.get('preemptions_delta'), 0)} | {_fmt(row.get('total_tokens_per_sec'), 1)} |"
                )
    lines.extend([
        "",
        "## 3. 两层返工对有效吞吐（Goodput）敏感度",
        "",
        f"- 跨 3 家族 L1+L2 通过样本数：**{gs['passing_runs']}**；全量 Goodput：**{_fmt(gs['goodput_all_passes_per_mtok'], 3)}** pass/Mtok → "
        f"剔除执行层返工：**{_fmt(gs['goodput_excl_exec_rework'], 3)}** pass/Mtok → "
        f"剔除全部两层返工：**{_fmt(gs['goodput_excl_all_rework'], 3)}** pass/Mtok。",
        "",
    ])
    return "\n".join(lines)


def render_vllm_coupling_svg(report: dict[str, Any]) -> str:
    vt = report["vllm_telemetry"]
    arms = [
        ("qwen7b_l1", "Qwen7B L1"),
        ("qwen14b_l1", "Qwen14B L1"),
        ("qwen3_30b_l1", "Qwen3-30B L1"),
        ("qwen14b_l2", "Qwen14B L2"),
    ]
    width = 860
    height = 318
    bar_x = 200
    bar_w = 480
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">vLLM Physical Telemetry: Cold Step-1 vs. Warm Step-3+ Prefix Cache Hit &amp; KV Peak</text>',
        '<rect x="24" y="44" width="12" height="12" fill="#9ca3af"/><text x="42" y="54" font-family="sans-serif" font-size="11" fill="#374151">Cold Cache Hit (Step 1)</text>',
        '<rect x="194" y="44" width="12" height="12" fill="#2563eb"/><text x="212" y="54" font-family="sans-serif" font-size="11" fill="#374151">Warm Cache Hit (Step 3+)</text>',
    ]
    for idx, (k, lbl) in enumerate(arms):
        c = vt.get(k) or {}
        y0 = 72 + idx * 58
        cold = float(c.get("cold_cache_hit_mean") or 0.0)
        warm = float(c.get("warm_cache_hit_mean") or 0.0)
        kv_max = float(c.get("kv_max_perc") or 0.0)
        parts.append(f'<text x="24" y="{y0 + 22}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">{lbl}</text>')
        for r_idx, (val, col) in enumerate(((cold, "#9ca3af"), (warm, "#2563eb"))):
            yy = y0 + r_idx * 20
            w = max(2, int(round(bar_w * val)))
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{bar_w}" height="14" fill="#f3f4f6" rx="3"/>')
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{w}" height="14" fill="{col}" rx="3"/>')
            extra = f" | KV Peak {kv_max*100:.1f}%" if r_idx == 1 else ""
            parts.append(f'<text x="{bar_x + bar_w + 10}" y="{yy + 11}" font-family="sans-serif" font-size="11" fill="#374151">{val*100:.1f}%{extra}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_hitl_kv_svg(report: dict[str, Any]) -> str:
    sim = report["hitl_kv_simulation"]
    policies = sim["policies"]
    width = 860
    height = 300
    bar_x = 180
    bar_w = 500
    max_util = max([float(p["pin_hbm_util"]) for p in policies] + [1.0])
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">HITL Wait KV Pressure: Naive-Pin vs. Gate-Aware-Offload (RTX 4090 123,776 KV Tokens)</text>',
        '<rect x="24" y="44" width="12" height="12" fill="#dc2626"/><text x="42" y="54" font-family="sans-serif" font-size="11" fill="#374151">Naive-Pin HBM Util</text>',
        '<rect x="184" y="44" width="12" height="12" fill="#16a34a"/><text x="202" y="54" font-family="sans-serif" font-size="11" fill="#374151">Gate-Aware-Offload HBM Util</text>',
    ]
    cap_x = bar_x + int(round(bar_w * (1.0 / max_util)))
    parts.append(f'<line x1="{cap_x}" y1="66" x2="{cap_x}" y2="{height - 20}" stroke="#111827" stroke-dasharray="4,3" stroke-width="1.5"/>')
    parts.append(f'<text x="{cap_x + 4}" y="76" font-family="sans-serif" font-size="10" fill="#111827">100% HBM</text>')
    for idx, p in enumerate(policies):
        y0 = 84 + idx * 40
        parts.append(f'<text x="24" y="{y0 + 18}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">C = {p["concurrency"]}</text>')
        for r_idx, (val, col) in enumerate(((p["pin_hbm_util"], "#dc2626"), (p["offload_hbm_util"], "#16a34a"))):
            yy = y0 + r_idx * 15
            w = max(2, int(round(bar_w * (val / max_util))))
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{w}" height="11" fill="{col}" rx="2"/>')
            extra = f" (LRU evict {p['lru_eviction_rate']*100:.0f}%)" if r_idx == 0 and p["lru_eviction_rate"] > 0 else ""
            parts.append(f'<text x="{bar_x + w + 8}" y="{yy + 9}" font-family="sans-serif" font-size="10" fill="#374151">{val*100:.1f}%{extra}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_hitl_kv_real_vllm_svg(report: dict[str, Any]) -> str:
    real_bench = report.get("hitl_kv_real_vllm")
    width = 860
    if not isinstance(real_bench, dict) or not real_bench.get("modes"):
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="120" viewBox="0 0 {width} 120">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            '<text x="24" y="64" font-family="sans-serif" font-size="14" fill="#6b7280">'
            'Real vLLM HITL KV benchmark not yet present (hitl_kv_real_vllm.json).'
            '</text></svg>\n'
        )
    concurrencies = real_bench.get("concurrencies") or [1, 2, 4, 8, 16]
    modes = [
        ("no_cache", "No-Cache", "#9ca3af"),
        ("hbm_lru", "HBM-LRU (APC)", "#dc2626"),
        ("cpu_kv_offload", "CPU-KV-Offload", "#16a34a"),
    ]
    all_ttft: list[float] = []
    for m_key, _, _ in modes:
        for r in ((real_bench.get("modes") or {}).get(m_key) or {}).get("results") or []:
            if isinstance(r.get("post_gate_ttft_mean_ms"), (int, float)):
                all_ttft.append(float(r["post_gate_ttft_mean_ms"]))
    max_ttft = max(all_ttft) if all_ttft else 1000.0
    height = 84 + len(concurrencies) * 52 + 24
    bar_x = 180
    bar_w = 480
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="32" font-family="sans-serif" font-size="16" font-weight="bold" fill="#111827">Real vLLM Post-Gate Resume TTFT (ms): No-Cache vs. HBM-LRU vs. CPU-KV-Offload</text>',
        '<rect x="24" y="44" width="12" height="12" fill="#9ca3af"/><text x="42" y="54" font-family="sans-serif" font-size="11" fill="#374151">No-Cache</text>',
        '<rect x="134" y="44" width="12" height="12" fill="#dc2626"/><text x="152" y="54" font-family="sans-serif" font-size="11" fill="#374151">HBM-LRU (APC)</text>',
        '<rect x="264" y="44" width="12" height="12" fill="#16a34a"/><text x="282" y="54" font-family="sans-serif" font-size="11" fill="#374151">CPU-KV-Offload</text>',
    ]
    for idx, c in enumerate(concurrencies):
        y0 = 76 + idx * 52
        parts.append(f'<text x="24" y="{y0 + 22}" font-family="sans-serif" font-size="12" font-weight="bold" fill="#111827">C = {c}</text>')
        for m_idx, (m_key, _lbl, col) in enumerate(modes):
            rows = ((real_bench.get("modes") or {}).get(m_key) or {}).get("results") or []
            row = next((r for r in rows if r.get("concurrency") == c), None)
            val = float(row.get("post_gate_ttft_mean_ms") or 0.0) if row else 0.0
            hit = row.get("post_gate_cache_hit_mean") if row else None
            yy = y0 + m_idx * 15
            w = max(2, int(round(bar_w * (val / max_ttft)))) if max_ttft > 0 else 2
            parts.append(f'<rect x="{bar_x}" y="{yy}" width="{w}" height="11" fill="{col}" rx="2"/>')
            hit_str = f" | hit {hit*100:.0f}%" if isinstance(hit, (int, float)) else ""
            parts.append(f'<text x="{bar_x + w + 8}" y="{yy + 9}" font-family="sans-serif" font-size="10" fill="#374151">{val:.0f} ms{hit_str}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rep = build_engine_coupling_report(runs_root=args.runs_root)
    jpath = args.out_dir / "engine_load_coupling.json"
    mpath = args.out_dir / "engine_load_coupling.md"
    s1 = args.out_dir / "fig10_engine_load_coupling.svg"
    s2 = args.out_dir / "fig11_hitl_kv_simulation.svg"
    s3 = args.out_dir / "fig12_hitl_kv_real_vllm.svg"
    jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    mpath.write_text(render_engine_coupling_markdown(rep), encoding="utf-8")
    s1.write_text(render_vllm_coupling_svg(rep), encoding="utf-8")
    s2.write_text(render_hitl_kv_svg(rep), encoding="utf-8")
    s3.write_text(render_hitl_kv_real_vllm_svg(rep), encoding="utf-8")
    print(f"wrote {jpath}")
    print(f"wrote {mpath}")
    print(f"wrote {s1}")
    print(f"wrote {s2}")
    print(f"wrote {s3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
