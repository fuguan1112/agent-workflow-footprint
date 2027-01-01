"""Real concurrent vLLM HITL gate-wait vs. KV-Cache retention benchmark (stdlib-only)."""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_METRIC_LINE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(?:\{.*\})?\s+(\S+)(?:\s+.*)?$")
_KV_CACHE_SIZE_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens", re.IGNORECASE)
_METRIC_KEYS = (
    "kv_cache_usage_perc",
    "num_preemptions_total",
    "num_requests_waiting",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
)
_METRIC_CANDIDATES: dict[str, tuple[str, ...]] = {
    "kv_cache_usage_perc": ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"),
    "num_preemptions_total": ("vllm:num_preemptions_total",),
    "num_requests_waiting": ("vllm:num_requests_waiting",),
    "prefix_cache_queries_total": ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"),
    "prefix_cache_hits_total": ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"),
}


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 3) if vals else None


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 3)


def parse_vllm_kv_capacity_tokens(log_path: Path | None) -> int | None:
    """Extract GPU KV cache size in tokens from a vLLM startup log."""
    if log_path is None or not log_path.is_file():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = _KV_CACHE_SIZE_RE.search(text)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse key vLLM Prometheus counters and gauges."""
    found: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _METRIC_LINE_RE.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        for key, cands in _METRIC_CANDIDATES.items():
            if name in cands and key not in found:
                found[key] = val
    return found


def build_session_prefix(
    mode: str,
    concurrency: int,
    session_id: int,
    target_prompt_tokens: int = 14000,
) -> str:
    """Build a unique ~target_prompt_tokens trace prefix so sessions never cross-hit KV blocks."""
    header = (
        f"[HITL-BENCH] mode={mode} concurrency={concurrency} session={session_id} "
        f"task=l2-workflow-trace-{mode}-c{concurrency}-s{session_id}\n"
        "You are executing a long-horizon engineering workflow with periodic human approval gates.\n"
    )
    unit = (
        f"TraceBlock[{mode}|c={concurrency}|sid={session_id}]: "
        "Step observation shows telemetry alignment across planner DAG node, tool schema validation, "
        "workspace artifact diff verification, regression pytest check, and KV-cache prefix retention.\n"
    )
    # ~3.6 chars per token conservative estimate for English + identifiers
    target_chars = max(1000, int(target_prompt_tokens * 3.6))
    parts = [header]
    idx = 0
    total_len = len(header)
    while total_len < target_chars:
        chunk = f"#{idx:04d} {unit}"
        parts.append(chunk)
        total_len += len(chunk)
        idx += 1
    return "".join(parts)


class _MetricsSampler:
    """Background 150ms /metrics poller."""

    def __init__(self, base_url: str, interval_s: float = 0.15) -> None:
        self.url = f"{base_url.rstrip('/')}/metrics"
        self.interval_s = interval_s
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with _NO_PROXY_OPENER.open(self.url, timeout=5.0) as resp:
                    text = resp.read().decode("utf-8", errors="replace")
                parsed = parse_prometheus_metrics(text)
                if parsed:
                    self.samples.append(parsed)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summarize(self) -> dict[str, Any]:
        kvs = [s["kv_cache_usage_perc"] for s in self.samples if "kv_cache_usage_perc" in s]
        waits = [s["num_requests_waiting"] for s in self.samples if "num_requests_waiting" in s]
        preempts = [s["num_preemptions_total"] for s in self.samples if "num_preemptions_total" in s]
        queries = [s["prefix_cache_queries_total"] for s in self.samples if "prefix_cache_queries_total" in s]
        hits = [s["prefix_cache_hits_total"] for s in self.samples if "prefix_cache_hits_total" in s]
        q_delta = (queries[-1] - queries[0]) if len(queries) >= 2 else 0.0
        h_delta = (hits[-1] - hits[0]) if len(hits) >= 2 else 0.0
        return {
            "samples": len(self.samples),
            "kv_cache_usage_mean": _mean(kvs),
            "kv_cache_usage_p95": _percentile(kvs, 0.95),
            "kv_cache_usage_max": _percentile(kvs, 1.0),
            "num_requests_waiting_max": max(waits) if waits else 0.0,
            "preemptions_delta": round(max(0.0, preempts[-1] - preempts[0]), 2) if len(preempts) >= 2 else 0.0,
            "prefix_cache_queries_delta": round(max(0.0, q_delta), 1),
            "prefix_cache_hits_delta": round(max(0.0, h_delta), 1),
            "prefix_cache_hit_ratio": round(h_delta / q_delta, 4) if q_delta > 0 else None,
        }


def _stream_chat_request(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    with _NO_PROXY_OPENER.open(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body_str = line[5:].strip()
            if body_str == "[DONE]":
                break
            try:
                evt = json.loads(body_str)
            except json.JSONDecodeError:
                continue
            if isinstance(evt.get("usage"), dict) and evt["usage"]:
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(txt)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = latency_ms
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    ptd = usage.get("prompt_tokens_details") or {}
    cached_tok = ptd.get("cached_tokens")
    if cached_tok is None:
        cached_tok = usage.get("cached_tokens")
    cached_val = int(cached_tok) if isinstance(cached_tok, (int, float)) else None
    return {
        "ok": True,
        "ttft_ms": round(ttft_ms, 2),
        "latency_ms": round(latency_ms, 2),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "cached_tokens": cached_val,
        "cache_hit_ratio": round(cached_val / prompt_tok, 4) if (cached_val is not None and prompt_tok > 0) else None,
        "reply": "".join(chunks) or "Acknowledged; continuing workflow.",
    }


def _run_session(
    base_url: str,
    model: str,
    mode: str,
    concurrency: int,
    session_id: int,
    target_prompt_tokens: int,
    gate_wait_s: float,
    turns: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    start_delay = (session_id / max(1, concurrency)) * gate_wait_s
    if start_delay > 0:
        time.sleep(start_delay)
    prefix = build_session_prefix(mode, concurrency, session_id, target_prompt_tokens=target_prompt_tokens)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": "You are a concise engineering agent. Reply in one short sentence."},
        {"role": "user", "content": f"{prefix}\n\n[Turn 1] Summarize readiness and await gate approval."},
    ]
    records: list[dict[str, Any]] = []
    for turn in range(1, turns + 1):
        try:
            res = _stream_chat_request(base_url, model, messages, max_tokens=max_tokens)
            res["turn"] = turn
            res["session_id"] = session_id
            records.append(res)
            messages.append({"role": "assistant", "content": res["reply"]})
        except Exception as exc:
            records.append({
                "ok": False,
                "turn": turn,
                "session_id": session_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
            break
        if turn < turns:
            if gate_wait_s > 0:
                time.sleep(gate_wait_s)
            messages.append({
                "role": "user",
                "content": f"[Gate Approved #{turn}] Proceed with turn {turn + 1} verification and confirm status.",
            })
    return records


def run_concurrency_level(
    base_url: str,
    model: str,
    mode: str,
    concurrency: int,
    target_prompt_tokens: int,
    gate_wait_s: float,
    turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    sampler = _MetricsSampler(base_url=base_url, interval_s=0.15)
    sampler.start()
    t0 = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                _run_session,
                base_url,
                model,
                mode,
                concurrency,
                sid,
                target_prompt_tokens,
                gate_wait_s,
                turns,
                max_tokens,
            )
            for sid in range(concurrency)
        ]
        for fut in futs:
            all_records.extend(fut.result())
    elapsed_s = max(0.001, time.perf_counter() - t0)
    sampler.stop()

    ok_recs = [r for r in all_records if r.get("ok")]
    err_recs = [r for r in all_records if not r.get("ok")]
    cold_recs = [r for r in ok_recs if r.get("turn") == 1]
    resume_recs = [r for r in ok_recs if int(r.get("turn") or 0) >= 2]
    total_tok = sum(int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0) for r in ok_recs)
    completed_sessions = sum(
        1 for sid in range(concurrency)
        if sum(1 for r in ok_recs if r.get("session_id") == sid) == turns
    )
    return {
        "concurrency": concurrency,
        "sessions_completed": completed_sessions,
        "requests_ok": len(ok_recs),
        "requests_error": len(err_recs),
        "errors": [r.get("error") for r in err_recs[:5]],
        "wall_time_s": round(elapsed_s, 3),
        "cold_ttft_mean_ms": _mean([float(r["ttft_ms"]) for r in cold_recs]),
        "cold_ttft_p95_ms": _percentile([float(r["ttft_ms"]) for r in cold_recs], 0.95),
        "post_gate_ttft_mean_ms": _mean([float(r["ttft_ms"]) for r in resume_recs]),
        "post_gate_ttft_p50_ms": _percentile([float(r["ttft_ms"]) for r in resume_recs], 0.50),
        "post_gate_ttft_p95_ms": _percentile([float(r["ttft_ms"]) for r in resume_recs], 0.95),
        "post_gate_latency_mean_ms": _mean([float(r["latency_ms"]) for r in resume_recs]),
        "post_gate_latency_p95_ms": _percentile([float(r["latency_ms"]) for r in resume_recs], 0.95),
        "post_gate_cache_hit_mean": _mean([
            float(r["cache_hit_ratio"]) for r in resume_recs if r.get("cache_hit_ratio") is not None
        ]),
        "mean_prompt_tokens": _mean([float(r["prompt_tokens"]) for r in ok_recs]),
        "post_gate_resumes_per_sec": round(len(resume_recs) / elapsed_s, 4),
        "goodput_sessions_per_min": round(completed_sessions / (elapsed_s / 60.0), 3),
        "total_tokens_per_sec": round(total_tok / elapsed_s, 1),
        "engine_metrics": sampler.summarize(),
    }


def merge_mode_reports(paths: list[Path], out_path: Path) -> dict[str, Any]:
    """Merge per-mode benchmark JSON files into a unified hitl_kv_real_vllm.v1 artifact."""
    modes: dict[str, Any] = {}
    model_name = None
    kv_cap = None
    concurrencies: list[int] = []
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        mode = str(data["mode"])
        modes[mode] = {
            "kv_capacity_tokens": data.get("kv_capacity_tokens"),
            "results": data.get("results") or [],
        }
        model_name = model_name or data.get("model")
        if kv_cap is None and data.get("kv_capacity_tokens") is not None:
            kv_cap = data.get("kv_capacity_tokens")
        if not concurrencies:
            concurrencies = [int(r["concurrency"]) for r in (data.get("results") or [])]

    merged = {
        "schema_version": "hitl_kv_real_vllm.v1",
        "model": model_name,
        "kv_capacity_tokens": kv_cap,
        "concurrencies": concurrencies,
        "modes": modes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--mode", choices=("no_cache", "hbm_lru", "cpu_kv_offload"), default="hbm_lru")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--target-prompt-tokens", type=int, default=14000)
    parser.add_argument("--gate-wait-s", type=float, default=8.0)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--vllm-log", type=Path, default=None)
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.merge:
        merged = merge_mode_reports(args.merge, args.out)
        print(f"merged {len(merged['modes'])} modes -> {args.out}")
        return 0

    base_root = args.base_url.rstrip("/")
    v1_url = base_root if base_root.endswith("/v1") else f"{base_root}/v1"
    metrics_base = base_root[:-3] if base_root.endswith("/v1") else base_root
    # Use v1_url for chat and metrics_base for /metrics via run_concurrency_level:
    # _MetricsSampler appends /metrics and _stream_chat_request appends /chat/completions.
    results: list[dict[str, Any]] = []
    for c in args.concurrencies:
        print(f"[HITL-KV] mode={args.mode} C={c} ...", flush=True)
        # Pass base without /v1 to _MetricsSampler? Keep separate:
        sampler = _MetricsSampler(base_url=metrics_base, interval_s=0.15)
        sampler.start()
        t0 = time.perf_counter()
        all_records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=c) as pool:
            futs = [
                pool.submit(
                    _run_session,
                    v1_url,
                    args.model,
                    args.mode,
                    c,
                    sid,
                    args.target_prompt_tokens,
                    args.gate_wait_s,
                    args.turns,
                    args.max_tokens,
                )
                for sid in range(c)
            ]
            for fut in futs:
                all_records.extend(fut.result())
        elapsed_s = max(0.001, time.perf_counter() - t0)
        sampler.stop()

        ok_recs = [r for r in all_records if r.get("ok")]
        err_recs = [r for r in all_records if not r.get("ok")]
        cold_recs = [r for r in ok_recs if r.get("turn") == 1]
        resume_recs = [r for r in ok_recs if int(r.get("turn") or 0) >= 2]
        total_tok = sum(int(r.get("prompt_tokens") or 0) + int(r.get("completion_tokens") or 0) for r in ok_recs)
        completed_sessions = sum(
            1 for sid in range(c)
            if sum(1 for r in ok_recs if r.get("session_id") == sid) == args.turns
        )
        row = {
            "concurrency": c,
            "sessions_completed": completed_sessions,
            "requests_ok": len(ok_recs),
            "requests_error": len(err_recs),
            "errors": [r.get("error") for r in err_recs[:5]],
            "wall_time_s": round(elapsed_s, 3),
            "cold_ttft_mean_ms": _mean([float(r["ttft_ms"]) for r in cold_recs]),
            "cold_ttft_p95_ms": _percentile([float(r["ttft_ms"]) for r in cold_recs], 0.95),
            "post_gate_ttft_mean_ms": _mean([float(r["ttft_ms"]) for r in resume_recs]),
            "post_gate_ttft_p50_ms": _percentile([float(r["ttft_ms"]) for r in resume_recs], 0.50),
            "post_gate_ttft_p95_ms": _percentile([float(r["ttft_ms"]) for r in resume_recs], 0.95),
            "post_gate_latency_mean_ms": _mean([float(r["latency_ms"]) for r in resume_recs]),
            "post_gate_latency_p95_ms": _percentile([float(r["latency_ms"]) for r in resume_recs], 0.95),
            "post_gate_cache_hit_mean": _mean([
                float(r["cache_hit_ratio"]) for r in resume_recs if r.get("cache_hit_ratio") is not None
            ]),
            "mean_prompt_tokens": _mean([float(r["prompt_tokens"]) for r in ok_recs]),
            "post_gate_resumes_per_sec": round(len(resume_recs) / elapsed_s, 4),
            "goodput_sessions_per_min": round(completed_sessions / (elapsed_s / 60.0), 3),
            "total_tokens_per_sec": round(total_tok / elapsed_s, 1),
            "engine_metrics": sampler.summarize(),
        }
        results.append(row)
        print(
            f"[HITL-KV] mode={args.mode} C={c} ok={row['requests_ok']} err={row['requests_error']} "
            f"post_ttft={row['post_gate_ttft_mean_ms']}ms hit={row['post_gate_cache_hit_mean']} "
            f"kv_max={row['engine_metrics'].get('kv_cache_usage_max')}",
            flush=True,
        )

    payload = {
        "schema_version": "hitl_kv_mode_run.v1",
        "mode": args.mode,
        "model": args.model,
        "kv_capacity_tokens": parse_vllm_kv_capacity_tokens(args.vllm_log),
        "target_prompt_tokens": args.target_prompt_tokens,
        "gate_wait_s": args.gate_wait_s,
        "turns": args.turns,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
