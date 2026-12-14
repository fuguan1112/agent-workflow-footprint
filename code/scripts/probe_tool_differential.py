"""S5(b) tool-declaration differential probe (12 groups: 4 tasks x 3 profiles).

For each task/profile group the same fixed system/user messages and tool
declarations are sent: one `tool_choice=auto` request and one `tool_choice=none`
request (max_tokens=32, matching the S3 calibration request shape), followed by
three consecutive `tool_choice=auto` requests with `max_tokens=1` for warm
prefix-cache accounting. DeepSeek returns an empty visible delta when
`max_tokens=1` truncates the first token, so one extra warm `tool_choice=auto`
request with max_tokens=32 records warm TTFT. The prompt-token difference
between auto and none is recorded as `schema_tokens_est` with method
`differential_probe`; the 12 groups are replay candidates for S8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibrate_tools import SYSTEM, USER, _manifests_for_names
from runner.agent import OpenAIAgent
from runner.config import ROOT, load_dotenv
from runner.tool_pool import PROFILES, resolve_profile

TASKS = ("l1-penguins-001", "l1-iris-001", "l1-swe-001", "l1-swe-002")
SCHEMA_MAX_TOKENS = 32
WARM_LIMIT_MAX_TOKENS = 1
WARM_REPEATS = 3


def _cached_tokens(usage: dict[str, Any]) -> int | None:
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    return cached


def _post_with_retry(agent: OpenAIAgent, body: dict[str, Any]) -> tuple[dict[str, Any], float, int]:
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            data, latency_ms = agent._post(dict(body))
            return data, latency_ms, attempt
        except Exception as exc:  # provider/stream hiccup: retry once or twice
            last_exc = exc
            time.sleep(float(attempt))
    assert last_exc is not None
    raise last_exc


def _run_call(
    agent: OpenAIAgent,
    body: dict[str, Any],
    label: str,
    tool_choice: str,
) -> dict[str, Any]:
    data, latency_ms, attempts = _post_with_retry(agent, body)
    usage = data.get("usage") or {}
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if not content and message.get("reasoning_content"):
        content = str(message.get("reasoning_content"))
    ttft_ms = agent.last_ttft_ms
    return {
        "label": label,
        "tool_choice": tool_choice,
        "max_tokens": body.get("max_tokens"),
        "ttft_ms": ttft_ms,
        "ttft_note": None if ttft_ms is not None else "no_visible_delta_in_stream",
        "latency_ms": latency_ms,
        "attempts": attempts,
        "usage": usage,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": _cached_tokens(usage),
        "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
        "prompt_cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
        "content": str(content)[:120],
        "finish_reason": choice.get("finish_reason"),
        "request_id": data.get("id"),
        "response_model": data.get("model"),
    }


def probe_group(
    task_id: str,
    profile: str,
    cfg: dict[str, Any],
    root: Path,
) -> dict[str, Any]:
    task = json.loads((CODE / "tasks" / task_id / "task.json").read_text(encoding="utf-8"))
    core = list(dict.fromkeys(str(name) for name in (task.get("tools") or [])))
    names = resolve_profile(core, profile)
    manifests = _manifests_for_names(names, root)
    if len(manifests) != len(names):
        raise RuntimeError(f"manifest resolution mismatch for {task_id}/{profile}")
    agent = OpenAIAgent(cfg, manifests, plan_track=False, seed=0)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    agent.messages = messages
    schemas = agent._schemas()
    schema_blob = json.dumps(schemas, ensure_ascii=False, sort_keys=True)
    schema_sha256 = hashlib.sha256(schema_blob.encode("utf-8")).hexdigest()
    stream_opts: dict[str, Any] = {"stream": True, "stream_options": {"include_usage": True}}
    auto_pair_body = agent._body(
        max_tokens=SCHEMA_MAX_TOKENS, tools=schemas, tool_choice="auto", **stream_opts,
    )
    none_body = agent._body(
        max_tokens=SCHEMA_MAX_TOKENS, tools=schemas, tool_choice="none", **stream_opts,
    )
    warm_limit_body = agent._body(
        max_tokens=WARM_LIMIT_MAX_TOKENS, tools=schemas, tool_choice="auto", **stream_opts,
    )
    warm_ttft_body = agent._body(
        max_tokens=SCHEMA_MAX_TOKENS, tools=schemas, tool_choice="auto", **stream_opts,
    )
    auto_meta = agent._capture_request(auto_pair_body)
    none_meta = agent._capture_request(none_body)
    auto_cold = _run_call(agent, auto_pair_body, "auto_cold", "auto")
    time.sleep(0.4)
    none_call = _run_call(agent, none_body, "none", "none")
    warm_limit_calls: list[dict[str, Any]] = []
    for index in range(1, WARM_REPEATS + 1):
        time.sleep(0.4)
        warm_limit_calls.append(_run_call(agent, warm_limit_body, f"auto_warm_max1_{index}", "auto"))
    time.sleep(0.4)
    warm_ttft_call = _run_call(agent, warm_ttft_body, "auto_warm_ttft", "auto")
    auto_prompt = auto_cold.get("prompt_tokens")
    none_prompt = none_call.get("prompt_tokens")
    schema_tokens = None
    if isinstance(auto_prompt, int) and isinstance(none_prompt, int):
        schema_tokens = auto_prompt - none_prompt
    core_set = set(core)
    warm_cache_all = all(
        (call.get("cached_tokens") or 0) > 0 for call in [*warm_limit_calls, warm_ttft_call]
    )
    return {
        "group_id": f"{task_id}-{profile}",
        "task_id": task_id,
        "profile": profile,
        "core_tools": core,
        "tools": names,
        "distractors": [name for name in names if name not in core_set],
        "tools_count": len(manifests),
        "schema_chars": auto_meta["schema_chars"],
        "schema_tokens_est_chars_div_4": round(auto_meta["schema_chars"] / 4),
        "schema_tokens_est": schema_tokens,
        "schema_tokens_method": "differential_probe",
        "schema_tokens_estimated": True,
        "tool_schema_json": schema_blob,
        "tool_schema_sha256": schema_sha256,
        "messages": messages,
        "messages_sha256": auto_meta["messages_sha256"],
        "request_body_sha256_auto": auto_meta["request_body_sha256"],
        "request_body_sha256_none": none_meta["request_body_sha256"],
        "runs": {
            "auto_cold": auto_cold,
            "none": none_call,
            "auto_warm_max1": warm_limit_calls,
            "auto_warm_ttft": warm_ttft_call,
        },
        "warm_cache_hit_all": warm_cache_all,
        "warm_limit_ttft_all_null": all(call.get("ttft_ms") is None for call in warm_limit_calls),
        "replay_candidate": True,
    }


def load_s3_reference(root: Path) -> dict[str, Any]:
    calibration_dir = root / "runs" / "_calibration"
    candidates = sorted(calibration_dir.glob("calibration_*.json"))
    if not candidates:
        return {"found": False}
    path = candidates[-1]
    report = json.loads(path.read_text(encoding="utf-8"))
    by_size = {int(item["size"]): item for item in report.get("sizes", [])}
    zero = by_size.get(0)
    forty = by_size.get(40)
    if not zero or not forty:
        return {"found": False, "path": str(path)}
    prompt0 = (zero.get("runs") or [{}])[0].get("prompt_tokens")
    prompt40 = (forty.get("runs") or [{}])[0].get("prompt_tokens")
    delta = None
    if isinstance(prompt0, int) and isinstance(prompt40, int):
        delta = prompt40 - prompt0
    return {
        "found": True,
        "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
        "model": report.get("model"),
        "prompt_tokens_0": prompt0,
        "prompt_tokens_40": prompt40,
        "prompt_tokens_delta": delta,
        "schema_chars_40": forty.get("schema_chars"),
        "schema_tokens_est_40": forty.get("schema_tokens_est"),
    }


def _pct_diff(value: int | None, reference: int | None) -> float | None:
    if not isinstance(value, int) or not isinstance(reference, int) or reference == 0:
        return None
    return round((value - reference) * 100.0 / reference, 3)


def summarize_probe(groups: list[dict[str, Any]], s3: dict[str, Any]) -> dict[str, Any]:
    delta_ref = s3.get("prompt_tokens_delta")
    est_ref = s3.get("schema_tokens_est_40")
    rows = []
    for group in groups:
        est = group.get("schema_tokens_est")
        runs = group.get("runs") or {}
        warm_limit = runs.get("auto_warm_max1") or []
        warm_ttft = runs.get("auto_warm_ttft") or {}
        rows.append({
            "group_id": group.get("group_id"),
            "task_id": group.get("task_id"),
            "profile": group.get("profile"),
            "tools_count": group.get("tools_count"),
            "schema_chars": group.get("schema_chars"),
            "schema_tokens_est": est,
            "vs_s3_prompt_delta_pct": _pct_diff(est, delta_ref),
            "vs_s3_schema_est_pct": _pct_diff(est, est_ref),
            "warm_cache_hit_all": group.get("warm_cache_hit_all"),
            "auto_prompt_tokens": (runs.get("auto_cold") or {}).get("prompt_tokens"),
            "none_prompt_tokens": (runs.get("none") or {}).get("prompt_tokens"),
            "auto_cold_ttft_ms": (runs.get("auto_cold") or {}).get("ttft_ms"),
            "warm_max1_cached_tokens": [call.get("cached_tokens") for call in warm_limit],
            "warm_max1_ttft_ms": [call.get("ttft_ms") for call in warm_limit],
            "warm_ttft_ms": warm_ttft.get("ttft_ms"),
            "warm_ttft_cached_tokens": warm_ttft.get("cached_tokens"),
        })
    pool40_rows = [row for row in rows if row["profile"] == "pool40"]
    pool40_ok_delta = bool(pool40_rows) and all(
        row["vs_s3_prompt_delta_pct"] is not None and abs(row["vs_s3_prompt_delta_pct"]) <= 10.0
        for row in pool40_rows
    )
    pool40_ok_est = bool(pool40_rows) and all(
        row["vs_s3_schema_est_pct"] is not None and abs(row["vs_s3_schema_est_pct"]) <= 10.0
        for row in pool40_rows
    )
    return {
        "group_count": len(groups),
        "warm_cache_hit_all": all(bool(group.get("warm_cache_hit_all")) for group in groups),
        "pool40_within_10pct_vs_s3_prompt_delta": pool40_ok_delta,
        "pool40_within_10pct_vs_s3_schema_est": pool40_ok_est,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    if not os.environ.get(args.api_key_env):
        print(f"missing API key: {args.api_key_env}")
        return 2
    root = CODE
    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()] or list(TASKS)
    cfg = {
        "kind": "openai",
        "model": args.model,
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
        "temperature": 0.0,
        "stream": True,
        "max_tokens": SCHEMA_MAX_TOKENS,
    }
    groups: list[dict[str, Any]] = []
    for task_id in tasks:
        for profile in PROFILES:
            group = probe_group(task_id, profile, cfg, root)
            groups.append(group)
            runs = group["runs"]
            print(
                f"{group['group_id']}: tools={group['tools_count']} "
                f"chars={group['schema_chars']} est={group['schema_tokens_est']} "
                f"auto={runs['auto_cold']['prompt_tokens']} none={runs['none']['prompt_tokens']} "
                f"warm_cached={[c.get('cached_tokens') for c in runs['auto_warm_max1']] + [runs['auto_warm_ttft'].get('cached_tokens')]} "
                f"ttft={[runs['auto_cold'].get('ttft_ms'), runs['auto_warm_ttft'].get('ttft_ms')]}",
                flush=True,
            )
    s3 = load_s3_reference(root)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "base_url": args.base_url,
        "schema_max_tokens": SCHEMA_MAX_TOKENS,
        "warm_limit_max_tokens": WARM_LIMIT_MAX_TOKENS,
        "warm_repeats": WARM_REPEATS,
        "system_sha256": hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
        "user": USER,
        "s3_reference": s3,
        "groups": groups,
    }
    report["summary"] = summarize_probe(groups, s3)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) if args.out else (root / "runs" / "_calibration" / f"schema_probe_{stamp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())