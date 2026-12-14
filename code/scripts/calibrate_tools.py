"""Day-1 tool calibration: schema tax at 0 / 5 / 20 / 40 declared tools.

One fixed prompt and output budget are sent repeatedly per declared tool count.
The first call sees a cold prefix; later calls should hit the provider prefix
cache. The JSON report keeps raw usage/request fields and the SVG plots prompt
tokens, cached tokens and TTFT so billing and cache accounting can be checked
before any full agent run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from runner.agent import OpenAIAgent
from runner.config import ROOT, load_dotenv
from runner.tool_pool import CORE_RESEARCH, MOCK_MANIFESTS, resolve_profile
from runner.tools import build_registry

SYSTEM = (
    "You are a tool-using agent. Read the task, call tools when needed, "
    "and only submit after the requested file/answer exists. "
    "Never invent tool output. Paths are relative to the episode workspace."
)
USER = "Reply with the single word READY. Do not call a tool."
SIZES = (0, 5, 20, 40)


def _names_for_size(size: int) -> list[str]:
    if size == 0:
        return []
    if size == 5:
        return list(CORE_RESEARCH)
    if size == 20:
        return resolve_profile(CORE_RESEARCH, "pool20")
    if size == 40:
        return resolve_profile(CORE_RESEARCH, "pool40")
    raise ValueError(f"unsupported calibration size: {size}")


def _manifests_for_names(names: list[str], root: Path) -> list[dict[str, Any]]:
    """Resolve manifest declarations without running any service-backed tool."""
    out: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in names:
        if name in MOCK_MANIFESTS:
            out.append(dict(MOCK_MANIFESTS[name]))
        else:
            missing.append(name)
    if missing:
        workspace = root / "runs" / "_calibration" / "_manifest_workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        registry = build_registry(workspace, None, missing)
        try:
            for name in missing:
                out.append(dict(registry.get(name).manifest))
        finally:
            registry.close()
    return out


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def summarize_sizes(sizes: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in sizes:
        runs = item.get("runs") or []
        if not runs:
            continue
        cold = runs[0]
        warm = runs[1:]
        rows.append({
            "size": item["size"],
            "tools_count": item["tools_count"],
            "schema_chars": item["schema_chars"],
            "schema_tokens_est": item["schema_tokens_est"],
            "prompt_tokens": [run.get("prompt_tokens") for run in runs],
            "cached_tokens": [run.get("cached_tokens") for run in runs],
            "ttft_ms": [run.get("ttft_ms") for run in runs],
            "cold_prompt_tokens": cold.get("prompt_tokens"),
            "warm_prompt_tokens": _mean([r.get("prompt_tokens") or 0 for r in warm]) if warm else None,
            "cold_cached_tokens": cold.get("cached_tokens"),
            "warm_cached_tokens": _mean([r.get("cached_tokens") or 0 for r in warm]) if warm else None,
            "cold_ttft_ms": cold.get("ttft_ms"),
            "warm_ttft_ms": _mean([r.get("ttft_ms") or 0 for r in warm]) if warm else None,
        })
    zero = next((row for row in rows if row["size"] == 0), None)
    forty = next((row for row in rows if row["size"] == 40), None)
    ratio = None
    if zero and forty and zero.get("warm_prompt_tokens"):
        ratio = round(float(forty["warm_prompt_tokens"]) / float(zero["warm_prompt_tokens"]), 3)
    return {
        "rows": rows,
        "size_40_to_0_prompt_tokens_ratio": ratio,
        "warm_cache_hit_all": all(
            (row.get("warm_cached_tokens") or 0) > 0 for row in rows if row["size"] > 0
        ),
    }


def _esc(value: Any) -> str:
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _panel(
    title: str,
    rows: list[dict[str, Any]],
    key: str,
    x0: int,
    top: int,
    plot_w: int,
    plot_h: int,
    unit: str,
) -> list[str]:
    cold_vals: list[float] = []
    warm_vals: list[float] = []
    for row in rows:
        values = row.get(key) or []
        cold_vals.append(float(values[0]) if values and values[0] is not None else 0.0)
        rest = [float(v) for v in values[1:] if v is not None]
        warm_vals.append(sum(rest) / len(rest) if rest else 0.0)
    series = [("cold", "#1f4e79", cold_vals), ("warm", "#c55a11", warm_vals)]
    ymax = max([1.0] + [v for _, _, vals in series for v in vals])
    ymax *= 1.18
    lines: list[str] = []
    lines.append(f'<text x="{x0}" y="{top - 18}" font-size="14" font-weight="bold" fill="#222">{_esc(title)}</text>')
    for tick in range(5):
        y = top + plot_h - int(plot_h * tick / 4)
        val = ymax * tick / 4
        lines.append(f'<line x1="{x0}" y1="{y}" x2="{x0 + plot_w}" y2="{y}" stroke="#e5e7eb" stroke-width="1"/>')
        label = f"{val:.3g}"
        lines.append(f'<text x="{x0 - 6}" y="{y + 4}" font-size="10" text-anchor="end" fill="#555">{_esc(label)}</text>')
    n = max(1, len(rows))
    xs = [x0 + int(plot_w * (i + 0.5) / n) for i in range(len(rows))]
    lines.append(f'<line x1="{x0}" y1="{top + plot_h}" x2="{x0 + plot_w}" y2="{top + plot_h}" stroke="#888" stroke-width="1"/>')
    for idx, row in enumerate(rows):
        lines.append(f'<text x="{xs[idx]}" y="{top + plot_h + 16}" font-size="10" text-anchor="middle" fill="#333">{_esc(row["size"])}</text>')
    for name, color, vals in series:
        points: list[str] = []
        for idx, val in enumerate(vals):
            y = top + plot_h - int(plot_h * (val / ymax))
            points.append(f"{xs[idx]},{y}")
            lines.append(f'<circle cx="{xs[idx]}" cy="{y}" r="3.5" fill="{color}"/>')
            shown = round(val, 1) if val else 0
            lines.append(f'<text x="{xs[idx]}" y="{y - 7}" font-size="9" text-anchor="middle" fill="{color}">{_esc(shown)}</text>')
        if len(points) > 1:
            lines.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
    lx = x0 + 4
    ly = top + 12
    for idx, (name, color, _vals) in enumerate(series):
        lines.append(f'<rect x="{lx + idx * 48}" y="{ly - 8}" width="9" height="9" fill="{color}"/>')
        lines.append(f'<text x="{lx + idx * 48 + 13}" y="{ly}" font-size="10" fill="#333">{name}</text>')
    lines.append(f'<text x="{x0 + plot_w}" y="{top - 18}" font-size="10" text-anchor="end" fill="#666">{_esc(unit)}</text>')
    return lines


def render_calibration_svg(report: dict[str, Any], out_path: str | Path) -> Path:
    rows = (report.get("summary") or {}).get("rows") or []
    width, height = 1020, 340
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="28" font-size="17" font-weight="bold" fill="#111">Tool schema calibration — model {_esc(report.get("model"))}</text>',
        f'<text x="{width - 24}" y="28" font-size="11" text-anchor="end" fill="#666">cold = first call; warm = mean of later calls</text>',
    ]
    specs = [
        ("Prompt tokens per request", "prompt_tokens", "tokens"),
        ("Cached prompt tokens", "cached_tokens", "tokens"),
        ("First-token TTFT", "ttft_ms", "ms"),
    ]
    if rows:
        for idx, (title, key, unit) in enumerate(specs):
            x0 = 72 + idx * 325
            lines.extend(_panel(title, rows, key, x0, 86, 270, 190, unit))
        ratio = (report.get("summary") or {}).get("size_40_to_0_prompt_tokens_ratio")
        lines.append(
            f'<text x="24" y="{height - 18}" font-size="11" fill="#444">40-tool / 0-tool prompt-token ratio: {_esc(ratio)} · warm cache hit: {_esc((report.get("summary") or {}).get("warm_cache_hit_all"))}</text>'
        )
    else:
        lines.append(f'<text x="24" y="100" font-size="13" fill="#666">no calibration rows</text>')
    lines.append("</svg>")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="")
    parser.add_argument("--svg", default="")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")

    if not os.environ.get(args.api_key_env):
        print(f"missing API key: {args.api_key_env}")
        return 2

    root = Path(__file__).resolve().parents[1]
    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "repeats": args.repeats,
        "system_sha256": hashlib.sha256(SYSTEM.encode("utf-8")).hexdigest(),
        "user": USER,
        "sizes": [],
    }

    for size in SIZES:
        names = _names_for_size(size)
        manifests = _manifests_for_names(names, root)
        if len(manifests) != len(names):
            raise RuntimeError(f"manifest resolution mismatch for size {size}: {len(manifests)} != {len(names)}")
        cfg = {
            "kind": "openai",
            "model": args.model,
            "base_url": args.base_url,
            "api_key_env": args.api_key_env,
            "temperature": args.temperature,
            "stream": True,
            "max_tokens": args.max_tokens,
        }
        agent = OpenAIAgent(cfg, manifests, plan_track=False, seed=0)
        agent.messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ]
        extra: dict[str, Any] = {
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if manifests:
            extra["tools"] = agent._schemas()
            # tool_choice="none" makes the provider skip tool-schema accounting
            # entirely (observed 2026-12-13); auto is what real agent runs use.
            extra["tool_choice"] = "auto"
        body = agent._body(**extra)
        meta = agent._capture_request(body)
        runs: list[dict[str, Any]] = []
        for repeat in range(max(1, args.repeats)):
            data, latency_ms = agent._post(dict(body))
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            cached = details.get("cached_tokens")
            if cached is None:
                cached = usage.get("prompt_cache_hit_tokens")
            choice = (data.get("choices") or [{}])[0]
            runs.append({
                "repeat": repeat,
                "ttft_ms": agent.last_ttft_ms,
                "latency_ms": latency_ms,
                "usage": usage,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cached_tokens": cached,
                "prompt_cache_hit_tokens": usage.get("prompt_cache_hit_tokens"),
                "prompt_cache_miss_tokens": usage.get("prompt_cache_miss_tokens"),
                "content": (choice.get("message") or {}).get("content", ""),
                "finish_reason": choice.get("finish_reason"),
                "request_id": data.get("id"),
            })
            time.sleep(0.8)
        report["sizes"].append({
            "size": size,
            "tools_count": len(manifests),
            "schema_chars": meta["schema_chars"],
            "schema_tokens_est": round(meta["schema_chars"] / 4),
            "messages_sha256": meta["messages_sha256"],
            "request_body_sha256": meta["request_body_sha256"],
            "tools": names,
            "runs": runs,
        })
        print(
            f"size={size:>2} tools={len(manifests):>2} schema_chars={meta['schema_chars']:>5} "
            f"ttft_ms={[run['ttft_ms'] for run in runs]} prompt_tokens="
            f"{[run['prompt_tokens'] for run in runs]} cached={[run['cached_tokens'] for run in runs]}",
            flush=True,
        )

    report["summary"] = summarize_sizes(report["sizes"])
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) if args.out else (root / "runs" / "_calibration" / f"calibration_{stamp}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    svg = Path(args.svg) if args.svg else out.with_suffix(".svg")
    render_calibration_svg(report, svg)
    print(f"wrote {out}")
    print(f"wrote {svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
