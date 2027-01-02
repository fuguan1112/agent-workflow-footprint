"""Export sanitized Dataset Release v1.0 tables, interop traces, manifest, and privacy/license audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_ROOT.parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import analyze_plan_divergence as div_mod  # noqa: E402
from runner.workflow import build_workflow  # noqa: E402

RUNS_ROOT = CODE_ROOT / "runs"
DEFAULT_OUT_DIR = RUNS_ROOT / "release_v1"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9]{15,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{15,}"),
    re.compile(r"(?:DEEPSEEK|QWEN|KIMI|OPENROUTER|OPENAI|GEMINI)_API_KEY\s*=\s*\S+"),
)
_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:\\+Users\\+[^\\\"\s]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/+Users/+[^/\"\s]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\+dsh-worker\\+[^\"\s]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:/+dsh-worker/+[^\"\s]+", re.IGNORECASE),
    re.compile(r"/root/autodl[^\"\s]*"),
)
_EMAIL_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z0-9._%+-]+@(?:stu\d+\.)?jnu\.edu\.cn", re.IGNORECASE),
)


def sanitize_string(text: str) -> str:
    out = text
    for pat in _SECRET_PATTERNS:
        out = pat.sub("<REDACTED_SECRET>", out)
    for pat in _PATH_PATTERNS:
        out = pat.sub("<HOST_PATH>", out)
    for pat in _EMAIL_PII_PATTERNS:
        out = pat.sub("<REDACTED_EMAIL>", out)
    return out


def sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_string(value)
    if isinstance(value, list):
        return [sanitize_value(v) for v in value]
    if isinstance(value, dict):
        return {k: sanitize_value(v) for k, v in value.items()}
    return value


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except OSError:
        pass
    return None


def _release_cohort(run_id: str) -> str | None:
    if run_id.startswith("_") or "scripted" in run_id or "qwen36flash" in run_id:
        return None
    if "-s65-" in run_id:
        return "L1-s65-human-gate"
    return div_mod.classify_run_id(run_id)


def _iter_release_runs(runs_root: Path) -> list[tuple[str, Path]]:
    selected: list[tuple[str, Path]] = []
    for rdir in div_mod._iter_run_dirs(runs_root):
        cohort = _release_cohort(rdir.name)
        if cohort is not None:
            selected.append((cohort, rdir))
    return selected


def _load_task_licenses(tasks_root: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not tasks_root.is_dir():
        return out
    for tdir in sorted(tasks_root.iterdir()):
        tpath = tdir / "task.json"
        if not tdir.is_dir() or not tpath.is_file():
            continue
        data = _read_json(tpath)
        if isinstance(data, dict):
            tid = str(data.get("task_id") or tdir.name)
            out[tid] = {
                "license": str(data.get("license") or ""),
                "source": str(data.get("source") or ""),
                "family": str(data.get("family") or ""),
            }
    return out


def _parquet_safe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize nested structs or mixed-type columns to UTF-8 JSON strings for Parquet."""
    cols: list[str] = []
    seen_cols: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen_cols:
                seen_cols.add(k)
                cols.append(k)

    stringify_cols: set[str] = set()
    for col in cols:
        kinds: set[str] = set()
        for row in rows:
            v = row.get(col)
            if v is None:
                continue
            if isinstance(v, (dict, list)):
                kinds.add("nested")
            elif isinstance(v, bool):
                kinds.add("bool")
            elif isinstance(v, (int, float)):
                kinds.add("num")
            elif isinstance(v, str):
                kinds.add("str")
            else:
                kinds.add("other")
        if "nested" in kinds or "other" in kinds or len(kinds) > 1:
            stringify_cols.add(col)

    out: list[dict[str, Any]] = []
    for row in rows:
        clean: dict[str, Any] = {}
        for col in cols:
            v = row.get(col)
            if v is not None and col in stringify_cols:
                clean[col] = json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
            else:
                clean[col] = v
        out.append(clean)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    parquet_written = False
    parquet_file: str | None = None
    parquet_bytes: int | None = None
    parquet_sha256: str | None = None
    parquet_error: str | None = None
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        if rows:
            pq_path = path.with_suffix(".parquet")
            try:
                table = pa.Table.from_pylist(rows)
                pq.write_table(table, pq_path, compression="snappy")
            except Exception:
                safe_rows = _parquet_safe_rows(rows)
                table = pa.Table.from_pylist(safe_rows)
                pq.write_table(table, pq_path, compression="snappy")
            if pq_path.is_file() and pq.read_metadata(pq_path).num_rows == len(rows):
                parquet_written = True
                parquet_file = pq_path.name
                parquet_bytes = pq_path.stat().st_size
                parquet_sha256 = _sha256_file(pq_path)
    except Exception as exc:
        parquet_written = False
        parquet_error = f"{type(exc).__name__}: {exc}"
    return {
        "file": path.name,
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "parquet_written": parquet_written,
        "parquet_file": parquet_file,
        "parquet_bytes": parquet_bytes,
        "parquet_sha256": parquet_sha256,
        "parquet_error": parquet_error,
    }


def _render_hf_dataset_card(
    *,
    episodes_count: int,
    formal_tasks_count: int,
    cohort_counts: dict[str, int],
    files_meta: dict[str, dict[str, Any]],
) -> str:
    configs = [
        ("episodes", "tables/episodes.parquet", True),
        ("workflows", "tables/workflows.parquet", False),
        ("requests", "tables/requests.parquet", False),
        ("tools", "tables/tools.parquet", False),
        ("stages", "tables/stages.parquet", False),
        ("engine_metrics", "tables/engine_metrics.parquet", False),
        ("otel_genai_spans", "interop/otel_genai_spans.parquet", False),
        ("aiperf_replay_traces", "interop/aiperf_replay_traces.parquet", False),
    ]
    lines = [
        "---",
        "license: mit",
        "language:",
        "- en",
        "- zh",
        "pretty_name: Agent Complex-Task Workflow & Spatiotemporal Load Dataset (v1.0)",
        "size_categories:",
        "- n<1K",
        "tags:",
        "- agent",
        "- workflow",
        "- llm-systems",
        "- vllm",
        "- kv-cache",
        "- trace-dataset",
        "configs:",
    ]
    for cfg_name, pq_rel, is_default in configs:
        lines.append(f"- config_name: {cfg_name}")
        if is_default:
            lines.append("  default: true")
        lines.extend([
            "  data_files:",
            "  - split: train",
            f"    path: {pq_rel}",
        ])
    lines.extend([
        "---",
        "",
        "# Agent Complex-Task Workflow & Spatiotemporal Load Dataset (Release v1.0)",
        "",
        f"Sanitized, reproducible release bundle containing **{episodes_count}** canonical episodes across **{formal_tasks_count}** formal tasks.",
        "",
        "## Quick Start (`datasets`)",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        "episodes = load_dataset(\"./release_v1\", name=\"episodes\", split=\"train\")",
        "requests = load_dataset(\"./release_v1\", name=\"requests\", split=\"train\")",
        "engine = load_dataset(\"./release_v1\", name=\"engine_metrics\", split=\"train\")",
        "```",
        "",
        "## Tables & Row Counts",
        "",
        "| Subset | Parquet Path | Rows | Parquet Bytes |",
        "| --- | --- | ---: | ---: |",
    ])
    for cfg_name, pq_rel, _ in configs:
        jsonl_key = pq_rel.replace(".parquet", ".jsonl")
        meta = files_meta.get(jsonl_key) or {}
        rows_n = meta.get("rows", 0)
        pq_b = meta.get("parquet_bytes") or "-"
        lines.append(f"| `{cfg_name}` | `{pq_rel}` | {rows_n:,} | {pq_b} |")
    lines.extend([
        "",
        "## Cohort Breakdown",
        "",
        "| Cohort | Episodes |",
        "| --- | ---: |",
    ])
    for cid, cnt in sorted(cohort_counts.items()):
        lines.append(f"| `{cid}` | {cnt} |")
    lines.extend([
        "",
        "## Licensing",
        "",
        "- Runner code & documentation: MIT.",
        "- Synthetic task fixtures: CC-BY-4.0; QuixBugs & ClassEval derivatives: MIT.",
        "",
    ])
    return "\n".join(lines)


def audit_release_dir(release_dir: Path, tasks_root: Path = CODE_ROOT / "tasks") -> dict[str, Any]:
    secret_hits: list[dict[str, Any]] = []
    path_hits: list[dict[str, Any]] = []
    pii_hits: list[dict[str, Any]] = []

    scan_files = sorted(release_dir.rglob("*.jsonl"))
    readme_hf = release_dir / "README.md"
    if readme_hf.is_file():
        scan_files.append(readme_hf)

    for fpath in scan_files:
        rel = str(fpath.relative_to(release_dir)).replace("\\", "/")
        with fpath.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, 1):
                for pat in _SECRET_PATTERNS:
                    if pat.search(line):
                        secret_hits.append({"file": rel, "line": idx, "pattern": pat.pattern})
                for pat in _PATH_PATTERNS:
                    if pat.search(line):
                        path_hits.append({"file": rel, "line": idx, "pattern": pat.pattern})
                for pat in _EMAIL_PII_PATTERNS:
                    if pat.search(line):
                        pii_hits.append({"file": rel, "line": idx, "pattern": pat.pattern})

    licenses = _load_task_licenses(tasks_root)
    formal_tasks = {k: v for k, v in licenses.items() if k != "fs-001"}
    missing_license = sorted(k for k, v in formal_tasks.items() if not v.get("license") or not v.get("source"))

    ok = (len(secret_hits) == 0) and (len(path_hits) == 0) and (len(pii_hits) == 0) and (len(missing_license) == 0)
    return {
        "schema_version": "release_audit.v1",
        "ok": ok,
        "secret_leaks": len(secret_hits),
        "host_path_leaks": len(path_hits),
        "pii_email_leaks": len(pii_hits),
        "formal_tasks_audited": len(formal_tasks),
        "tasks_missing_license_or_source": missing_license,
        "sample_hits": {
            "secret": secret_hits[:5],
            "host_path": path_hits[:5],
            "pii_email": pii_hits[:5],
        },
    }


def export_release_bundle(
    runs_root: Path = RUNS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    tasks_root: Path = CODE_ROOT / "tasks",
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tables_dir = out_dir / "tables"
    interop_dir = out_dir / "interop"
    tables_dir.mkdir(parents=True, exist_ok=True)
    interop_dir.mkdir(parents=True, exist_ok=True)

    task_licenses = _load_task_licenses(tasks_root)
    cohort_counts: Counter[str] = Counter()

    episodes_rows: list[dict[str, Any]] = []
    workflows_rows: list[dict[str, Any]] = []
    requests_rows: list[dict[str, Any]] = []
    tools_rows: list[dict[str, Any]] = []
    stages_rows: list[dict[str, Any]] = []
    engine_rows: list[dict[str, Any]] = []
    otel_rows: list[dict[str, Any]] = []
    aiperf_rows: list[dict[str, Any]] = []

    for cohort, rdir in _iter_release_runs(runs_root):
        ev = _read_json(rdir / "eval.json")
        if not isinstance(ev, dict):
            continue
        rm = _read_json(rdir / "run_meta.json") or {}
        wf = _read_json(rdir / "workflow.json")
        if not isinstance(wf, dict):
            try:
                wf = build_workflow(rdir)
            except Exception:
                wf = None
        req_doc = _read_json(rdir / "requests.json")
        tools_doc = _read_json(rdir / "tools.json")
        stages_doc = _read_json(rdir / "stages.json")

        ep_id = rdir.name
        cohort_counts[cohort] += 1
        task_id = str(ev.get("task_id") or rm.get("task_id") or "")
        pa = ev.get("plan_alignment") if isinstance(ev.get("plan_alignment"), dict) else {}
        wf_sum = wf.get("summary") if isinstance(wf, dict) and isinstance(wf.get("summary"), dict) else {}
        wf_drv = wf.get("derived") if isinstance(wf, dict) and isinstance(wf.get("derived"), dict) else {}
        by_layer = ((wf_drv.get("rework") or {}).get("by_layer") or {}) if isinstance(wf_drv.get("rework"), dict) else {}
        tok_usage = ev.get("token_usage") if isinstance(ev.get("token_usage"), dict) else {}
        t_meta = task_licenses.get(task_id, {})

        exec_rw = wf_sum.get("rework_execution_count")
        if exec_rw is None:
            exec_rw = (by_layer.get("execution") or {}).get("count", 0)
        inter_rw = wf_sum.get("rework_interaction_count")
        if inter_rw is None:
            inter_rw = (by_layer.get("interaction") or {}).get("count", 0)

        reqs = req_doc.get("requests") if isinstance(req_doc, dict) and isinstance(req_doc.get("requests"), list) else []
        prompt_sum = sum(float(r.get("prompt_tokens") or 0) for r in reqs if isinstance(r, dict))
        cached_sum = sum(float(r.get("cached_tokens") or 0) for r in reqs if isinstance(r, dict))
        cache_reported = any(isinstance(r, dict) and r.get("cached_tokens") is not None for r in reqs)
        ttfts = [float(r["ttft_ms"]) for r in reqs if isinstance(r, dict) and r.get("ttft_ms") is not None]

        episodes_rows.append(sanitize_value({
            "episode_id": ep_id,
            "cohort": cohort,
            "task_id": task_id,
            "task_license": t_meta.get("license") or None,
            "task_source": t_meta.get("source") or None,
            "model": rm.get("model") or wf_sum.get("model"),
            "planner_model": ((rm.get("planner") or {}).get("model") if isinstance(rm.get("planner"), dict) else None),
            "tool_profile": rm.get("tool_profile") or wf_sum.get("tool_profile"),
            "seed": rm.get("seed"),
            "status": ev.get("status"),
            "score": ev.get("score"),
            "error_class": rm.get("error_class") or ev.get("status_detail"),
            "tokens": tok_usage.get("total_tokens") or wf_sum.get("tokens") or rm.get("tokens"),
            "plan_tokens": tok_usage.get("plan_tokens") or wf_sum.get("plan_tokens") or rm.get("plan_tokens"),
            "exec_tokens": tok_usage.get("exec_tokens") or wf_sum.get("exec_tokens"),
            "steps": wf_sum.get("steps") or rm.get("steps"),
            "llm_calls": wf_sum.get("llm_calls") or rm.get("llm_calls"),
            "tool_calls": wf_sum.get("tool_calls") or rm.get("tool_calls"),
            "plan_relation": pa.get("plan_relation") or ev.get("plan_relation"),
            "joint_outcome": ev.get("joint_outcome"),
            "plan_coverage": pa.get("plan_coverage"),
            "order_violations": pa.get("order_violations"),
            "depth_ratio": pa.get("depth_ratio"),
            "rework_execution_count": int(exec_rw or 0),
            "rework_interaction_count": int(inter_rw or 0),
            "gate_mode": ev.get("gate_mode"),
            "gate_simulated": ev.get("gate_simulated"),
            "gate_wait_ms": ev.get("gate_wait_ms"),
            "cache_hit_ratio": round(cached_sum / prompt_sum, 4) if prompt_sum > 0 and cache_reported else None,
            "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
            "engine_metrics_present": (rdir / "engine_metrics.jsonl").is_file(),
        }))

        if isinstance(wf, dict):
            workflows_rows.append(sanitize_value({
                "episode_id": ep_id,
                "cohort": cohort,
                "task_id": task_id,
                "summary": wf_sum,
                "derived": wf_drv,
            }))

        trace_id = hashlib.sha256(ep_id.encode("utf-8")).hexdigest()[:32]
        plan_rel = pa.get("plan_relation") or ev.get("plan_relation")
        for r in reqs:
            if not isinstance(r, dict):
                continue
            clean_req = sanitize_value({k: v for k, v in r.items() if k != "messages"})
            requests_rows.append({"episode_id": ep_id, "cohort": cohort, **clean_req})

            req_idx = int(r.get("request_index") or 0)
            span_id = hashlib.sha256(f"{ep_id}:{req_idx}".encode("utf-8")).hexdigest()[:16]
            st_u = r.get("started_at_unix")
            ed_u = r.get("ended_at_unix")
            otel_rows.append({
                "trace_id": trace_id,
                "span_id": span_id,
                "name": f"gen_ai.chat.{r.get('phase') or 'exec'}",
                "start_time_unix_nano": int(float(st_u) * 1e9) if isinstance(st_u, (int, float)) else None,
                "end_time_unix_nano": int(float(ed_u) * 1e9) if isinstance(ed_u, (int, float)) else None,
                "attributes": {
                    "gen_ai.request.model": r.get("model"),
                    "gen_ai.usage.input_tokens": r.get("prompt_tokens"),
                    "gen_ai.usage.output_tokens": r.get("completion_tokens"),
                    "gen_ai.usage.cache_read_input_tokens": r.get("cached_tokens"),
                    "agent.episode_id": ep_id,
                    "agent.cohort": cohort,
                    "agent.stage": r.get("stage"),
                    "agent.plan_relation": plan_rel,
                },
            })
            aiperf_rows.append({
                "episode_id": ep_id,
                "cohort": cohort,
                "model": r.get("model"),
                "request_index": req_idx,
                "input_length": r.get("prompt_tokens"),
                "output_length": r.get("completion_tokens"),
                "cached_tokens": r.get("cached_tokens"),
                "ttft_ms": r.get("ttft_ms"),
                "latency_ms": r.get("latency_ms"),
                "gate_wait_ms": ev.get("gate_wait_ms"),
                "status": ev.get("status"),
            })

        t_calls = tools_doc.get("tool_calls") if isinstance(tools_doc, dict) and isinstance(tools_doc.get("tool_calls"), list) else []
        for tc in t_calls:
            if isinstance(tc, dict):
                tools_rows.append({"episode_id": ep_id, "cohort": cohort, **sanitize_value(tc)})

        st_list = stages_doc.get("stages") if isinstance(stages_doc, dict) and isinstance(stages_doc.get("stages"), list) else []
        for st in st_list:
            if isinstance(st, dict):
                stages_rows.append({"episode_id": ep_id, "cohort": cohort, **sanitize_value(st)})

        em_path = rdir / "engine_metrics.jsonl"
        if em_path.is_file():
            for line in em_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    em = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(em, dict):
                    engine_rows.append({"episode_id": ep_id, "cohort": cohort, **sanitize_value(em)})

    files_meta = {
        "tables/episodes.jsonl": _write_jsonl(tables_dir / "episodes.jsonl", episodes_rows),
        "tables/workflows.jsonl": _write_jsonl(tables_dir / "workflows.jsonl", workflows_rows),
        "tables/requests.jsonl": _write_jsonl(tables_dir / "requests.jsonl", requests_rows),
        "tables/tools.jsonl": _write_jsonl(tables_dir / "tools.jsonl", tools_rows),
        "tables/stages.jsonl": _write_jsonl(tables_dir / "stages.jsonl", stages_rows),
        "tables/engine_metrics.jsonl": _write_jsonl(tables_dir / "engine_metrics.jsonl", engine_rows),
        "interop/otel_genai_spans.jsonl": _write_jsonl(interop_dir / "otel_genai_spans.jsonl", otel_rows),
        "interop/aiperf_replay_traces.jsonl": _write_jsonl(interop_dir / "aiperf_replay_traces.jsonl", aiperf_rows),
    }

    manifest = {
        "schema_version": "release_bundle.v1",
        "dataset_version": "v1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_head(),
        "formal_tasks_count": sum(1 for k in task_licenses if k != "fs-001"),
        "episodes_exported": len(episodes_rows),
        "cohort_counts": dict(sorted(cohort_counts.items())),
        "excluded_patterns": ["_*", "*scripted*", "*qwen36flash*"],
        "files": files_meta,
    }
    (out_dir / "release_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        _render_hf_dataset_card(
            episodes_count=len(episodes_rows),
            formal_tasks_count=manifest["formal_tasks_count"],
            cohort_counts=manifest["cohort_counts"],
            files_meta=files_meta,
        ),
        encoding="utf-8",
    )

    audit = audit_release_dir(out_dir, tasks_root=tasks_root)
    (out_dir / "release_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    audit_md = "\n".join([
        "# Dataset Release v1.0 脱敏与许可审计报告",
        "",
        f"- 审计结果：**{'PASS' if audit['ok'] else 'FAIL'}**",
        f"- 导出 Episode 数：**{len(episodes_rows)}**；正式任务许可审计数：**{audit['formal_tasks_audited']}**",
        f"- 密钥泄露命中数：**{audit['secret_leaks']}**",
        f"- 宿主机路径泄露命中数：**{audit['host_path_leaks']}**",
        f"- 个人邮箱 PII 泄露命中数：**{audit['pii_email_leaks']}**",
        f"- 缺失许可/来源的任务数：**{len(audit['tasks_missing_license_or_source'])}**",
        "",
    ])
    (out_dir / "release_audit.md").write_text(audit_md, encoding="utf-8")
    return {"manifest": manifest, "audit": audit}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tasks-root", type=Path, default=CODE_ROOT / "tasks")
    args = parser.parse_args(argv)
    res = export_release_bundle(runs_root=args.runs_root, out_dir=args.out_dir, tasks_root=args.tasks_root)
    parquet_written_count = sum(1 for v in res["manifest"]["files"].values() if v.get("parquet_written"))
    print(json.dumps({
        "episodes_exported": res["manifest"]["episodes_exported"],
        "parquet_files_written": parquet_written_count,
        "audit_ok": res["audit"]["ok"],
        "secret_leaks": res["audit"]["secret_leaks"],
        "host_path_leaks": res["audit"]["host_path_leaks"],
        "pii_email_leaks": res["audit"]["pii_email_leaks"],
    }, ensure_ascii=False, indent=2))
    return 0 if res["audit"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
