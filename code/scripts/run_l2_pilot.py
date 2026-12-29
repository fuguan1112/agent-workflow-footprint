"""Run and summarize the 4 L2 heterogeneous long-horizon tasks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
if str(CODE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT / "scripts"))

import pilot_report  # noqa: E402
from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.orchestrator import run_episode  # noqa: E402
from verify_l2_tasks import L2_TASKS  # noqa: E402

L2_VARIANTS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "agent_model": "deepseek-flash",
        "planner_provider": "deepseek",
        "planner_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "qwen14b": {
        "agent_model": "Qwen2.5-14B-Instruct-AWQ",
        "planner_provider": "vllm",
        "planner_model": "Qwen2.5-14B-Instruct-AWQ",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "max_tokens": 4096,
        "planner_max_tokens": 2048,
        "engine_metrics": True,
        "host": {"id": "autodl-gpu", "location": "cloud_vm", "role": "measurement"},
    },
    "qwen35flash": {
        "agent_model": "qwen3.5-flash",
        "planner_provider": "qwen",
        "planner_model": "qwen3.5-flash",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "temperature": 0.2,
        "planner_extra_body": {"enable_thinking": False},
        "agent_extra_body": {"thinking_budget": 8192},
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "gate_max_tokens": 2048,
        "engine_metrics": False,
    },
    "qwen36flash": {
        "agent_model": "qwen3.6-flash",
        "planner_provider": "qwen",
        "planner_model": "qwen3.6-flash",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "temperature": 0.2,
        "planner_extra_body": {"enable_thinking": False},
        "agent_extra_body": {"thinking_budget": 8192},
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "gate_max_tokens": 2048,
        "engine_metrics": False,
    },
    "kimi32flash": {
        "agent_model": "kimi-k3.2-flash",
        "planner_provider": "kimi",
        "planner_model": "kimi-k3.2-flash",
        "base_url": "https://api.moonshot.cn/v1",
        "api_key_env": "KIMI_API_KEY",
        "temperature": 1.0,
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "gate_max_tokens": 2048,
        "engine_metrics": False,
    },
}


def episode_id(task_id: str, variant: str = "deepseek", seed: int = 0, profile: str = "oracle") -> str:
    return f"{task_id}-{variant}-s{seed}-{profile}"


def build_l2_episode(
    task_id: str,
    variant: str = "deepseek",
    seed: int = 0,
    profile: str = "oracle",
) -> dict[str, Any]:
    spec = L2_VARIANTS[variant]
    task = json.loads((ROOT / "tasks" / task_id / "task.json").read_text(encoding="utf-8"))
    has_gate = "gate.request" in (task.get("tools") or [])
    ep: dict[str, Any] = {
        "episode_id": episode_id(task_id, variant=variant, seed=seed, profile=profile),
        "task": f"tasks/{task_id}/task.json",
        "agent": {
            "kind": "openai",
            "model": spec["agent_model"],
            "base_url": spec["base_url"],
            "api_key_env": spec["api_key_env"],
            "temperature": float(spec.get("temperature", 0.2)),
            "max_tokens": int(spec["max_tokens"]),
            "stream": True,
            **({"extra_body": dict(spec["agent_extra_body"])} if spec.get("agent_extra_body") else {}),
        },
        "planner": {
            "enabled": True,
            "provider": spec["planner_provider"],
            "model": spec["planner_model"],
            "base_url": spec["base_url"],
            "api_key_env": spec["api_key_env"],
            "temperature": float(spec.get("temperature", 0.2)),
            "max_tokens": int(spec["planner_max_tokens"]),
            "timeout_s": 120,
            "stream": True,
            **({"extra_body": dict(spec["planner_extra_body"])} if spec.get("planner_extra_body") else {}),
        },
        "tool_profile": profile,
        "gate_mode": "llm_user" if has_gate else "scripted_user",
        "gate_policy_id": "human_calibrated" if has_gate else "lenient",
        "limits": {
            "max_steps": task["budget"]["max_steps"],
            "max_tool_calls": task["budget"]["max_tool_calls"],
            "max_tokens": task["budget"]["max_tokens"],
        },
        "sampling": {"hz": 50},
        "tools": list(task["tools"]),
        "seed": seed,
        "parallelism": 1,
    }
    if has_gate and variant != "deepseek":
        ep["gate_llm"] = {
            "base_url": spec["base_url"],
            "model": spec["agent_model"],
            "api_key_env": spec["api_key_env"],
            "temperature": float(spec.get("temperature", 0.2)),
            "max_tokens": int(spec.get("gate_max_tokens", 512)),
        }
    if spec.get("engine_metrics"):
        ep["engine_metrics"] = {"enabled": True, "interval_ms": 150}
    if spec.get("host"):
        host_cfg = dict(spec["host"])
        env_host = os.environ.get("RUNNER_HOST_ID", "").strip()
        if env_host:
            host_cfg["id"] = env_host
        env_gpu = os.environ.get("RUNNER_GPU_NAME", "").strip()
        if env_gpu:
            host_cfg["gpu"] = env_gpu
        ep["host"] = host_cfg
    return ep


def ensure_l2_episode(
    task_id: str,
    variant: str = "deepseek",
    seed: int = 0,
    profile: str = "oracle",
    force: bool = False,
) -> Path:
    ep_path = ROOT / "episodes" / f"{episode_id(task_id, variant=variant, seed=seed, profile=profile)}.yaml"
    if ep_path.is_file() and not force:
        return ep_path
    ep = build_l2_episode(task_id, variant=variant, seed=seed, profile=profile)
    ep_path.write_text(json.dumps(ep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ep_path


def run_l2_batch(
    *,
    variant: str = "deepseek",
    tasks: tuple[str, ...] = L2_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    profile: str = "oracle",
    force: bool = False,
) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    if L2_VARIANTS.get(variant, {}).get("api_key_env") == "VLLM_API_KEY":
        os.environ.setdefault("VLLM_API_KEY", "EMPTY")
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for task_id in tasks:
            ep_id = episode_id(task_id, variant=variant, seed=seed, profile=profile)
            ep_path = ensure_l2_episode(task_id, variant=variant, seed=seed, profile=profile, force=force)
            run_dir = ROOT / "runs" / ep_id
            if (run_dir / "eval.json").is_file() and not force:
                results.append({"run_id": ep_id, "action": "skipped-existing"})
                print(f"[skip] {ep_id}", flush=True)
                continue
            print(f"[run] {ep_id}", flush=True)
            res = run_episode(ep_path, runs_dir=ROOT / "runs", force=force)
            ev = res.get("eval") or {}
            record = {
                "run_id": ep_id,
                "action": "ran",
                "status": ev.get("status"),
                "score": ev.get("score"),
                "tokens": res.get("tokens"),
            }
            results.append(record)
            print(f"[done] {ep_id} status={record['status']} score={record['score']} tokens={record['tokens']}", flush=True)
    return results


def build_l2_report(
    runs_root: Path | None = None,
    *,
    variant: str = "deepseek",
    tasks: tuple[str, ...] = L2_TASKS,
    seeds: tuple[int, ...] = (0, 1),
    profile: str = "oracle",
) -> dict[str, Any]:
    rdir = runs_root or (ROOT / "runs")
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for task_id in tasks:
            ep_id = episode_id(task_id, variant=variant, seed=seed, profile=profile)
            run_dir = rdir / ep_id
            col = pilot_report.collect_run_dir(run_dir) if run_dir.is_dir() else None
            if col:
                rows.append(col["row"])
            else:
                rows.append({"run_id": ep_id, "task_id": task_id, "seed": seed, "status": "pending"})
    present = [r for r in rows if r.get("status") != "pending"]
    passed = [r for r in present if r.get("status") == "pass"]
    return {
        "schema_version": "l2_pilot_report.v1",
        "variant": variant,
        "profile": profile,
        "seeds": list(seeds),
        "tasks": list(tasks),
        "runs_expected": len(rows),
        "runs_present": len(present),
        "pass_count": len(passed),
        "rows": rows,
    }


def render_l2_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# L2 异构长程任务运行报告",
        "",
        f"- 变体：`{report['variant']}`；Profile：`{report['profile']}`；Seeds：{report['seeds']}；已有/预期：{report['runs_present']}/{report['runs_expected']}（通过：{report['pass_count']}）。",
        "",
        "| Run ID | 任务 | Seed | 状态 | 得分 | Tokens | 步数 | 工具调用 | 执行层返工 | 交互层返工 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["rows"]:
        lines.append(
            f"| `{r['run_id']}` | `{r['task_id']}` | {r['seed']} | {r.get('status')} | "
            f"{r.get('score', '-')} | {r.get('tokens', '-')} | {r.get('steps', '-')} | "
            f"{r.get('tool_calls', '-')} | {r.get('rework_execution_count', '-')} | {r.get('rework_interaction_count', '-')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(L2_VARIANTS), default="deepseek")
    parser.add_argument("--task", action="append", choices=L2_TASKS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--profile", default="oracle")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)

    tasks = tuple(args.task) if args.task else L2_TASKS
    seeds = tuple(args.seed) if args.seed else (0, 1)

    if args.generate_only:
        paths = [
            str(ensure_l2_episode(task_id, variant=args.variant, seed=seed, profile=args.profile, force=args.force))
            for seed in seeds
            for task_id in tasks
        ]
        print(json.dumps({"generated": paths}, ensure_ascii=False, indent=2))
        return 0
    if args.run:
        res = run_l2_batch(variant=args.variant, tasks=tasks, seeds=seeds, profile=args.profile, force=args.force)
        print(json.dumps({"ran": res}, ensure_ascii=False, indent=2))
    if args.report or not args.run:
        rep = build_l2_report(variant=args.variant, tasks=tasks, seeds=seeds, profile=args.profile)
        out_dir = ROOT / "runs" / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "" if args.variant == "deepseek" else f"_{args.variant}"
        jpath = out_dir / f"l2_pilot_report{suffix}.json"
        mpath = out_dir / f"l2_pilot_report{suffix}.md"
        jpath.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        mpath.write_text(render_l2_markdown(rep), encoding="utf-8")
        print(f"wrote {jpath}")
        print(f"wrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
