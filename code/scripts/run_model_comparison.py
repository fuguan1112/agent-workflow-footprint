"""Prepare and run the small cross-model comparison on the existing 8 L1 tasks.

Baseline: the existing deepseek-flash pilot-s0-oracle runs (one per task).
Comparison arm: deepseek-v4-pro as the executor model, keeping the planner
(deepseek-chat), seed, oracle tool profile, scripted_user lenient gate policy,
and per-task limits identical. Output runs are named l1-<task>-modelcmp-v4pro-s0-oracle
and are intentionally excluded from the l1-*-pilot-s*-* S6 matrix pattern.
"""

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

from runner.config import ROOT, load_dotenv  # noqa: E402
from runner.orchestrator import run_episode  # noqa: E402
from run_s6_matrix import LIMITS_BY_TASK, TASKS  # noqa: E402

VARIANTS: dict[str, dict[str, Any]] = {
    "flash": {
        "agent_model": "deepseek-flash",
        "label": "deepseek-flash",
        "family": "deepseek",
        "endpoint_label": "DeepSeek Cloud API",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "planner_provider": "deepseek",
        "planner_model": "deepseek-chat",
        "planner_base_url": "https://api.deepseek.com",
        "planner_api_key_env": "DEEPSEEK_API_KEY",
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "v4pro": {
        "agent_model": "deepseek-v4-pro",
        "label": "DeepSeek-V4-Pro",
        "family": "deepseek",
        "endpoint_label": "DeepSeek Cloud API",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        "planner_provider": "deepseek",
        "planner_model": "deepseek-chat",
        "planner_base_url": "https://api.deepseek.com",
        "planner_api_key_env": "DEEPSEEK_API_KEY",
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "qwen35flash": {
        "agent_model": "qwen3.5-flash",
        "label": "Qwen3.5-Flash (API)",
        "family": "qwen",
        "endpoint_label": "Alibaba DashScope API",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "temperature": 0.2,
        "planner_provider": "qwen",
        "planner_model": "qwen3.5-flash",
        "planner_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "planner_api_key_env": "QWEN_API_KEY",
        "planner_temperature": 0.2,
        "planner_extra_body": {"enable_thinking": False},
        "agent_extra_body": {"thinking_budget": 8192},
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "qwen36flash": {
        "agent_model": "qwen3.6-flash",
        "label": "Qwen3.6-Flash (API)",
        "family": "qwen",
        "endpoint_label": "Alibaba DashScope API",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "QWEN_API_KEY",
        "temperature": 0.2,
        "planner_provider": "qwen",
        "planner_model": "qwen3.6-flash",
        "planner_base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "planner_api_key_env": "QWEN_API_KEY",
        "planner_temperature": 0.2,
        # deepseek-chat (the DeepSeek planner) is non-thinking; match it on the planner track.
        # Without this, qwen3.6-flash spent 81,920 reasoning tokens / 520 s on one plan.
        "planner_extra_body": {"enable_thinking": False},
        # Executor keeps native thinking; budget is only a runaway guard.
        "agent_extra_body": {"thinking_budget": 8192},
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "kimi32flash": {
        "agent_model": "kimi-k3.2-flash",
        "label": "Kimi-K3.2-Flash (API)",
        "family": "kimi",
        "endpoint_label": "Moonshot Cloud API",
        "base_url": "https://api.moonshot.cn/v1",
        "api_key_env": "KIMI_API_KEY",
        "temperature": 1.0,
        "planner_provider": "kimi",
        "planner_model": "kimi-k3.2-flash",
        "planner_base_url": "https://api.moonshot.cn/v1",
        "planner_api_key_env": "KIMI_API_KEY",
        "planner_temperature": 1.0,
        "max_tokens": 8192,
        "planner_max_tokens": 8192,
        "engine_metrics": False,
    },
    "qwen7b": {
        "agent_model": "Qwen2.5-7B-Instruct",
        "label": "Qwen2.5-7B-Instruct (vLLM)",
        "family": "qwen",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "planner_provider": "vllm",
        "planner_model": "Qwen2.5-7B-Instruct",
        "planner_base_url": "http://127.0.0.1:8000/v1",
        "planner_api_key_env": "VLLM_API_KEY",
        "max_tokens": 4096,
        "planner_max_tokens": 2048,
        "engine_metrics": True,
        "host": {"id": "autodl-gpu", "location": "cloud_vm", "role": "measurement"},
    },
    "qwen14b": {
        "agent_model": "Qwen2.5-14B-Instruct-AWQ",
        "label": "Qwen2.5-14B-Instruct-AWQ (vLLM)",
        "family": "qwen",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "planner_provider": "vllm",
        "planner_model": "Qwen2.5-14B-Instruct-AWQ",
        "planner_base_url": "http://127.0.0.1:8000/v1",
        "planner_api_key_env": "VLLM_API_KEY",
        "max_tokens": 4096,
        "planner_max_tokens": 2048,
        "engine_metrics": True,
        "host": {"id": "autodl-gpu", "location": "cloud_vm", "role": "measurement"},
    },
    "qwen3_30b": {
        "agent_model": "Qwen3-30B-A3B-Instruct-2507",
        "label": "Qwen3-30B-A3B-Instruct (vLLM)",
        "family": "qwen",
        "endpoint_label": "AutoDL RTX 6000D vLLM (BF16)",
        "base_url": "http://127.0.0.1:8000/v1",
        "api_key_env": "VLLM_API_KEY",
        "temperature": 0.2,
        "planner_provider": "vllm",
        "planner_model": "Qwen3-30B-A3B-Instruct-2507",
        "planner_base_url": "http://127.0.0.1:8000/v1",
        "planner_api_key_env": "VLLM_API_KEY",
        "planner_temperature": 0.2,
        "max_tokens": 8192,
        "planner_max_tokens": 4096,
        "engine_metrics": True,
        "host": {"id": "autodl-gpu", "location": "cloud_vm", "role": "measurement"},
    },
}
PLANNER_MODEL = "deepseek-chat"
SEED = 0
PROFILE = "oracle"


def episode_id(
    task_id: str,
    variant: str,
    seed: int = SEED,
    profile: str = PROFILE,
) -> str:
    return f"{task_id}-modelcmp-{variant}-s{seed}-{profile}"


def episode_path(
    task_id: str,
    variant: str,
    seed: int = SEED,
    profile: str = PROFILE,
) -> Path:
    return ROOT / "episodes" / f"{episode_id(task_id, variant, seed=seed, profile=profile)}.yaml"


def build_episode(
    task_id: str,
    variant: str,
    seed: int = SEED,
    profile: str = PROFILE,
) -> dict[str, Any]:
    spec = VARIANTS[variant]
    task_path = ROOT / "tasks" / task_id / "task.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    limits = dict(LIMITS_BY_TASK.get(task_id, task.get("budget") or {}))
    limits.pop("max_usd", None)
    episode: dict[str, Any] = {
        "episode_id": episode_id(task_id, variant, seed=seed, profile=profile),
        "task": f"tasks/{task_id}/task.json",
        "agent": {
            "kind": "openai",
            "model": spec["agent_model"],
            "base_url": spec.get("base_url", "https://api.deepseek.com"),
            "api_key_env": spec.get("api_key_env", "DEEPSEEK_API_KEY"),
            "temperature": float(spec.get("temperature", 0.2)),
            "max_tokens": int(spec.get("max_tokens", 8192)),
            "stream": True,
            **({"extra_body": dict(spec["agent_extra_body"])} if spec.get("agent_extra_body") else {}),
        },
        "planner": {
            "enabled": True,
            "provider": spec.get("planner_provider", "deepseek"),
            "model": spec.get("planner_model", PLANNER_MODEL),
            "base_url": spec.get("planner_base_url", "https://api.deepseek.com"),
            "api_key_env": spec.get("planner_api_key_env", "DEEPSEEK_API_KEY"),
            "temperature": float(spec.get("planner_temperature", spec.get("temperature", 0.2))),
            "max_tokens": int(spec.get("planner_max_tokens", 8192)),
            "timeout_s": 120,
            "stream": True,
            **({"extra_body": dict(spec["planner_extra_body"])} if spec.get("planner_extra_body") else {}),
        },
        "tool_profile": profile,
        "gate_mode": "scripted_user",
        "gate_policy_id": "lenient",
        "limits": limits,
        "sampling": {"hz": 50},
        "tools": list(task.get("tools") or []),
        "seed": seed,
        "parallelism": 1,
    }
    if spec.get("engine_metrics"):
        episode["engine_metrics"] = {"enabled": True, "interval_ms": 150}
    if spec.get("host"):
        host_cfg = dict(spec["host"])
        env_host_id = os.environ.get("RUNNER_HOST_ID", "").strip()
        if env_host_id:
            host_cfg["id"] = env_host_id
        env_gpu_name = os.environ.get("RUNNER_GPU_NAME", "").strip()
        if env_gpu_name:
            host_cfg["gpu"] = env_gpu_name
        episode["host"] = host_cfg
    return episode


def ensure_episode(
    task_id: str,
    variant: str,
    seed: int = SEED,
    profile: str = PROFILE,
    force: bool = False,
) -> Path:
    path = episode_path(task_id, variant, seed=seed, profile=profile)
    if path.exists() and not force:
        return path
    spec = build_episode(task_id, variant, seed=seed, profile=profile)
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def run_dir_path(
    task_id: str,
    variant: str,
    seed: int = SEED,
    profile: str = PROFILE,
) -> Path:
    return ROOT / "runs" / episode_id(task_id, variant, seed=seed, profile=profile)


def run_variant(
    variant: str,
    tasks: list[str] | None = None,
    seeds: tuple[int, ...] | list[int] = (SEED,),
    profile: str = PROFILE,
    force: bool = False,
) -> list[dict[str, Any]]:
    load_dotenv(ROOT / ".env")
    if VARIANTS[variant].get("api_key_env") == "VLLM_API_KEY":
        os.environ.setdefault("VLLM_API_KEY", "EMPTY")
    results: list[dict[str, Any]] = []
    for seed in seeds:
        for task_id in TASKS:
            if tasks and task_id not in tasks:
                continue
            ep_id = episode_id(task_id, variant, seed=seed, profile=profile)
            path = ensure_episode(task_id, variant, seed=seed, profile=profile, force=force)
            run_dir = run_dir_path(task_id, variant, seed=seed, profile=profile)
            if (run_dir / "eval.json").is_file() and not force:
                results.append({"run_id": ep_id, "action": "skipped-existing"})
                print(f"[skip] {ep_id}", flush=True)
                continue
            print(f"[run] {ep_id}", flush=True)
            result = run_episode(path, runs_dir=ROOT / "runs", force=force)
            evaluation = result.get("eval") or {}
            record = {
                "run_id": ep_id,
                "action": "ran",
                "eval_status": evaluation.get("status"),
                "score": evaluation.get("score"),
                "tokens": result.get("tokens"),
            }
            results.append(record)
            print(
                f"[done] {ep_id} status={record['eval_status']} "
                f"score={record['score']} tokens={record['tokens']}",
                flush=True,
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="v4pro")
    parser.add_argument("--profile", choices=("oracle", "pool20", "pool40"), default=PROFILE)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--task", action="append", choices=TASKS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    tasks = args.task or list(TASKS)
    seeds = tuple(args.seed) if args.seed else (SEED,)
    if args.generate_only:
        paths = [
            str(ensure_episode(task_id, args.variant, seed=seed, profile=args.profile, force=args.force))
            for seed in seeds
            for task_id in tasks
        ]
        print(json.dumps({"generated": paths}, ensure_ascii=False, indent=2))
        return 0
    results = run_variant(args.variant, tasks=tasks, seeds=seeds, profile=args.profile, force=args.force)
    print(json.dumps({"variant": args.variant, "profile": args.profile, "seeds": list(seeds), "results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
