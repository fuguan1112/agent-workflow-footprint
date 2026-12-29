<div align="center">

# Complex-Task Agent Workflow & Spatiotemporal Load Dataset

**Record not only what an LLM agent answered, but how it planned, what it executed, and what each node cost in time, tokens, and GPU memory.**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-289%20passed-brightgreen.svg)](#quick-start)
[![Tasks](https://img.shields.io/badge/tasks-54%20formal-9cf.svg)](#task-suite)
[![Milestone](https://img.shields.io/badge/milestone-M3--A--1%20completed-informational.svg)](#experimental-results-m1--m3-a-1)

[中文](README.zh-CN.md) · [Runner Docs (中文)](code/README.md) · [Design (中文)](设计方案.md) · [Data Card](DATA_CARD.md) · [Week-1 Survey (中文)](notes/调研报告_第1周.md)

</div>

---

## Overview

This repository builds a **controlled-to-long-horizon benchmark and trace dataset** for studying how LLM agents execute complex workflows and what spatiotemporal load they impose on inference engines.

Each episode records five closed-loop layers:
1. **Plan vs. Execution DAGs** — `plan.json` (planner DAG) paired with `workflow.json` (actual execution graph, critical path, and sequence violations).
2. **Nested Tool Pools** — `oracle` (minimal core) vs. `pool20` / `pool40` (core + deterministic distractors) to separate tool-declaration tax from behavioral drift.
3. **Two-Layer Rework Taxonomy** — execution-layer trial-and-error (`tool_error`, `repeated_validation`, `repeated_execution`, `repeated_read`) vs. interaction-layer external rejections (`gate_rejection`).
4. **Human-Calibrated HITL Gates** — `human` gates and `llm_user` (`human_calibrated` from 23 real human decisions, mean wait 68.76 s, max 303.37 s).
5. **Engine Telemetry Sidecar** — `vllm_metrics.py` (150 ms `/metrics` polling) aligned to per-request timestamps (`decode_ms`, `tpot_ms`, `engine_kv_peak_perc`, `engine_waiting_max`).

---

## Task Suite

**54 formal tasks** (+ 1 `fs-001` smoke task):

| Tier | Family | Count | Domain & Tools |
| --- | --- | ---: | --- |
| **L0 Base** | `data-reconciliation`, `code-repair`, `customer-tickets` | 38 | SQLite + CSV (`3`), QuixBugs/ClassEval git+pytest (`31`), HTTP ticket API + SSH tunnel (`4`) |
| **L1 Guided** | Empirical analysis + SWE | 8 | 4 empirical analysis (`penguins`, `iris`, `wine`, `gapminder`; 4 stages + 1 gate) + 4 SWE (`l1-swe-001..004`) |
| **L1 Blind** | Prompt-leakage audit | 4 | `l1-*-001-blind`: leaked README/prompt hints removed (`0` residual hints) with hidden checkers |
| **L2 Long-Horizon** | Heterogeneous workflows | 4 | `l2-sciml-001` (`ml.train` + `llm_user`), `l2-swe-multi-001`, `l2-service-net-001` (`service.http` + fault injection), `l2-ops-cycle-001` (`sim.eval` SLO loop) |

---

## Architecture & Quick Start

```mermaid
flowchart LR
  A["task.json"] --> B["Planner"]
  B --> C["plan.json"]
  C --> D["Orchestrator"]
  D --> E["ToolRuntime"]
  E --> F["trace.jsonl"]
  F --> G["Evaluator"]
  G --> H["eval.json"]
  D --> I["run_meta.json + workflow.json + load.csv"]
  J["vLLM /metrics"] -. "150ms sidecar" .-> K["engine_metrics.jsonl"]
```

Requires Python 3.12 (`code/.venv` recommended):

```bash
cd code
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
copy .env.example .env   # set DEEPSEEK_API_KEY

# Run full regression suite (289 passed, 71 subtests passed)
.venv/Scripts/python.exe -m pytest tests -q

# Run a single smoke episode (no API key needed)
.venv/Scripts/python.exe -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

---

## Experimental Results (M1 – M3-A-1)

### 1. M1+M2 L1 4-Arm Cross-Model Comparison (`oracle`, 8 tasks × 2 seeds = 16 runs/arm)

| Model Arm | Endpoint / Hardware | Status | Total Pass | Valid Pass | Passing Mean Tokens | Cache Hit | Mean TTFT | Engine Aligned | KV Peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek-V4-Pro` | DeepSeek Cloud API | `16 pass` | **100.0%** | **100.0%** | 170,935 | 91.7% | 919 ms | - | - |
| `deepseek-flash` | DeepSeek Cloud API | `12 pass / 1 fail / 3 error` | 75.0% | 92.3% | 120,055 | 90.1% | 1,170 ms | - | - |
| `Qwen2.5-7B-Instruct` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 6 fail / 10 error` | 0.0% | 0.0% | - | 55.7% (all) | 241 ms | `106/106` | 27.3% |
| `Qwen2.5-14B-Instruct-AWQ` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 8 fail / 8 error` | 0.0% | 0.0% | - | 38.2% (all) | 420 ms | `62/62` | 24.3% |

- **Cross-model invariance** (12 passing pairs `DeepSeek-V4-Pro` vs. `deepseek-flash`): 9 metrics (`node_count`, `depth`, `max_width`, `plan_coverage`, `cache_hit_ratio`, `steps`, `llm_calls`, `tool_calls`, `plan_tokens`) stay within ±25% for **91.7%–100%** of pairs (`stable_invariant`); `tokens`, `max_prompt_tokens`, `rework_execution_count`, `mean_ttft_ms`, `mean_decode_ms`, and `mean_tpot_ms` are `model_sensitive`.
- **7B / 14B-AWQ 0% failure modes**: weak long-horizon tool-chain execution (skipping `python.local`, plain-text hallucinated tool continuations, malformed JSON triggering HTTP 400, and slow 4-bit AWQ decode at ~109.1 ms/tok TPOT).

### 2. M2-A L1 Blind vs. Guided Prompt-Leakage Audit (4 tasks × 2 seeds = 8 runs/group)

- Hidden checkers eliminated 4–6 leaked prompt/README hints per task down to `0` while keeping grading checks identical.
- **Guided**: `8/8` pass (`100%`), mean `272,925` tokens, `30.5` steps, execution rework `0.75`, interaction rework `0.00`.
- **Blind**: `8/8` pass (`100%`), mean `421,203` tokens (**+54.3%**), `35.5` steps, execution rework `1.50`, interaction rework `0.38`.

### 3. M2-B & M3-A-1 L2 Heterogeneous Long-Horizon Pilot (4 tasks × 2 seeds = 8 runs/arm, `oracle`)

| Arm | Pass / Fail / Error | Key Breakdown & Telemetry |
| --- | --- | --- |
| `deepseek` API | **7 / 1 / 0** | `l2-sciml-001` 2/2 pass (2.34M–3.55M tok, 69–84 steps, after removing the 1.5M token hard cap); `l2-swe-multi-001` 2/2 pass (85K–235K tok); `l2-ops-cycle-001` 2/2 pass (433K–535K tok); `l2-service-net-001` 1 pass / 1 fail [0.9412] (623K–709K tok) |
| `Qwen2.5-14B-Instruct-AWQ` (`RTX 4090 D`) | **0 / 6 / 2** | Partial scores up to `0.8824` (`l2-swe-multi-001`) and `0.7778` (`l2-sciml-001`); 2 HTTP 400 malformed JSON errors on `l2-service-net-001`. Engine sidecar collected **33,701** samples (`0` errors, `0` KV preemptions): mean prefix cache hit **72.33%** (max `98.38%`), KV peak **45.7%**, TPOT `109.6 ms/tok` |

### 4. Controlled Baseline Summary

- **L0**: `code-repair` 30/31 pass, `customer-tickets` 3/3 pass (+ `customer-tickets-004` remote SSH-tunnel run pass), `data-reconciliation` 3/3 pass.
- **Tool pool & HITL calibration**: `oracle` → `pool20` raises passing tokens (`120.1K → 172.8K`) and reduces goodput (`4.16 → 2.60` passes/Mtok); S6.5 12 human-gate runs (23 decisions, mean wait `68.76 s`, max `303.37 s`) calibrated `llm_user` (`human_calibrated`).

---

## Where Experimental Results Live

> Note: `code/runs/` is git-ignored by design so large traces and engine telemetry stay local.

- **Aggregated Reports & Figures** (`code/runs/analysis/`):
  - M1+M2 4-Arm Comparison: `model_comparison_v2.md`, `model_comparison_v2.json`, `fig5_cross_family_invariance.svg`
  - M2-A Blind vs. Guided Audit: `blind_vs_guided.md`, `blind_vs_guided.json`
  - M2-B L2 Reports: `l2_pilot_report.md` / `.json` (DeepSeek), `l2_pilot_report_qwen14b.md` / `.json` (Qwen14B-AWQ)
  - Earlier S6/S8/S9 Baselines: `pilot_report.md`, `s8_replay_report.md`, `s9_go_nogo.md`, `fig1`–`fig4` SVGs
- **Per-Run Raw Artifacts** (`code/runs/<run_id>/`):
  - `plan.json`, `trace.jsonl`, `eval.json`, `run_meta.json`, `workflow.json`, `load.csv`, `requests.json`, `tools.json`, `stages.json`, plus `engine_metrics.jsonl` on GPU runs.

---

## Roadmap

- **M1, M2 & M3-A-1 (completed)** — vLLM `/metrics` sidecar, 4-arm L1 cross-family comparison, Blind vs. Guided audit, and 4 frozen L2 tasks (with `l2-sciml-001` uncapped at **7/8** pass on DeepSeek).
- **M3-A-2 (next — Cross-Family APIs)** — Add 2 non-DeepSeek strong model families via API (`TBD`) on L1/L2 for cross-family plan-vs-execution divergence validation.
- **M4 (Release & Paper)** — Lightweight engine-load coupling case study (reusing existing vLLM telemetry, keeping a clean Dataset/Benchmark boundary without building a heavy concurrency scheduler) + Dataset v1.0 release (Parquet/JSONL + `DATA_CARD.md`).

## License & Contact

Runner code and docs: MIT ([LICENSE](LICENSE)); synthetic tasks: `CC-BY-4.0`; QuixBugs/ClassEval fixtures: upstream MIT (see [DATA_CARD.md](DATA_CARD.md)).
Contact: **Gan Jianbang (甘建邦)** — `ganjianbang2025@stu2025.jnu.edu.cn` (Jinan University, Dept. of Computer Science).
