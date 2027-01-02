<div align="center">

# Complex-Task Agent Workflow & Spatiotemporal Load Dataset

**Record not only what an LLM agent answered, but how it planned, what it executed, and what each node cost in time, tokens, and GPU memory.**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-304%20passed-brightgreen.svg)](#quick-start)
[![Tasks](https://img.shields.io/badge/tasks-54%20formal-9cf.svg)](#task-suite)
[![Milestone](https://img.shields.io/badge/milestone-Release%20v1.0%20(M4)-informational.svg)](#experimental-results-m1--m3-b)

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

# Run full regression suite (304 passed, 71 subtests passed)
.venv/Scripts/python.exe -m pytest tests -q

# Run a single smoke episode (no API key needed)
.venv/Scripts/python.exe -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

---

## Experimental Results (M1 – M3-B)

### 1. M1–M3-A L1 7-Arm Cross-Family Comparison (`oracle`, 8 tasks × 2 seeds = 16 runs/arm)

| Model Arm | Endpoint / Hardware | Status | Total Pass | Valid Pass | Passing Mean Tokens | Cache Hit | Mean TTFT | Engine Aligned | KV Peak |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek-V4-Pro` | DeepSeek Cloud API | `16 pass` | **100.0%** | **100.0%** | 170,935 | 91.7% | 919 ms | - | - |
| `deepseek-flash` | DeepSeek Cloud API | `12 pass / 1 fail / 3 error` | 75.0% | 92.3% | 120,055 | 90.1% | 1,170 ms | - | - |
| `Qwen3.5-Flash (API)` | Alibaba DashScope API | `15 pass / 1 error` | **93.8%** | **100.0%** | 219,441 | - | 851 ms | - | - |
| `Kimi-K3.2-Flash (API)` | Moonshot Cloud API | `15 pass / 1 error` | **93.8%** | **100.0%** | 151,796 | 85.9% | 2,908 ms | - | - |
| `Qwen3-30B-A3B-Instruct (vLLM)` | AutoDL `RTX 6000D 84GB` (vLLM 0.11.0, BF16) | `9 pass / 2 fail / 5 error` | **56.3%** | **81.8%** | 80,152 | 85.7% | 467 ms | `237/237` | 24.6% |
| `Qwen2.5-7B-Instruct` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 6 fail / 10 error` | 0.0% | 0.0% | - | 55.7% (all) | 241 ms | `106/106` | 27.3% |
| `Qwen2.5-14B-Instruct-AWQ` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 8 fail / 8 error` | 0.0% | 0.0% | - | 38.2% (all) | 420 ms | `62/62` | 24.3% |

- **Strict cross-family invariance** (31 passing non-DeepSeek pairs including `Qwen3-30B-A3B`, `Qwen3.5-Flash`, & `Kimi-K3.2-Flash` vs. `deepseek-flash`): 7 structural & caching metrics (`max_width` 100%, `cache_hit_ratio` 100%, `plan_coverage` 93.5%, `steps` 87.1%, `node_count` 83.9%, `tool_calls` 83.9%, `depth` 77.4%) remain `stable_invariant` within ±25%; `plan_tokens`, `tokens`, `max_prompt_tokens`, `llm_calls`, `rework_execution_count`, `mean_ttft_ms`, `mean_decode_ms`, and `mean_tpot_ms` are `model_sensitive`.
- **Open-weight scaling (`7B → 14B-AWQ → 30B-A3B BF16`)**: `7B / 14B-AWQ` fail 0/16 due to weak tool-chain execution and slow 4-bit AWQ decode (~109.1 ms/tok TPOT), whereas `Qwen3-30B-A3B-Instruct-2507` achieves **56.3% total / 81.8% valid pass** with full `237/237` vLLM `/metrics` alignment (`41.5%` cold → `89.8%` warm cache hit).

### 2. M2-A & M3-B Cross-Family L1 Blind vs. Guided Audit (4 tasks × 2 seeds = 8 pairs/family)

- Hidden checkers eliminated 4–6 leaked prompt/README hints per task down to `0` while keeping grading checks identical:
  - `deepseek-flash`: Guided `8/8` (`272,925` tok) → Blind `8/8` (`421,203` tok, **+54.3%** passing mean).
  - `Qwen3.5-Flash`: Guided `7/8` (mean `447,883` all tok) → Blind `5/8` (mean `585,113` all tok, **+30.6%**, 3 runs hit 1M–1.2M caps).
  - `Kimi-K3.2-Flash`: Guided `7/8` (mean `224,400` all tok) → Blind `6/8` (mean `599,268` all tok, **+167.1%**, 2 runs hit 1M–1.2M caps).

### 3. M3-B Cross-Family Nested Tool Pools (`oracle ⊂ pool20 ⊂ pool40`, `seeds 0 & 1`, 144 runs)

| Family | `oracle` Pass / Tok / GP | `pool20` Pass / Tok / GP | `pool40` Pass / Tok / GP | Key Insight (Strictly Paired `n` across Seeds 0–1) |
| --- | --- | --- | --- | --- |
| `DeepSeek-Flash` | `12/16` / 120.1K / 4.16 | `12/16` / 172.8K / 2.60 | `16/16` / 213.7K / 4.68 | `pool40` **+48.1%** (n=12; +39.0K decl tax + 18.8K drift; S0 +52.8%, S1 +26.8%) |
| `Qwen3.5-Flash` | `15/16` / 219.4K / 3.48 | `14/16` / 260.2K / 2.39 | `14/16` / 267.6K / 2.89 | `pool20` **+29.3%** / `pool40` **+13.8%** (S0 +26.4%, S1 +6.0%); +45.9K decl tax |
| `Kimi-K3.2-Flash` | `15/16` / 151.8K / 6.43 | `16/16` / 145.6K / 6.87 | `16/16` / 159.2K / 6.28 | Strong schema resilience (`6.43 → 6.28` pass/Mtok; +2.2% paired), 2–4 distractor calls |

### 4. M3-B Unified Divergence Matrix & Engine-Load Coupling (with Real Concurrent vLLM HITL-KV Benchmark)

- **Cross-tier × cross-family divergence** (**302** classified runs across L0/L1/L2): **99.33% (`298/300`)** diverge from initial plan, while execution depth expands up to `5.35×–9.48×` in L2; rework count correlates positively with total tokens (`r = 0.2910`).
- **56 GPU runs (92,870 vLLM `/metrics` samples, 0 preemptions)**: prefix cache hit jumps from `13.6%–41.5%` (cold step 1) to `60.0%–89.8%` (warm step 3+); `prompt_tokens` correlates strongly with KV peak (`r = 0.914–0.996`); on `Qwen7B`, rework requests take **2.16×** longer than normal requests (`19,661 ms` vs `9,095 ms`).
- **HITL KV retention (Analytical + Real Concurrent vLLM)**: On real concurrent `Qwen3-30B-A3B` (`116,976`-token bounded HBM KV, `8.0 s` gate wait), at `C=16`, `HBM-LRU (APC)` collapses from `99.7%` to **`0.3%`** prefix hit (`3,475.3 ms` post-gate TTFT), whereas vLLM `OffloadingConnector` (`CPU-KV-Offload`) sustains **`99.7%`** hit rate and cuts post-gate TTFT to **`1,256.0 ms` (2.77× faster)** while lifting throughput from `10,468` to `14,257 tok/s`. Goodput across 184 passing 3-family runs rises from `4.266` to `4.764` (excl. exec rework) and **`5.562` pass/Mtok** (excl. all two-layer rework).

### 5. M2-B & M3-A L2 Heterogeneous Long-Horizon Suite (4 tasks × 2 seeds = 8 runs/arm, `oracle`)

| Arm | Pass / Fail / Error | Key Breakdown & Telemetry |
| --- | --- | --- |
| `deepseek` API | **7 / 1 / 0** | `l2-sciml-001` 2/2 pass (2.34M–3.55M tok, 69–84 steps, after removing 1.5M cap); `l2-swe-multi-001` 2/2 pass (85K–235K tok); `l2-ops-cycle-001` 2/2 pass (433K–535K tok); `l2-service-net-001` 1 pass / 1 fail [0.9412] (623K–709K tok) |
| `kimi32flash` API (`kimi-k3.2-flash`) | **4 / 1 / 3** | `l2-swe-multi-001` 2/2 pass (108K–143K tok); `l2-sciml-001` s1 pass (2.54M tok), s0 error (`step_limit=100`, 10.25M tok); `l2-ops-cycle-001` s1 pass (253K tok), s0 error (planner HTTP 400); `l2-service-net-001` s0 fail [0.8824], s1 error (`token_limit`, 1.51M tok) |
| `qwen35flash` API (`qwen3.5-flash`) | **2 / 4 / 2** | `l2-swe-multi-001` 2/2 pass (115K–195K tok); `l2-sciml-001` 2 fail (`0.8889`/`0.9444`, 436K–1.78M tok); `l2-service-net-001` 2 fail (`0.8824`, 485K–706K tok); `l2-ops-cycle-001` 2 error (`step_limit=100`, 339K–1.21M tok) |
| `Qwen2.5-14B-Instruct-AWQ` (`RTX 4090 D`) | **0 / 6 / 2** | Partial scores up to `0.8824` (`l2-swe-multi-001`) and `0.7778` (`l2-sciml-001`); 2 HTTP 400 malformed JSON errors on `l2-service-net-001`. Engine sidecar collected **33,701** samples (`0` errors, `0` KV preemptions): mean prefix cache hit **72.33%** (max `98.38%`), KV peak **45.7%**, TPOT `109.6 ms/tok` |

### 6. Controlled Baseline Summary

- **L0**: `code-repair` 30/31 pass, `customer-tickets` 3/3 pass (+ `customer-tickets-004` remote SSH-tunnel run pass), `data-reconciliation` 3/3 pass.
- **Tool pool & HITL calibration**: `oracle` → `pool20` raises passing tokens (`120.1K → 172.8K`) and reduces goodput (`4.16 → 2.60` passes/Mtok); S6.5 12 human-gate runs (23 decisions, mean wait `68.76 s`, max `303.37 s`) calibrated `llm_user` (`human_calibrated`).

---

## Where Experimental Results Live

> Note: `code/runs/` is git-ignored by design so large traces and engine telemetry stay local.

- **Aggregated Reports & Figures** (`code/runs/analysis/`):
  - M3-A 6-Arm 3-Family Comparison: `model_comparison_v3.md`, `model_comparison_v3.json`, `fig6_cross_family_invariance_v3.svg` (plus earlier M1+M2 `model_comparison_v2.*`, `fig5_*`)
  - M3-B Cross-Family Tool Pool & Blind Audits: `tool_pool_cross_family.{md,json}`, `fig7_tool_pool_cross_family.svg`, `blind_vs_guided_cross_family.{md,json}`, `fig8_blind_vs_guided_cross_family.svg`
  - M3-B Divergence Matrix & Engine-Load Coupling: `plan_divergence_report.{md,json}`, `fig9_plan_divergence_matrix.svg`, `engine_load_coupling.{md,json}`, `fig10_engine_load_coupling.svg`, `fig11_hitl_kv_simulation.svg`
  - M2-A Single-Family Blind Audit: `blind_vs_guided.{md,json}`
  - M2-B & M3-A L2 Reports: `l2_pilot_report.md` / `.json` (DeepSeek), `l2_pilot_report_kimi32flash.md` / `.json` (Kimi), `l2_pilot_report_qwen35flash.md` / `.json` (Qwen3.5-Flash), `l2_pilot_report_qwen14b.md` / `.json` (Qwen14B-AWQ)
  - Earlier S6/S8/S9 Baselines: `pilot_report.md`, `s8_replay_report.md`, `s9_go_nogo.md`, `fig1`–`fig4` SVGs
- **M4 Dataset Release v1.0** (`code/runs/release_v1/`):
  - **314** canonical episodes (`episodes.{jsonl,parquet}`, `workflows.{jsonl,parquet}`), **5,008** requests, **6,918** tool calls, **1,106** stages, **92,870** vLLM samples, plus OTel `gen_ai` & AIPerf interop traces (`61.24 MB` JSONL + **`3.79 MB` Snappy Parquet** across all 8 subsets + HuggingFace `README.md` Dataset Card; `release_audit.md`: **PASS**, `0` secret/path/PII leaks).
  - One-click reproduction & export: `.venv/Scripts/python.exe scripts/reproduce_all_reports.py` and `scripts/export_release_bundle.py`.

---

## Roadmap

- **M1–M4 + Hardening (completed)** — vLLM `/metrics` sidecar, 7-arm 3-family L1/L2 validation (including `Qwen3-30B-A3B` BF16 end-to-end + `/metrics`), 2-seed cross-family Tool Pool (`oracle`/`pool20`/`pool40`, 144 runs) & Blind vs. Guided audits, 302-run divergence matrix, 56-run vLLM + real concurrent `CPU-KV-Offload` HITL/KV benchmark, and **Dataset Release v1.0** (`314` sanitized episodes in dual JSONL + `3.79 MB` HuggingFace Parquet, OTel/AIPerf interop, `DATA_CARD.md`, and 17-artifact one-click reproduction).

## License & Contact

Runner code and docs: MIT ([LICENSE](LICENSE)); synthetic tasks: `CC-BY-4.0`; QuixBugs/ClassEval fixtures: upstream MIT (see [DATA_CARD.md](DATA_CARD.md)).
Contact: **Gan Jianbang (甘建邦)** — `ganjianbang2025@stu2025.jnu.edu.cn` (Jinan University, Dept. of Computer Science).
