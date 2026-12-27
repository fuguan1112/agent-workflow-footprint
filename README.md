<div align="center">

# Complex-Task Agent Workflow & Spatiotemporal Load Dataset

**Record not only whether an LLM agent answered correctly, but how it planned, what it executed, and what each node cost in time, tokens, and engine memory.**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-288%20passed-brightgreen.svg)](#quick-start)
[![Tasks](https://img.shields.io/badge/tasks-54-9cf.svg)](#task-suite)
[![Milestone](https://img.shields.io/badge/milestone-M2%20completed-informational.svg)](#latest-results-m1m2)

[中文](README.zh-CN.md) · [Design (中文)](设计方案.md) · [Runner Docs (中文)](code/README.md) · [Data Card](DATA_CARD.md) · [Week-1 Survey (中文)](notes/调研报告_第1周.md)

</div>

---

## Overview

This project builds a reproducible **Complex-Task Agent Workflow & Spatiotemporal Load Dataset** for studying multi-stage, multi-tool, failure-prone agent execution and its downstream LLM serving load. Unlike benchmarks that only score final pass/fail, every episode records a 5-dimensional closed loop:

1. **Plan vs. Execution DAGs** — explicit planner DAG (`plan.json`) compared against the executed tool-call graph (`workflow.json`) with node/edge P/R/F1 and sequence violations.
2. **Two-Layer Rework Taxonomy** — separates task-intrinsic execution trial-and-error (`repeated_validation`, `repeated_execution`, `tool_error`, `repeated_read`) from external HITL approval rework (`gate_rejection`, `edit`).
3. **Human-Calibrated HITL Gates** — records real approval waits and rejections, plus `human_calibrated` `llm_user` gates matching empirical wait/reject distributions.
4. **Nested Tool Pools** — controlled perturbations (`oracle` → `pool20` → `pool40`) isolating tool-declaration tax from behavioral drift.
5. **vLLM Physical Engine Sidecar** — 150 ms `/metrics` scraping (`engine_metrics.jsonl`) aligned by request timestamp to capture TTFT, Decode, TPOT, prefix-cache hit rate, KV-cache peak, and queueing.

---

## Task Suite

The repository currently contains **54 formal tasks** (plus 1 `fs-001` smoke task):

| Tier | Count | Domain & Scope | Key Tools |
|---|---:|---|---|
| **Base Controlled** | 38 | 31 Code Repair (3 repo + 10 QuixBugs + 18 ClassEval), 4 Customer Tickets, 3 Data Reconciliation | `filesystem.mcp`, `sqlite.mcp`, `git.local`, `pytest.local`, `tickets.api`, `approval.local` |
| **L1 Guided** | 8 | 4 Empirical Analysis (`penguins`, `iris`, `wine`, `gapminder`; 4 stages + gate) + 4 SWE (3 stages) | `filesystem.mcp`, `python.local`, `stage.mark`, `gate.request`, `git.local`, `pytest.local` |
| **L1 Blind** | 4 | Zero-leakage variants of L1 empirical-analysis tasks with hidden evaluators | Same as L1 Guided |
| **L2 Heterogeneous** | 4 | Long-horizon multi-domain: `l2-sciml-001` (PyTorch + gate), `l2-swe-multi-001` (multi-file SWE), `l2-service-net-001` (HTTP + SQLite fault injection), `l2-ops-cycle-001` (cyclic SLO tuning) | `ml.train`, `service.http`, `sim.eval`, `python.local`, `sqlite.local`, `git.local`, `pytest.local`, `gate.request` |

---

## Architecture

```mermaid
flowchart LR
  A["task.json<br/>prompt · tools · budget"] --> B["Planner"]
  B --> C["plan.json<br/>DAG steps + edges"]
  C --> D["Orchestrator"]
  D --> E["ToolRuntime<br/>MCP · Local · HTTP · ML/Sim"]
  D --> V["vLLM Metrics Sidecar<br/>150ms /metrics"]
  E --> F["trace.jsonl"]
  V --> VM["engine_metrics.jsonl"]
  F --> G["Evaluator & Exporter"]
  G --> H["eval.json · workflow.json · load.csv"]
  D --> I["run_meta.json"]
```

---

## Latest Results (M1–M2)

### 1. L1 4-Arm Cross-Model Comparison (8 tasks × 2 seeds = 16 runs/arm, `oracle`)

| Model Arm | Runtime | Outcome (16 runs) | Mean Tokens | Mean Steps | Cache Hit | Mean TTFT | Mean Decode | Mean TPOT |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Pro` | Cloud API | **16 pass** (100%) | 170,935 | 23.31 | 91.70% | 918.8 ms | 5,346.0 ms | — |
| `deepseek-flash` | Cloud API | **12 pass** / 1 fail / 3 err (92.3% valid) | 120,055 | 21.50 | 90.10% | 1,170.5 ms | 1,021.1 ms | — |
| `Qwen2.5-7B-Instruct` | vLLM (AutoDL RTX 4090 D) | **0 pass** / 6 fail / 10 err | 50,349 | 18.44 | 55.70% | 240.5 ms | 11,522.1 ms | 17.0 ms/tok |
| `Qwen2.5-14B-Instruct-AWQ` | vLLM (AutoDL RTX 4090 D) | **0 pass** / 8 fail / 8 err | 14,027 | 9.19 | 38.20% | 420.1 ms | 113,603.2 ms | 109.1 ms/tok |

*Notes: DeepSeek rows report passing means; Qwen rows report all-run means. Both GPU arms achieved 100% engine-sidecar alignment (7B: 106/106, KV peak 27.34%; 14B-AWQ: 62/62, KV peak 24.34%).*

- **Cross-Model Invariance (12 passing pairs `V4-Pro` vs `flash`)**: 9 workflow and cache metrics (`node_count`, `depth`, `max_width`, `plan_coverage`, `cache_hit_ratio`, `steps`, `llm_calls`, `tool_calls`, `plan_tokens`) remain `stable_invariant` (within ±25% for 91.7%–100% of pairs), whereas total tokens, `max_prompt_tokens`, execution rework, and TTFT/Decode/TPOT are `model_sensitive`.
- **Open-Weight Boundary (7B & 14B-AWQ)**: 0% pass reflects weak long-chain planning/tool execution (7B skipped `python.local` on all 8 data-analysis runs; 14B-AWQ emitted plain-text hallucinated tool calls/outputs after errors, triggering early submit, and suffered ~109 ms/tok AWQ decode slowdown).

### 2. L1 Prompt-Leakage Audit: Blind vs. Guided (4 empirical tasks × 2 seeds = 8 runs/arm)

| Arm | Leakage Cues | Pass Rate | Mean Tokens | Mean Steps | Exec Rework | Interaction Rework |
|---|---:|---:|---:|---:|---:|---:|
| **Guided** (`guided-oracle`) | 4–6 | 8/8 (100%) | 272,925 | 30.5 | 0.75 | 0.00 |
| **Blind** (`blind-oracle`) | **0** | 8/8 (100%) | 421,203 (+54.3%) | 35.5 | 1.50 | 0.38 |

Removing evaluator hints preserves 100% solvability while exposing significantly higher exploration and rework load.

### 3. L2 Heterogeneous Long-Horizon Pilot (4 tasks × 2 seeds = 8 runs/arm, `oracle`)

- **DeepSeek API (5/8 pass, 1 fail, 2 error)**:
  - `l2-swe-multi-001`: 2/2 pass (85.3K–235.4K tokens)
  - `l2-ops-cycle-001`: 2/2 pass (433.2K–535.1K tokens)
  - `l2-service-net-001`: 1 pass / 1 fail (score 0.9412; 622.7K–709.4K tokens)
  - `l2-sciml-001`: 0/2 error (both seeds exceeded the 1.5M token cap at 1.53M–1.57M tokens)
- **Qwen2.5-14B-Instruct-AWQ on AutoDL RTX 4090 D (0/8 pass, 6 fail, 2 error)**:
  - Reached partial scores up to `0.8824` (`l2-swe-multi-001`) and `0.7778` (`l2-sciml-001`); `l2-service-net-001` hit `HTTP 400` on truncated tool-call JSON.
  - Engine sidecar collected **33,701 samples** (0 errors, 0 KV preemptions), with mean prefix-cache hit **72.33%** (max **98.38%**), KV-cache peak rising from 24.3% (L1) to **45.7%** (L2), and mean TPOT **109.64 ms/tok**.

### 4. HITL Calibration & Tool-Pool Tax

- **Human Gate Calibration**: Across 12 human-gated episodes (23 gates: 13 approve / 4 reject / 6 edit), mean wait was **68.76 s** (max **303.37 s**), driving **240,995** mean interaction-layer rework tokens per run.
- **Tool-Pool Tax**: Expanding from `oracle` to `pool20` / `pool40` inflates cold prompt declarations (up to 36× at 40 tools), while warm prefix caching absorbs most declaration overhead (up to 99.5% hit rate in replay).

---

## Quick Start

Requires Python 3.12.

```bash
cd code
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # Linux / macOS
copy .env.example .env        # set DEEPSEEK_API_KEY
```

Run the full regression suite (**288 passed**):

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

Run a single episode or inspect its workflow DAG:

```bash
.venv/Scripts/python.exe -m runner.cli run --episode episodes/customer-tickets-001-deepseek-02.yaml --force
.venv/Scripts/python.exe scripts/show_dag.py runs/<episode> --format mermaid
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode> --format mermaid
```

All outputs are written under `code/runs/<run_id>/` (`plan.json`, `trace.jsonl`, `workflow.json`, `load.csv`, `eval.json`, `run_meta.json`, and `engine_metrics.jsonl` for vLLM runs), with aggregated reports in `code/runs/analysis/`.

---

## Reproducibility & Repository Layout

- **Strict `null` vs `0`**: Unmeasurable fields (e.g., server-side GPU memory on remote VMs) are recorded as `null`, never `0`.
- **Isolated Worlds**: Every episode starts from a `reset()` snapshot with content digests in `run_meta.json` and separate `measurement_location` / `network_path` accounting.

```text
.
├── README.md / README.zh-CN.md
├── 设计方案.md              # Design specification
├── DATA_CARD.md             # Dataset scope, provenance, and limitations
├── notes/                   # Literature survey and operational guides
└── code/
    ├── runner/              # Orchestrator, agents, tool adapters, evaluator, vLLM sidecar
    ├── tasks/               # 54 formal task contracts + initial workspaces
    ├── episodes/            # Episode configurations
    ├── tests/               # 288 unit and contract tests
    └── scripts/             # Batch runners, auditors, report generators, DAG viewers
```

---

## Roadmap

- **M1 (Done)** — vLLM `/metrics` sidecar (`engine_metrics.jsonl`), AutoDL RTX 4090 D open-weight closed loop, and L1 cross-family comparison (`model_comparison_v2.{json,md}`).
- **M2 (Done)** — L1 Blind vs. Guided prompt-leakage audit (`blind_vs_guided.{json,md}`) and 4 heterogeneous L2 long-horizon tasks across DeepSeek API and Qwen2.5-14B-AWQ (`l2_pilot_report*.{json,md}`).
- **M3 (Next)** — Full-decode concurrent HITL KV-cache scheduling evaluation (HBM LRU vs. Pin vs. Gate-Aware Offload/Prefetch).
- **M4** — Dataset v1.0 release packaging (HuggingFace Parquet + OpenTelemetry `gen_ai` export).

## License & Contact

Runner code and documentation are released under the **MIT License** ([LICENSE](LICENSE)); synthetic fixtures use **CC-BY-4.0**, and QuixBugs/ClassEval-derived fixtures retain upstream MIT. See [DATA_CARD.md](DATA_CARD.md) for details.

**Gan Jianbang (甘建邦)** — `ganjianbang2025@stu2025.jnu.edu.cn` · Jinan University, Department of Computer Science
