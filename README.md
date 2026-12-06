<div align="center">

# Agent Workflow & Node Footprint Dataset

**Record not only what an LLM agent answered, but how it planned, what it executed, and what every node cost.**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-103%20passed-brightgreen.svg)](#quick-start)
[![Tasks](https://img.shields.io/badge/tasks-3%20families%20%C3%97%203-9cf.svg)](#task-families)
[![Milestone](https://img.shields.io/badge/milestone-B1%20accepted-informational.svg)](#results)

[Design (中文)](设计方案.md) · [Runner docs (中文)](code/README.md) · [Week-1 survey (中文)](notes/调研报告_第1周.md)

</div>

---

## Why this dataset

Agent benchmarks usually score the final answer only. That hides the part this
project cares about: the shape of the workflow, the cost of each node, and the
gap between what the agent planned and what it actually did.

This repository is a **reproducible, observable benchmark harness** for
multi-step LLM-agent tasks. Every episode runs in an isolated, resettable
workspace against real local software (SQLite, Git, pytest, MCP servers, an HTTP
ticket service), and writes four artifacts that can be replayed and audited.

## What it provides

- **Plan track** — the model writes an explicit DAG (`plan.json`) before acting:
  steps, tools, arguments, dependencies, expected output and success criteria.
- **Execution trace** — every LLM call and every tool call is recorded in
  `trace.jsonl`, including retries, HTTP attempts, approval decisions and errors.
- **Node-level footprints** — latency, bytes in/out, CPU%, RSS, GPU memory,
  execution mode and environment hash per tool call; unmeasurable values are
  `null`, never `0`.
- **Plan-vs-execution analysis** — node/edge precision, recall and F1 between the
  planned DAG and the executed one, plus sequence violations.
- **Resettable worlds** — each task ships an initial workspace; `reset()`
  restores it and `snapshot()` records a content digest at start and end.

## Task families

| Family | Tasks | World | Tools exercised |
|---|---|---|---|
| Data reconciliation | `dr-001`, `data-reconciliation-002`, `-003` | SQLite ledgers + CSV exports | `sqlite`, `sqlite.local`, `sqlite.mcp`, `fs`, `filesystem.mcp` |
| Code repair | `code-repair-001`, `-002`, `-003` | Small git repositories + pytest suites | `git.local`, `pytest.local`, `filesystem.mcp` |
| Customer tickets | `customer-tickets-001`, `-002`, `-003` | HTTP ticket service + policy SQLite | `tickets.api`, `approval.local`, `sqlite.local` |

A fourth customer-tickets task (`customer-tickets-004`) targets a remote ticket
endpoint; it is not part of the nine-task milestone.

## Architecture

```mermaid
flowchart LR
  A["task.json<br/>prompt · tools · budget"] --> B["Planner"]
  B --> C["plan.json<br/>steps + edges"]
  C --> D["Orchestrator"]
  D --> E["ToolRuntime<br/>fs · sqlite · git · pytest · mcp · tickets.api"]
  E --> F["trace.jsonl<br/>llm_call · tool_call · http_attempt"]
  F --> G["Evaluator"]
  G --> H["eval.json<br/>checks · score"]
  D --> I["run_meta.json<br/>limits · cost · resources"]
```

The evaluator runs after the world is frozen: it reads the workspace, the live
service state and the trace, and scores each task's declared checks.

## Quick start

Requires Python 3.12 (Windows 11 is the reference host; the ticket service also
runs on Linux).

```bash
cd code
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # Linux / macOS
copy .env.example .env        # then set DEEPSEEK_API_KEY
```

Run one episode:

```bash
.venv/Scripts/python.exe -m runner.cli run --episode episodes/customer-tickets-001-deepseek-02.yaml --force
```

Run the test suite (103 tests):

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Accept one whole task family once (fresh workspace per task, no retries):

```bash
.venv/Scripts/python.exe scripts/acceptance.py customer-tickets
# also: data-reconciliation, code-repair
```

Outputs go to `code/runs/<family>/<episode>/` and contain `workspace/`,
`plan.json`, `trace.jsonl`, `eval.json` and `run_meta.json`.

## Contracts

| File | Written by | Contents |
|---|---|---|
| `task.json` | author | Prompt, tool whitelist, budget, success checks, initial state |
| `plan.json` | planner model | DAG: `steps` (nodes) and `edges` / `depends_on` |
| `trace.jsonl` | orchestrator | Append-only event log; the source of truth for what ran |
| `eval.json` | evaluator | Per-check results, pass/fail, score |
| `run_meta.json` | orchestrator | Host, limits, cost, token usage, tool versions, workspace digests |

## Reading the task DAG

The DAG is the planner's output, not a hand-written graph. Each `step` is a
node; each `depends_on` entry (mirrored in `edges`) is a directed edge. The
executed path is in `trace.jsonl` as `tool_call` events, and `plan_relation`
compares the two.

Print a plan as a table or as Mermaid:

```bash
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03 --format mermaid
```

Example (`dr-001`, 5 nodes, 4 edges, depth 3):

```mermaid
graph LR
  s1["s1 · sqlite<br/>inspect transactions schema"] --> s3["s3 · sqlite<br/>aggregate posted rows by region"]
  s2["s2 · fs<br/>read finance_export.csv"] --> s4["s4 · fs<br/>write reconciliation.csv"]
  s3 --> s4
  s4 --> s5["s5 · fs<br/>read back and verify"]
```

## Results

Nine tasks were accepted in three families; each task ran once from a fresh
workspace and all nine passed their checks.

| Family | Tasks | `eval` | `score` |
|---|---|---|---|
| Data reconciliation | 3 | 3/3 pass | 1.0 |
| Code repair | 3 | 3/3 pass | 1.0 |
| Customer tickets | 3 | 3/3 pass | 1.0 |

Plan-vs-execution alignment is reported as a **descriptive** metric: eight of the
nine runs diverged from their plan while still passing the task, which is the
phenomenon the dataset is designed to study.

## Reproducibility rules

- `null` means "not measured" (for example GPU memory without NVML); it is
  never coerced to `0`.
- Seed handling is explicit: `seed_effective=false` means the provider does not
  guarantee deterministic sampling. Task outcomes are stable; exact tool-call
  counts are not.
- Local bare-metal measurements and cloud-VM runs are kept apart by
  `measurement_location`; cloud runs record resource fields as `null`.
- The ticket service has two modes: an in-process local service and a remote
  endpoint (`remote_base_url`). A local loopback twin is labelled
  `network_path=local_loopback_twin` and is never reported as a real cloud.

## Repository layout

```text
.
├── README.md
├── README.zh-CN.md
├── 设计方案.md              # research design and task taxonomy
├── notes/                   # weekly survey notes
└── code/
    ├── runner/              # orchestrator, agent, tools, evaluator
    ├── tasks/               # task contracts + initial workspaces
    ├── episodes/            # run configurations (model, limits, tools)
    ├── tests/               # unit and contract tests
    ├── scripts/             # acceptance, audit, DAG viewer
    └── README.md            # runner details and measurement notes
```

## Roadmap

- **B2** — grow each family to 30–50 tasks, add checker rules, failure
  injection and parallel runs.
- Public release: finalize the top-level license, add dataset cards and a
  citation block.

## License

The task fixtures declare `CC-BY-4.0`. A top-level `LICENSE` file for the
code will be added before external distribution.

## Contact

Gan Jianbang (甘建邦) — ganjianbang2025@stu2025.jnu.edu.cn
Jinan University, Department of Computer Science
