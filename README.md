<div align="center">

# Complex-Task Agent Workflow & Spatiotemporal Load Dataset

**Record not only what an LLM agent answered, but how it planned, what it executed, and what each node cost in time and space.**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-279%20passed-brightgreen.svg)](#quick-start)
[![Tasks](https://img.shields.io/badge/tasks-38-9cf.svg)](#task-families)
[![Milestone](https://img.shields.io/badge/milestone-M1%20completed-informational.svg)](#results)

[中文](README.zh-CN.md) · [Design (中文)](设计方案.md) · [Runner docs (中文)](code/README.md) · [Data card](DATA_CARD.md) · [Week-1 survey (中文)](notes/调研报告_第1周.md)

</div>

---

## What this dataset studies

This project builds a **dataset of complex-task agent workflows and their
spatiotemporal load**. It studies how production-grade agents work on **complex
tasks** — tasks that span many tools and stages, may last for days, and whose
failures are normal. The canonical example is **completing a paper from scratch**:
reading the literature, finding code, setting up environments, running
experiments, retrying failures, making figures, drafting, revising, responding
to feedback, and submitting.

The dataset records two things:

1. **Workflow** — which nodes the task is decomposed into, how they depend on
   each other, whether execution departs from the plan, and where the first
   departure happens.
2. **Spatiotemporal load** — latency, CPU/GPU/memory, bytes and tokens per
   node, and how these quantities distribute over time (stages, retries,
   waiting) and space (local bare metal, cloud VM, remote tools, network paths).

In short: **not only whether the answer was right, but how it was
produced and how many tokens each step used.**

## Where the project stands (B1/B2 transition)

The target scenario — a full paper pipeline — spans days, many tools and frequent
failures, so collecting it directly is expensive. The current stage builds a
**controlled task base** that makes the collection, scoring, footprint
measurement and remote-tool calls work:

- 38 formal tasks: 31 code repair, 4 customer tickets, 3 data reconciliation;
  plus one `fs-001` smoke task.
- 105 episode configs (48 base + 57 L1: 12 scripted + 4 deepseek Penguins + 9 human-gate policies + 32 pilot runs of 8 tasks × {oracle, pool20} × 2 seeds) and
  40 canonical `eval.json` files (one per formal task, plus two smoke runs).
- Tool forms across files, SQLite, Git, pytest, MCP and an HTTP ticket service.
- Already in place: plan track, execution trace, node-level footprint,
  plan/execution alignment, resettable worlds, separate local/cloud accounting,
  and remote RTT statistics.
- The L1 complex-task pilot now has 8 tasks: 4 empirical-analysis tasks
  (penguins/iris/wine/gapminder; four stages and one human gate) and 4 SWE
  tasks (three stages); there are 57 L1 episode configs (12 scripted + 4 deepseek
  Penguins + 9 human-gate policies + 32 pilot). The 32 pilot runs use 8 tasks ×
  {oracle, pool20} × seed {0, 1}, `deepseek-flash` agent and `deepseek-chat` planner
  (24 pass / 2 fail / 6 error, see Results);
  every run also exports `workflow.json` and `load.csv`. The four older-protocol Penguins LLM runs
  passed 33 checks (1.0); `scripted-01` was rerun and passed 37 checks. S1–S5.5
  cover the tool profile, request-level trace, 0/5/20/40 calibration, 12
  differential probes and four gate modes (auto / scripted_user / llm_user / human).

These controlled tasks are **not** complex tasks themselves; they are the
measurement base. Complex-task families have started: L1 (four stages, one
human gate) is running; its actual wall-clock is about 0.5–1.5 minutes, so it
validates workflow shape, not hours-long load. L2 (full paper pipeline) follows
(see Roadmap).

## What it provides

- **Plan track** — the model writes an explicit DAG (`plan.json`) before acting:
  steps, tools, arguments, dependencies, expected output and success criteria.
- **Execution trace** — every LLM call and every tool call is recorded in
  `trace.jsonl`, including retries, HTTP attempts, approval decisions and errors.
- **Workflow graph and load table** — every run exports `workflow.json`
  (nodes, edges, critical path, gate wait, stages) and `load.csv` (per-node
  tokens, latency, cache, bytes, sandbox resources) from `trace.jsonl`.
- **Node-level footprints** — latency, bytes in/out, CPU%, RSS, GPU memory,
  execution mode and environment hash per tool call; unmeasurable values are
  `null`, never `0`.
- **Plan-vs-execution analysis** — node/edge precision, recall and F1 between the
  planned DAG and the executed one, plus sequence violations.
- **Remote-tool accounting** — remote calls carry `remote_tool`, `network_path`
  and `network_rtt_ms`; unmeasurable server-side footprint is `null`, never
  mixed with local resource numbers.
- **Resettable worlds** — each task ships an initial workspace; `reset()`
  restores it and `snapshot()` records a content digest at start and end.

## Task families

| Family | Tasks | World | Tools exercised |
|---|---|---|---|
| Data reconciliation | `dr-001`, `data-reconciliation-002`, `-003` | SQLite ledgers + CSV exports | `sqlite`, `sqlite.local`, `sqlite.mcp`, `fs`, `filesystem.mcp` |
| Code repair | 31 tasks: `-001`…`-003`, 10 QuixBugs, 18 ClassEval | Small git repositories + pytest suites | `git.local`, `pytest.local`, `filesystem.mcp` |
| Customer tickets | 4 tasks: `customer-tickets-001`…`-004` | HTTP ticket service + policy SQLite | `tickets.api`, `approval.local`, `sqlite.local` |
| Complex-task pilot (L1) | 8 tasks: 4 empirical analysis + 4 SWE | Data/paper assets/report skeleton or small repos | `filesystem.mcp`, `python.local`, `stage.mark`, `gate.request`, `git.local`, `pytest.local` |

The table above is the current controlled base, not the complex-task families
themselves. A fourth customer-tickets task (`customer-tickets-004`) targets a
remote ticket endpoint and completed one real cloud end-to-end run through an SSH
tunnel on 2026-12-13 (see Results); it is not part of the nine-task milestone. The code-repair extension has
two sources: ten QuixBugs-derived single-function repairs
(`code-repair-004`, `-006`, `-008`, `-011`, `-014`, `-018`, `-021`, `-025`,
`-029`, `-031`) and eighteen ClassEval class-level repairs (`code-repair-101`…`-118`,
each breaking 2–3 methods of one class). Both retain the upstream MIT license.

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
  D --> I["run_meta.json<br/>limits · tokens · resources"]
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

Run the test suite (263 tests):

```bash
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Accept one whole task family once (fresh workspace per task, no retries):

```bash
.venv/Scripts/python.exe scripts/acceptance.py customer-tickets
# also: data-reconciliation, code-repair
```

A direct `run` writes `code/runs/<episode>/`; `scripts/acceptance.py` writes
`code/runs/<family>/<episode>/`. Each run directory contains `workspace/`,
`plan.json`, `trace.jsonl`, `eval.json` and `run_meta.json`, plus
`workflow.json` and `load.csv`.

## Contracts

| File | Written by | Contents |
|---|---|---|
| `task.json` | author | Prompt, tool whitelist, budget, success checks, initial state |
| `plan.json` | planner model | DAG: `steps` (nodes) and `edges` / `depends_on` |
| `trace.jsonl` | orchestrator | Append-only event log; the source of truth for what ran |
| `eval.json` | evaluator | Per-check results, pass/fail, score |
| `run_meta.json` | orchestrator | Host, limits, token usage, tool versions, workspace digests, network RTT stats, git commit provenance |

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

## Reading the executed workflow

`workflow.json` is the execution graph exported from `trace.jsonl` (plan,
executor LLM calls, tool calls, gate waits and submission); `load.csv` has one
row per node.

```bash
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode>
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode> --format mermaid
```

`scripts/export_workflow.py <run dir or parent dir>` rebuilds both files for
existing runs.

## Results

Nine tasks were accepted in three families; each task ran once from a fresh
workspace and all nine passed their checks.

| Family | Tasks | `eval` | `score` |
|---|---|---|---|
| Data reconciliation | 3 | 3/3 pass | 1.0 |
| Code repair | 3 | 3/3 pass | 1.0 |
| Customer tickets | 3 | 3/3 pass | 1.0 |

Plan-vs-execution alignment is reported as a **descriptive** metric. In the
original nine-task batch, eight of nine runs diverged from their plan while
still passing the task, which is the phenomenon the dataset is designed to
study.

The code-repair family has since grown to 31 tasks: 3 original repository
tasks, 10 QuixBugs single-function repairs, and 18 ClassEval class-level
repairs. Each task was run once from a fresh workspace. The family tally is
30 pass and 1 fail:

- 30 tasks (including the six ClassEval tasks 113–118) reached `eval.status=pass`
  with `score=1.0`.
- `code-repair-014-deepseek-01` (knapsack) failed with `score=0.8333`: 6 tests
  failed, 3 passed, 1 skipped; the model left the incorrect DP condition in
  place (`assert 284 == 309`, `python_testcases/test_knapsack.py:45`). This is
  a model failure, not a broken fixture, and it was not rerun.
- One provider-side `IncompleteRead` on task 103 produced no task result; that
  task was run once more and passed. All other runs are single samples.
- `code-repair-110-deepseek-01` is counted as a pass even though its run status
  is `budget_exhausted`: the final workspace already satisfied every check.

All 31 extended-family runs diverged from their plans; plan relation remains
descriptive and does not change `eval.status` or `eval.score`.

### Remote-tool evidence: customer-tickets-004 (2026-12-13)

One real end-to-end cloud run: a local Windows runner called a ticket service on
a cloud VM through an SSH tunnel, with `deepseek-flash` executing and
`deepseek-v4-pro` planning.

- `eval.status=pass`, `score=1.0`; all five checks passed (two `http_state`,
  three `trace_assert`: remote call, `exec_mode=remote_http`, `authoritative=false`).
- Four remote `tool_call`s; `network_path=remote_http_via_ssh_tunnel`; RTT
  `n=4`, min 694.7 ms, p50 1060.5 ms, p90 1284.5 ms, max 1357.9 ms.
- Four planned and four executed nodes, node P/R/F1 = 1.0; edge P=0.667 /
  R=1.0 / F1=0.8; zero order violations; `plan_followed=true`.
- Server-side footprint on the cloud host was not collected
  (`remote_server_footprint_null=4`); the host ran in no-GPU mode (no cards were
  available), so GPU memory was `null` for all four calls. This is an
  environment limitation, not a sampler failure; total tokens 4,973.
- Artifacts: `code/runs/customer-tickets-004-remote-tunnel-deepseek-01/` (a
  direct `runner.cli run` writes at the top level; the family acceptance script
  writes `code/runs/<family>/`).

This is a single run with a single model, not a stability claim. Its value is
that the end-to-end measurement chain — local runner, network, real cloud tool —
works.

### L1 pilot: 8 tasks × {oracle, pool20} (2026-12-15)

All 16 pilot runs submitted; 15 reached `eval.status=pass` and one failed:
`l1-gapminder-001-pilot-s0-pool20` (score 0.9444) passed every artifact check
but closed only three stages, missing `stage_end data_check`
(`stage_ends_total matched=3`). Oracle passed 8/8; pool20 passed 7/8.

- Mean oracle → pool20: tokens 147,236 → 213,262 (total 1,177,886 → 1,706,097);
  steps 23.1 → 25.3; tool calls 22.1 → 24.3; LLM calls 16.5 → 19.3; workflow
  nodes 40.1 → 45.0.
- With planner `deepseek-chat`, mean planning latency was about 3–4 s and
  `plan_tokens` 1.4k–2.7k per run (vs historical v4-pro 140–305 s and
  11k–22k tokens); all 16 plan relations were `diverged`.
- All 16 runs produced `workflow.json` and `load.csv`; `load.csv` rows equal
  workflow nodes. These are descriptive single-seed, single-model, n=8 numbers.

### S6 matrix (flash-only 32 runs), S7 report and S9 Go/No-Go (2026-12-15)

S6 ran 8 tasks × {oracle, pool20} × seed {0, 1} = 32 runs (agent `deepseek-flash`,
planner `deepseek-chat`, `scripted_user` lenient); no second execution model was
added, so this round is flash-only. All 32 runs produced `eval.json`,
`run_meta.json`, `workflow.json` and `load.csv`, with 24 pass / 2 fail / 6 error
(oracle and pool20 each had 12 pass / 1 fail / 3 error). The six errors are three
stream disconnects (`IncompleteRead`) and three `budget_exhausted` runs (both
`l1-iris-001` seed 1 runs and `l1-gapminder-001` seed 1 pool20); the two fails are
`l1-gapminder-001-pilot-s0-pool20` (missing `stage_end_data_check`) and
`l1-wine-001-pilot-s1-oracle` (modified read-only source files: five `file_sha256`
checks and `gate_approved` failed). Errors and fails are reported separately and
excluded from success rates.

- By seed: seed 0 = 15 pass / 1 fail; seed 1 = 9 pass / 1 fail / 6 error; seed-1
  pool20 errors mostly followed gate rejections and rework.
- Conditional means on successful runs, oracle → pool20: tokens 120,055 → 172,761;
  steps 21.5 → 23.1; tool calls 20.5 → 22.1; LLM calls 15.08 → 17.08; goodput
  (passes per million tokens) 4.16 → 2.60.
- Of 26 valid runs, 25 show non-trivial deviation (96.15%); 31/32 runs are
  `plan_relation=diverged` and one is `not_applicable` (the penguins seed-1 oracle
  whose planner disconnected). Rework is now reported in two layers: 43 events
  across 32 runs = execution layer (task-intrinsic trial and error: 21
  `repeated_validation`, 7 `repeated_execution`, 4 `tool_error`, 1 `repeated_read`;
  33 events in 4 classes) + interaction layer (external approval rejection:
  10 `gate_rejection` events in 1 class); under the 26-valid-run S9 view this is
  30 events = execution 28 (3 classes) + interaction 2. The classifier lives in
  `classify_rework` in `runner/workflow.py`; `workflow.json` and `pilot_report`
  carry per-layer fields while the old merged fields stay for compatibility.
  Simulated gate waits are non-zero in 14/32 runs (682 ms total) and are
  `scripted_user` simulated waits, not human waits.
- S7 generated `code/runs/analysis/pilot_report.json/.md` and four SVG figures
  with `scripts/pilot_report.py`.

### S6.5 human-gate calibration and S8 engine replay (2026-12-20; S6.5 12-run matrix completed 2026-12-21; simulator calibration 2026-12-22)

- S6.5 completed the planned 12 real-model human-gated episodes (penguins and
  iris `s65-{H1,H2}-01..03`; `deepseek-flash` + `deepseek-chat`, oracle
  tools): 10 pass / 1 fail / 1 error. The two non-pass runs are the 2026-12-17
  runs made before the SHA/budget fixes: iris H1-01 failed on stale read-only
  source SHA (fixed; re-evaluation under the current task passes, recorded
  status stays fail), and iris H2-01 exhausted the then 800k budget at 837,485
  tokens (now 1M; run not repeated). All 10 runs made after the fixes passed.
  The 12 runs opened 23 human gates with 13 approve / 4 reject / 6 edit, no
  timeout, mean wait 68.76 s (max 303.37 s); `human_gate_log.json` is complete
  (12 runs, 23 gates, 23 decisions, reject rate 0.1739). Four rejects led to
  rework of 333,348 / 592,113 / 421,610 / 204,191 tokens (mean 129,271.83 per
  run over all 12 runs); on 2026-12-22, post-`edit` rework was unified into
  interaction-layer `rework_tokens` (12-run total 2,891,944 / mean 240,995.33),
  and streaming `IncompleteRead` handling was hardened to 5-attempt exponential
  backoff with non-streaming fallback.
- S8 replayed 24 S6 trajectories (12 SWE + 12 science; 20 pass / 2 fail /
  2 error) and 12 S5 tool-schema groups on one RTX 4090 24GB with vLLM 0.11.0
  and Qwen2.5-7B-Instruct (`max_model_len=32768`, `max_num_seqs` 1 for traces
  and 8 for pacing, prefix caching on, KV cache 123,776 tokens). All 465
  logical trace requests are accounted for (457 ok, 6 `skipped_context_overflow`
  on one iris run above 32768 tokens, 2 HTTP 400 errors from malformed historical
  tool-call arguments in one wine run); all 12 groups (48 requests) and 4 pace
  streams (92 requests) completed. Overall trace prefix hit rate was 0.93; the
  cross-run median of warm TTFT p50 was 153.848 ms; pacing observed queueing
  in 4/339 samples (waiting max 2). For iris, cold prompt tokens were
  641/1731/3184 and cold TTFT 109.748/208.370/370.513 ms for oracle/pool20/pool40.
  The report passes all 13 checks. Limitations: `max_tokens=1` approximates
  prefill TTFT, Qwen and DeepSeek tokenizers are not directly comparable, and
  the recorded model revision `a09a35458c702b33eeacc393d103063234e8bc28` was
  looked up externally from Hugging Face (not recorded on the GPU host).
- Human-calibrated simulated gates (2026-12-22): fixed the `llm_user` reject
  path so a simulated reject actually triggers real agent rework and a second
  gate request, and added policy `human_calibrated`: empirical waits from the
  23 S6.5 human gate decisions, `reject_prob=0.25` (3/12 first-gate human
  rejects), `max_revisions=1`, `approve_if` disabled so probability drives
  decisions; the LLM reviewer still reads artifacts and writes a `note` under
  a forced decision. Ran 9 real-agent calibration episodes (penguins 4, iris
  5 incl. supplementary seed 3; deepseek-flash agent + deepseek-chat planner,
  oracle, all pass): real-agent `llm_user` 5 runs / 2 rejects / mean rework
  156,008 tokens; real-agent `scripted_user` 44 runs / 9 rejects / mean rework
  64,490.61; human 12 runs / 4 rejects / 129,271.83. Small descriptive sample.
- S9 reads the S8 report and the S6.5 human-gate log and applies six criteria
  (including `s8_engine_replay`). Comparisons filter baseline samples to
  real-model agent runs (scripted smoke agents excluded). Current decision is
  `no_go_for_expansion_pending_checks`: `failed_criteria` is empty,
  `known_limitations` is empty, `scope_skipped` is empty; `simulated_user_credibility`,
  `workflow_signal`, `calibration_signal`, `capability_load_separation` and
  `s8_engine_replay` pass; `tool_utilization` is a warning (pool20 distractor
  calls 9/426 = 2.11%) and remains the pending check. For
  `simulated_user_credibility`, same-task human-vs-baseline reject-rate
  differences are 0.2/0.1333/0.0476/0.1667 (threshold <=0.34) and mean-rework
  ratios are 1.2241/2.4437/1.5512/1.3963 (threshold <=3.0) for iris llm_user /
  scripted_user and penguins scripted_user / llm_user. Iris `llm_user` needed a
  third (approve-first-gate) sample: with only two runs one had zero rework and
  the ratio was 3.6656; the supplemental run brings it to 3 runs, reject rate
  0.3333, mean rework 162,920.67, ratio 2.4437. Human gate edits are still not
  counted in `rework_tokens`; samples are small and descriptive only.

### Second-model small comparison (2026-12-22)

- Following teacher approval, one additional execution model `deepseek-v4-pro` was added on the existing 8 L1 tasks (planner fixed to `deepseek-chat`): 8 tasks × seed 0 × oracle × `scripted_user` lenient, one run per model per task, paired with the S6 `pilot-s0-oracle` runs (`deepseek-flash`). Commands: `python scripts/run_model_comparison.py --variant v4pro`, `python scripts/compare_models.py`; outputs `runs/analysis/model_comparison.{json,md}`.
- Both arms passed 8/8. The comparison arm used 1,286,587 tokens total (mean 160,823/task) vs baseline 1,177,886 (147,236/task), per-task ratio median 0.987 (range 0.824–1.727); mean steps 22.88 vs 23.13, model calls 14.88 vs 16.50, tool calls 21.88 vs 22.13, mean execution-layer rework 1.00 vs 1.00, mean cache hit ratio 0.911 vs 0.908, mean TTFT 906.21 vs 1,498.03 ms (real API observations).
- Stable vs variable: 8/8 tasks within ±20% for workflow node count, depth, max width, plan coverage and cache hit ratio; 7/8 for steps, model calls, tool calls and plan tokens; per-task total tokens (5/8), max prompt (4/8), execution-rework location (penguins 4→0, swe-001 1→4) and TTFT/latency/wall time vary more. Workflow topology and cache behavior are comparatively stable across models, while per-task token heavy tails and real-time latency depend more on model/service state. Historical baseline runs for iris/wine/gapminder used an 800k token cap vs 1M now, but observed tokens stayed below 800k (non-binding caveat). n=8, single seed, one run per task: descriptive only; does not change the flash main matrix, is not a S9 criterion, and does not expand the task family.

### M1: Open-Weight End-to-End Closed Loop & Cross-Family Multi-Seed Comparison (2026-12-24)

- **Engine sidecar & context protection**: Added `code/runner/vllm_metrics.py` (150 ms `/metrics` sidecar writing `engine_metrics.jsonl` and aligning per-request `decode_ms`, `tpot_ms`, `engine_kv_peak_perc`, `engine_waiting_max` via exact request timestamps), and added automatic single-retry `max_tokens` shrinking on HTTP 400 context-overflow errors in `OpenAIAgent` and `Planner`.
- **3-arm × 8 L1 tasks × 2 seeds (`s0`, `s1`, `oracle` profile, 48 runs)** (`code/runs/analysis/model_comparison_v2.{json,md}`, `fig5_cross_family_invariance.svg`):
  - `deepseek-flash` (DeepSeek Cloud API): 16/16 present (`12 pass / 3 error / 1 fail`), passing mean 120,055.42 tokens, 21.50 steps, cache hit ratio 0.9010, mean TTFT 1,170.49 ms, mean decode 1,021.14 ms.
  - `deepseek-v4-pro` (DeepSeek Cloud API): 16/16 pass (`100%`), mean 170,934.81 tokens, 23.31 steps, cache hit ratio 0.9170, mean TTFT 918.78 ms, mean decode 5,346.01 ms.
  - `Qwen2.5-7B-Instruct` (AutoDL **NVIDIA GeForce RTX 4090 D**, `host_id: autodl-rtx4090d`, explicitly distinguished from S8's RTX 4090, vLLM 0.11.0): 16/16 present (`10 error / 6 fail`, **0/16 pass**), **`106/106` (100%) requests aligned to `engine_metrics.jsonl`**, all-run mean 50,348.88 tokens, 18.44 steps, cache hit ratio 0.5570, mean TTFT 240.54 ms, mean decode 11,522.08 ms, mean TPOT 17.00 ms/tok, KV cache peak 27.34%, `waiting_max=0`.
- **Hypothesis on 7B 0% pass rate**: We hypothesize that `Qwen2.5-7B-Instruct`'s reasoning, planning, and long tool-chain execution capability is too weak for L1 tasks, causing the 0% pass rate (all 8 data-analysis runs only called `stage.mark` / `gate.request` without invoking `python.local` or producing output files; SWE runs reached up to 0.9 on `l1-swe-001` s0, while `l1-swe-003` hit vLLM's 32,768 context limit with fixed `max_tokens=4096`, now guarded by dynamic shrinking). Larger open-weight models (`Qwen2.5-14B / 32B`) will be run in M2 to obtain open-weight passing pairs.
- **Cross-model invariance (`v4-pro` vs `flash`, 12 passing pairs)**: Workflow topology and prefix-cache features (`node_count`, `depth`, `max_width`, `plan_coverage`, `cache_hit_ratio`, `steps`, `tool_calls`, `llm_calls`, `plan_tokens`) remain `stable_invariant` (91.7%–100% within ±25%), whereas `tokens`, `max_prompt_tokens`, `rework_execution_count`, `mean_ttft_ms`, `mean_decode_ms` (4.29×), and `mean_tpot_ms` (3.82×) are `model_sensitive`.

## Reproducibility rules

- `null` means "not measured" (for example GPU memory without NVML, or a cloud
  host in no-GPU mode); it is never coerced to `0`.
- Seed handling is explicit: `seed_effective=false` means the provider does not
  guarantee deterministic sampling. Task outcomes are stable; exact tool-call
  counts are not.
- Local bare-metal measurements and cloud-VM runs are kept apart by
  `measurement_location`; cloud runs record resource fields as `null`.
- The ticket service has two modes: an in-process local service and a remote
  endpoint (`remote_base_url`). Remote calls carry `remote_tool=true` plus
  `network_path`/`network_rtt_ms`; a local loopback twin is labelled
  `network_path=local_loopback_twin` and is never reported as a real cloud.
  Unmeasurable server-side footprint is `null`.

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

- **M1 (completed)** — vLLM `/metrics` sidecar (`engine_metrics.jsonl`), AutoDL RTX 4090D open-weight end-to-end closed loop (`Qwen2.5-7B-Instruct`), and 3-arm × 2-seed cross-family comparison (`model_comparison_v2.{json,md}`).
- **M2 (active next stage)** — Blind vs Guided prompt-leakage audit on L1 research tasks, 2–3 minute-to-hour-level L2 heterogeneous tasks (including `ml.train` GPU workloads and multi-file SWE debugging with `llm_user` `human_calibrated` gates), and `Qwen2.5-14B / 32B` on AutoDL to obtain open-weight passing pairs.
- **M3 & M4** — Full-decode concurrent HITL KV-cache offloading/prefetching experiments (LRU vs Pin vs Gate-Aware) and Dataset Release v1.0 (HuggingFace Parquet + OpenTelemetry `gen_ai` export).

## License

The runner code and documentation are released under the MIT License (see [LICENSE](LICENSE)).
The synthetic task fixtures declare `CC-BY-4.0`; the QuixBugs- and ClassEval-derived fixtures
retain the upstream MIT license. See [DATA_CARD.md](DATA_CARD.md) for scope, provenance and
known limitations.

## Contact

Gan Jianbang (甘建邦) — ganjianbang2025@stu2025.jnu.edu.cn
Jinan University, Department of Computer Science
