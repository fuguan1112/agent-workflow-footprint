<div align="center">

# 智能体复杂任务工作流与时空负载数据集

**不只记录智能体答了什么，还记录它怎么计划、实际执行了什么，以及每个节点在时间、Token 与显存上花了多少资源。**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![测试](https://img.shields.io/badge/tests-304%20passed-brightgreen.svg)](#快速开始)
[![任务](https://img.shields.io/badge/tasks-54%20formal-9cf.svg)](#任务集概览)
[![里程碑](https://img.shields.io/badge/milestone-Release%20v1.0%20(M4)-informational.svg)](#实验结果汇总m1--m3-b)

[English](README.md) · [运行器说明](code/README.md) · [设计方案](设计方案.md) · [数据卡](DATA_CARD.md) · [第 1 周调研报告](notes/调研报告_第1周.md)

</div>

---

## 项目简介

本项目构建面向**长程复杂任务的智能体工作流与推理引擎时空负载数据集**，核心记录五层闭环数据：

1. **计划图 vs. 执行图**：`plan.json`（规划 DAG）与 `workflow.json`（真实执行图、关键路径与顺序偏离）。
2. **嵌套工具池**：`oracle`（最小核心集）对比 `pool20` / `pool40`（核心集 + 确定性干扰项），剥离工具声明税与行为漂移。
3. **双层返工分类**：区分**执行层**内生试错（`tool_error` / `repeated_validation` / `repeated_execution` / `repeated_read`）与**交互层**外部打回（`gate_rejection`）。
4. **真人校准人工门**：`human` 真人审批与基于 23 次真人等待样本校准的 `llm_user`（`human_calibrated`，均值 68.76 s，最大 303.37 s）。
5. **引擎物理遥测侧车**：`vllm_metrics.py` 以 150 ms 轮询 `/metrics` 并按请求时间戳精确对齐 `decode_ms`、`tpot_ms`、`engine_kv_peak_perc` 与 `engine_waiting_max`。

---

## 任务集概览

当前共 **54 道正式任务**（另含 1 道 `fs-001` 冒烟题）：

| 层级 | 任务族 | 题数 | 领域与工具 |
| --- | --- | ---: | --- |
| **L0 受控底座** | `data-reconciliation`、`code-repair`、`customer-tickets` | 38 | SQLite+CSV（3）、QuixBugs/ClassEval git+pytest（31）、HTTP 工单+SSH 隧道（4） |
| **L1 试点（Guided）** | 实证分析 + SWE | 8 | 4 道实证分析（penguins/iris/wine/gapminder，4 阶段+1 门）+ 4 道 SWE（`l1-swe-001..004`） |
| **L1 审计（Blind）** | 去提示泄露对照 | 4 | `l1-*-001-blind`：清除提示与 README 泄露线索（残留 0 处）并启用隐藏判分器 |
| **L2 异构长程** | 跨领域长程任务 | 4 | `l2-sciml-001`（`ml.train`+`llm_user`）、`l2-swe-multi-001`、`l2-service-net-001`（`service.http`+故障注入）、`l2-ops-cycle-001`（`sim.eval` 环路调优） |

---

## 架构与快速开始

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
  J["vLLM /metrics"] -. "150ms 侧车" .-> K["engine_metrics.jsonl"]
```

环境要求 Python 3.12（建议使用 `code/.venv`）：

```powershell
cd code
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env   # 填写 DEEPSEEK_API_KEY

# 运行全量单元测试（304 passed, 71 subtests passed）
.venv\Scripts\python.exe -m pytest tests -q

# 运行单条冒烟任务（无需 API key）
.venv\Scripts\python.exe -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

---

## 实验结果汇总（M1 – M3-B）

### 1. M1–M3-A L1 七臂三家族跨模型对比（`oracle`，8 题 × 2 seeds = 16 runs/臂）

| 模型臂 | 端点 / 硬件 | 状态分布 | 总通过率 | 有效通过率 | 成功均值 Tokens | 缓存命中率 | 平均 TTFT | 引擎对齐 | KV 峰值 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `DeepSeek-V4-Pro` | DeepSeek Cloud API | `16 pass` | **100.0%** | **100.0%** | 170,935 | 91.7% | 919 ms | - | - |
| `deepseek-flash` | DeepSeek Cloud API | `12 pass / 1 fail / 3 error` | 75.0% | 92.3% | 120,055 | 90.1% | 1,170 ms | - | - |
| `Qwen3.5-Flash (API)` | 阿里云百炼 DashScope API | `15 pass / 1 error` | **93.8%** | **100.0%** | 219,441 | - | 851 ms | - | - |
| `Kimi-K3.2-Flash (API)` | Moonshot Cloud API | `15 pass / 1 error` | **93.8%** | **100.0%** | 151,796 | 85.9% | 2,908 ms | - | - |
| `Qwen3-30B-A3B-Instruct (vLLM)` | AutoDL `RTX 6000D 84GB` (vLLM 0.11.0, BF16) | `9 pass / 2 fail / 5 error` | **56.3%** | **81.8%** | 80,152 | 85.7% | 467 ms | `237/237` | 24.6% |
| `Qwen2.5-7B-Instruct` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 6 fail / 10 error` | 0.0% | 0.0% | - | 55.7%（全量） | 241 ms | `106/106` | 27.3% |
| `Qwen2.5-14B-Instruct-AWQ` | AutoDL `RTX 4090 D 24GB` (vLLM 0.11.0) | `0 pass / 8 fail / 8 error` | 0.0% | 0.0% | - | 38.2%（全量） | 420 ms | `62/62` | 24.3% |

- **严格跨家族不变量**（非 DeepSeek 家族 `Qwen3-30B-A3B`、`Qwen3.5-Flash` & `Kimi-K3.2-Flash` 对 `deepseek-flash` 共 31 对成功配对）：7 项工作流结构与缓存指标（`max_width` 100%、`cache_hit_ratio` 100%、`plan_coverage` 93.5%、`steps` 87.1%、`node_count` 83.9%、`tool_calls` 83.9%、`depth` 77.4%）在 ±25% 内保持 `stable_invariant`；`plan_tokens`、`tokens`、`max_prompt_tokens`、`llm_calls`、`rework_execution_count`、`mean_ttft_ms`、`mean_decode_ms`、`mean_tpot_ms` 属 `model_sensitive`。
- **开源规模缩放（`7B → 14B-AWQ → 30B-A3B BF16`）**：`7B / 14B-AWQ` 因规划执行能力不足与 4-bit AWQ 慢解码（~109.1 ms/tok TPOT）通过率 `0%`，而 `Qwen3-30B-A3B-Instruct-2507` 取得 **56.3% 总通过率 / 81.8% 有效通过率** 并完成 `237/237` 请求的 vLLM `/metrics` 物理对齐（冷启 `41.5%` → 预热 `89.8%`）。

### 2. M2-A & M3-B 跨家族 L1 去提示泄露审计（Blind vs Guided，4 题 × 2 seeds = 8 对/家族）

- 清除 4–6 处提示/README 泄露线索至 `0` 处、保持判分项完全一致：
  - `deepseek-flash`：Guided `8/8`（`272,925` tok）→ Blind `8/8`（`421,203` tok，成功均值 **+54.3%**）。
  - `Qwen3.5-Flash`：Guided `7/8`（全量均值 `447,883` tok）→ Blind `5/8`（全量均值 `585,113` tok，**+30.6%**，3 条触及 1M–1.2M 预算上限）。
  - `Kimi-K3.2-Flash`：Guided `7/8`（全量均值 `224,400` tok）→ Blind `6/8`（全量均值 `599,268` tok，**+167.1%**，2 条触及 1M–1.2M 预算上限）。

### 3. M3-B 跨家族嵌套工具池因果剥离（`oracle ⊂ pool20 ⊂ pool40`，`seeds 0 & 1`，144 runs）

| 家族 | `oracle` 通过/均值/GP | `pool20` 通过/均值/GP | `pool40` 通过/均值/GP | 核心发现（跨 Seed 0–1 严格配对） |
| --- | --- | --- | --- | --- |
| `DeepSeek-Flash` | `12/16` / 120.1K / 4.16 | `12/16` / 172.8K / 2.60 | `16/16` / 213.7K / 4.68 | `pool40` **+48.1%**（n=12；+39.0K 声明税 + 18.8K 漂移；S0 +52.8%，S1 +26.8%） |
| `Qwen3.5-Flash` | `15/16` / 219.4K / 3.48 | `14/16` / 260.2K / 2.39 | `14/16` / 267.6K / 2.89 | `pool20` **+29.3%** / `pool40` **+13.8%**（S0 +26.4%，S1 +6.0%）；+45.9K 声明税 |
| `Kimi-K3.2-Flash` | `15/16` / 151.8K / 6.43 | `16/16` / 145.6K / 6.87 | `16/16` / 159.2K / 6.28 | 工具菜单抗干扰稳健（`6.43 → 6.28` pass/Mtok；+2.2%），2–4 次干扰调用 |

### 4. M3-B 计划-执行偏离全景矩阵与引擎负载耦合实证（含真实并发 vLLM 压测）

- **跨层级 × 跨家族偏离矩阵**（覆盖 **302** 条运行）：总体偏离率 **99.33%（`298/300`）**，L2 执行深度比达 `5.35×–9.48×`；返工总次数与总 Token 呈正相关（`r = 0.2910`）。
- **56 条真实 GPU 遥测（92,870 条 vLLM `/metrics` 样本，0 抢占）**：冷启缓存命中 `13.6%–41.5%` → 预热后跃升至 `60.0%–89.8%`；`prompt_tokens` 与 KV 峰值强相关（`r = 0.914–0.996`）；`Qwen7B` 上返工请求延迟为正常请求的 **2.16 倍**（`19,661 ms` vs `9,095 ms`）。
- **HITL KV 保留实证（分析模型 + 真实并发 vLLM 压测）**：在 `Qwen3-30B-A3B` 真实并发压测（`116,976` tokens 受限 HBM、`8.0 s` 门等待）中，`C=16` 时 `HBM-LRU (APC)` 命中率骤降至 **`0.3%`**（恢复 TTFT 飙升至 `3,475.3 ms`），而 vLLM `OffloadingConnector`（`CPU-KV-Offload`）维持 **`99.7%`** 命中率并将恢复 TTFT 降至 **`1,256.0 ms`（快 2.77×）**、总吞吐从 `10,468` 提升至 `14,257 tok/s`。剔除执行返工 / 全部两层返工后，184 条通过运行 Goodput 由 `4.266` 升至 `4.764` / **`5.562` pass/Mtok**。

### 5. M2-B & M3-A L2 四道异构长程任务（4 题 × 2 seeds = 8 runs/臂，`oracle`）

| 模型臂 | Pass / Fail / Error | 逐题表现与遥测摘要 |
| --- | --- | --- |
| `deepseek` API | **7 / 1 / 0** | `l2-sciml-001` 取消 1.5M 硬上限后 2/2 pass（2.34M–3.55M tok，69–84 步）；`l2-swe-multi-001` 2/2 pass（85K–235K tok）；`l2-ops-cycle-001` 2/2 pass（433K–535K tok）；`l2-service-net-001` 1 pass / 1 fail [0.9412]（623K–709K tok） |
| `kimi32flash` API (`kimi-k3.2-flash`) | **4 / 1 / 3** | `l2-swe-multi-001` 2/2 pass（108K–143K tok）；`l2-sciml-001` s1 pass（2.54M tok），s0 error（触发 `step_limit=100`，10.25M tok）；`l2-ops-cycle-001` s1 pass（253K tok），s0 error（planner HTTP 400）；`l2-service-net-001` s0 fail [0.8824]，s1 error（触发 `token_limit`，1.51M tok） |
| `qwen35flash` API (`qwen3.5-flash`) | **2 / 4 / 2** | `l2-swe-multi-001` 2/2 pass（115K–195K tok）；`l2-sciml-001` 2 fail（`0.8889`/`0.9444`，436K–1.78M tok）；`l2-service-net-001` 2 fail（`0.8824`，485K–706K tok）；`l2-ops-cycle-001` 2 error（触发 `step_limit=100`，339K–1.21M tok） |
| `Qwen2.5-14B-Instruct-AWQ` (`RTX 4090 D`) | **0 / 6 / 2** | 阶段最高得分达 `0.8824`（SWE）与 `0.7778`（SciML），`l2-service-net-001` 两 seed 均因畸形 JSON 触发 HTTP 400；引擎侧车采集 **33,701** 条样本（0 报错、0 抢占），前缀缓存命中率均值 **72.33%**（最高 `98.38%`），KV 峰值 **45.7%**，TPOT `109.6 ms/tok` |

### 6. 受控底座与校准摘要

- **L0 底座**：`code-repair` 30/31 通过、`customer-tickets` 3/3 通过（含 `004` 云端 SSH 隧道实测通过）、`data-reconciliation` 3/3 通过。
- **工具池与人工门校准**：`oracle` → `pool20` 使成功均值 token 从 `120.1K` 升至 `172.8K`、goodput 从 `4.16` 降至 `2.60` 通过/Mtok；S6.5 12 条真人审批（23 次决定，均值 68.76 s）完成 `llm_user`（`human_calibrated`）校准。

---

## 实验结果在哪看

> 注：按 [.gitignore](.gitignore) 约定，`code/runs/` 不提交至 Git，所有原始轨迹与汇总报告均保存在本地对应目录。

- **汇总分析报告与图表**（`code/runs/analysis/`）：
  - M3-A 六臂三家族对比：`model_comparison_v3.md` / `.json`、`fig6_cross_family_invariance_v3.svg`（另含早期 `model_comparison_v2.*`、`fig5_*`）
  - M3-B 跨家族工具池与 Blind 审计：`tool_pool_cross_family.md` / `.json`、`fig7_tool_pool_cross_family.svg`、`blind_vs_guided_cross_family.md` / `.json`、`fig8_blind_vs_guided_cross_family.svg`
  - M3-B 偏离全景矩阵与引擎负载耦合：`plan_divergence_report.md` / `.json`、`fig9_plan_divergence_matrix.svg`、`engine_load_coupling.md` / `.json`、`fig10_engine_load_coupling.svg`、`fig11_hitl_kv_simulation.svg`
  - M2-A 单家族去提示泄露审计：`blind_vs_guided.md` / `.json`
  - M2-B & M3-A L2 长程任务报告：`l2_pilot_report.md` / `.json`（DeepSeek）、`l2_pilot_report_kimi32flash.md` / `.json`（Kimi）、`l2_pilot_report_qwen35flash.md` / `.json`（Qwen3.5-Flash）、`l2_pilot_report_qwen14b.md` / `.json`（Qwen14B-AWQ）
  - 早期 S6/S8/S9 基线报告：`pilot_report.md`、`s8_replay_report.md`、`s9_go_nogo.md`、`fig1`–`fig4` SVG 图表
- **M4 Dataset Release v1.0 发布包**（`code/runs/release_v1/`）：
  - **314** 个规范 Episode（`episodes.{jsonl,parquet}`、`workflows.{jsonl,parquet}`）、**5,008** 条请求、**6,918** 条工具调用、**1,106** 条阶段区间、**92,870** 条 vLLM 遥测，附带 OpenTelemetry `gen_ai` 与 AIPerf 回放互操作迹；**同步导出 JSONL（`61.24 MB`）与 HuggingFace Snappy Parquet（`3.79 MB`，8/8 子集全覆盖 + `release_v1/README.md` Dataset Card）**（`release_audit.md`：**PASS**，密钥/宿主机路径/PII 泄露均为 `0`）。
  - 一键复现与导出：`.venv\Scripts\python.exe scripts\reproduce_all_reports.py` 与 `scripts\export_release_bundle.py`。

---

## 后续路线

- **M1–M4 + 补强（已完成）**：vLLM `/metrics` 侧车闭环、七臂三家族 L1/L2 跨家族验证（含 `Qwen3-30B-A3B` BF16 端到端通过 + `/metrics`）、双 Seed 跨家族嵌套工具池（144 条）与 Blind 审计、302 条偏离全景矩阵、56 条 GPU 引擎负载 + 真实并发 `CPU-KV-Offload` HITL 压测，以及 **Dataset Release v1.0 发布包**（314 条脱敏 Episode 双写 JSONL + `3.79 MB` HuggingFace Parquet、OTel/AIPerf 互操作、`DATA_CARD.md` 与 17 份报告一键复现）。

## 许可与联系

运行器代码与文档采用 MIT 许可（见 [LICENSE](LICENSE)）；合成任务采用 `CC-BY-4.0`；QuixBugs/ClassEval 衍生夹具沿用上游 MIT（详见 [DATA_CARD.md](DATA_CARD.md)）。
联系：**甘建邦** — `ganjianbang2025@stu2025.jnu.edu.cn`（暨南大学 计算机科学系）。
