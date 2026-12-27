<div align="center">

# 智能体复杂任务工作流与时空负载数据集

**不只记录智能体答对了没有，还记录它如何规划、实际如何执行，以及每个节点在时间、Token 与显存上的真实代价。**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![测试](https://img.shields.io/badge/tests-288%20passed-brightgreen.svg)](#快速开始)
[![任务](https://img.shields.io/badge/tasks-54-9cf.svg)](#任务体系)
[![里程碑](https://img.shields.io/badge/milestone-M2%20completed-informational.svg)](#最新实验结果m1m2)

[English](README.md) · [设计方案](设计方案.md) · [运行器说明](code/README.md) · [数据卡](DATA_CARD.md) · [第1周调研](notes/调研报告_第1周.md)

</div>

---

## 项目简介

本项目构建一个可复现的**智能体复杂任务工作流与时空负载数据集**，聚焦多阶段、多工具、易出错的长程 Agent 执行过程及其对下游大模型推理引擎（KV-Cache、延迟、吞吐）的负载影响。区别于只看最终通过率的基准，每次运行均形成**五维闭环观测**：

1. **计划轨 vs 执行轨 DAG**：记录规划器生成的 `plan.json` 与实际执行图 `workflow.json`，量化节点/边 P/R/F1 与顺序违规。
2. **双层返工分类**：严格区分任务内生试错（执行层：`repeated_validation`、`repeated_execution`、`tool_error`、`repeated_read`）与外部人工审批打回（交互层：`gate_rejection`、`edit`）。
3. **真人校准的 HITL 人工门**：记录真实审批等待与打回返工代价，并提供按真实分布校准的 `human_calibrated` `llm_user` 门控。
4. **嵌套工具池扰动**：通过 `oracle` → `pool20` → `pool40` 的包含关系，剥离工具声明税与模型行为漂移。
5. **vLLM 物理引擎旁路遥测**：以 150 ms 轮询 `/metrics` 落盘 `engine_metrics.jsonl`，按请求时间戳精确对齐 TTFT、Decode、TPOT、前缀缓存命中率、KV 显存峰值与排队数。

---

## 任务体系

仓库当前包含 **54 道正式任务**（另有 1 道 `fs-001` 冒烟题）：

| 层级 | 题数 | 领域与任务构成 | 核心工具 |
|---|---:|---|---|
| **基础受控底座** | 38 | 代码修复 31（原生 3 + QuixBugs 10 + ClassEval 18）、客服工单 4、数据核对 3 | `filesystem.mcp`、`sqlite.mcp`、`git.local`、`pytest.local`、`tickets.api`、`approval.local` |
| **L1 Guided** | 8 | 4 道实证分析（`penguins` / `iris` / `wine` / `gapminder`，4 阶段 + 人工门）+ 4 道 SWE（3 阶段） | `filesystem.mcp`、`python.local`、`stage.mark`、`gate.request`、`git.local`、`pytest.local` |
| **L1 Blind** | 4 | L1 实证分析题的去提示泄露版本（引入隐藏判分器，清除 README/提示线索） | 同 L1 Guided |
| **L2 异构长程** | 4 | `l2-sciml-001`（PyTorch 训练 + 人工门）、`l2-swe-multi-001`（多文件 SWE）、`l2-service-net-001`（HTTP + SQLite 故障注入排障）、`l2-ops-cycle-001`（带环路迭代的 SLO 调优） | `ml.train`、`service.http`、`sim.eval`、`python.local`、`sqlite.local`、`git.local`、`pytest.local`、`gate.request` |

---

## 系统架构

```mermaid
flowchart LR
  A["task.json<br/>提示 · 工具 · 预算"] --> B["Planner"]
  B --> C["plan.json<br/>计划 DAG"]
  C --> D["Orchestrator"]
  D --> E["ToolRuntime<br/>MCP · 本地 · HTTP · ML/Sim"]
  D --> V["vLLM 旁路采集<br/>150ms /metrics"]
  E --> F["trace.jsonl"]
  V --> VM["engine_metrics.jsonl"]
  F --> G["Evaluator & Exporter"]
  G --> H["eval.json · workflow.json · load.csv"]
  D --> I["run_meta.json"]
```

---

## 最新实验结果（M1–M2）

### 1. L1 四臂跨模型对比（8 题 × 2 seeds = 16 runs/臂，`oracle` 工具池）

| 模型臂 | 运行环境 | 结果分布（16 runs） | 均值 Tokens | 均值步数 | 缓存命中率 | 均值 TTFT | 均值 Decode | 均值 TPOT |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V4-Pro` | 云端 API | **16 pass** (100%) | 170,935 | 23.31 | 91.70% | 918.8 ms | 5,346.0 ms | — |
| `deepseek-flash` | 云端 API | **12 pass** / 1 fail / 3 err (有效 92.3%) | 120,055 | 21.50 | 90.10% | 1,170.5 ms | 1,021.1 ms | — |
| `Qwen2.5-7B-Instruct` | vLLM (AutoDL RTX 4090 D) | **0 pass** / 6 fail / 10 err | 50,349 | 18.44 | 55.70% | 240.5 ms | 11,522.1 ms | 17.0 ms/tok |
| `Qwen2.5-14B-Instruct-AWQ` | vLLM (AutoDL RTX 4090 D) | **0 pass** / 8 fail / 8 err | 14,027 | 9.19 | 38.20% | 420.1 ms | 113,603.2 ms | 109.1 ms/tok |

*注：DeepSeek 两臂为通过样本均值，Qwen 两臂为全量运行均值。两个 GPU 臂均实现 100% 引擎指标对齐（7B：106/106，KV 峰值 27.34%；14B-AWQ：62/62，KV 峰值 24.34%）。*

- **跨模型不变量（DeepSeek 两臂 12 对通过样本）**：`node_count`、`depth`、`max_width`、`plan_coverage`、`cache_hit_ratio`、`steps`、`llm_calls`、`tool_calls`、`plan_tokens` 等 **9 项工作流与缓存指标**在 ±25% 容差内保持稳定（`stable_invariant`，91.7%–100% 配对稳定）；而总 token、`max_prompt_tokens`、执行层返工及 TTFT/Decode/TPOT 属于 `model_sensitive`。
- **中小开源模型边界（7B / 14B-AWQ）**：通过率 0% 主要源于长工具链规划与纠错能力不足（7B 在全部 8 次数据分析中跳过了 `python.local`；14B-AWQ 在工具报错后常以纯文本幻觉续写调用与结果导致提前提交，且 4-bit AWQ 解码较慢）。

### 2. L1 去提示泄露审计：Blind vs Guided（4 道科研题 × 2 seeds = 8 runs/组）

| 组别 | 判分线索命中 | 通过率 | 成功均值 Tokens | 成功均值步数 | 执行层返工均值 | 交互层返工均值 |
|---|---:|---:|---:|---:|---:|---:|
| **Guided** (`guided-oracle`) | 4–6 | 8/8 (100%) | 272,925 | 30.5 | 0.75 | 0.00 |
| **Blind** (`blind-oracle`) | **0** | 8/8 (100%) | 421,203 (+54.3%) | 35.5 | 1.50 | 0.38 |

清除提示泄露后任务仍保持 100% 可解，同时真实暴露了更高的探索与返工负载。

### 3. L2 异构长程任务正式运行（4 题 × 2 seeds = 8 runs/臂，`oracle` 工具池）

- **DeepSeek API 臂（5/8 pass，1 fail，2 error）**：
  - `l2-swe-multi-001`：2/2 pass（85.3K–235.4K tokens）
  - `l2-ops-cycle-001`：2/2 pass（433.2K–535.1K tokens）
  - `l2-service-net-001`：1 pass / 1 fail（得分 0.9412；622.7K–709.4K tokens）
  - `l2-sciml-001`：0/2 error（两 seed 均超出 1.5M token 预算上限，实耗 1.53M–1.57M tokens）
- **Qwen2.5-14B-Instruct-AWQ 臂（AutoDL RTX 4090 D，0/8 pass，6 fail，2 error）**：
  - 部分任务推进至较高阶段得分（`l2-swe-multi-001` 最高 `0.8824`、`l2-sciml-001` 最高 `0.7778`）；`l2-service-net-001` 因生成截断的畸形 JSON 工具参数触发 vLLM `HTTP 400`。
  - 引擎侧车全程共采集 **33,701 条**样本（0 报错、0 KV 抢占），前缀缓存命中率均值 **72.33%**（单次最高 **98.38%**），单路 KV-Cache 峰值从 L1 的 24.3% 升至 **45.7%**，平均 TPOT **109.64 ms/tok**。

### 4. 人工门校准与工具声明税

- **真人人工门（S6.5）**：12 条人工门控 run 共触发 23 次审批（13 approve / 4 reject / 6 edit），平均等待 **68.76 s**（最长 **303.37 s**），统一计入 `edit` 后交互层返工均值达 **240,995 tokens/run**。
- **工具池开销**：工具从 `oracle` 扩至 `pool40` 时冷启动声明开销最高涨至 36 倍，但引擎侧 warm prefix cache 可吸收绝大部分固定声明税（回放命中率最高达 99.5%）。

---

## 快速开始

环境要求：Python 3.12。

```bash
cd code
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # Linux / macOS
copy .env.example .env        # 填入 DEEPSEEK_API_KEY
```

运行全量回归测试（**288 项通过**）：

```bash
.venv/Scripts/python.exe -m pytest tests -q
```

运行单条 episode 并查看计划/执行图：

```bash
.venv/Scripts/python.exe -m runner.cli run --episode episodes/customer-tickets-001-deepseek-02.yaml --force
.venv/Scripts/python.exe scripts/show_dag.py runs/<episode> --format mermaid
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode> --format mermaid
```

单次运行产物保存在 `code/runs/<run_id>/`（含 `plan.json`、`trace.jsonl`、`workflow.json`、`load.csv`、`eval.json`、`run_meta.json`，vLLM 运行另含 `engine_metrics.jsonl`）；汇总分析报告与图表位于 `code/runs/analysis/`。

---

## 复现规范与目录结构

- **严格区分 `null` 与 `0`**：无法直接观测的指标（如远端云主机 GPU 显存）一律记为 `null`，绝不伪造为 `0`。
- **隔离世界与位置记账**：每个 episode 从 `reset()` 快照启动，在 `run_meta.json` 中记录工作区哈希与 `measurement_location` / `network_path`。

```text
.
├── README.md / README.zh-CN.md
├── 设计方案.md              # 顶层设计与任务规范
├── DATA_CARD.md             # 数据集范围、来源与已知局限
├── notes/                   # 文献调研与操作指南
└── code/
    ├── runner/              # 编排器、Agent、工具适配器、评测器与 vLLM 侧车
    ├── tasks/               # 54 道正式任务定义与初始工作区
    ├── episodes/            # Episode 运行配置
    ├── tests/               # 288 项单元与契约测试
    └── scripts/             # 批跑脚本、审计器、报告生成与 DAG 可视化
```

---

## 路线图

- **M1（已完成）**：vLLM `/metrics` 旁路采集、AutoDL RTX 4090 D 开源端到端闭环与 L1 跨家族多模型对比（`model_comparison_v2.{json,md}`）。
- **M2（已完成）**：L1 Blind vs Guided 去提示泄露审计（`blind_vs_guided.{json,md}`）与 4 道异构长程 L2 任务双臂正式运行（`l2_pilot_report*.{json,md}`）。
- **M3（下一阶段）**：完整 Decode 多并发 HITL KV-Cache 调度验证（HBM LRU vs 全量 Pin vs 人工门感知卸载/预取）。
- **M4**：数据集 v1.0 正式发布（HuggingFace Parquet + OpenTelemetry `gen_ai` 导出）。

## 许可与联系

运行器代码与文档采用 **MIT** 许可（见 [LICENSE](LICENSE)）；合成任务夹具采用 **CC-BY-4.0**，QuixBugs 与 ClassEval 衍生夹具沿用上游 MIT 许可，详见 [DATA_CARD.md](DATA_CARD.md)。

**甘建邦** — `ganjianbang2025@stu2025.jnu.edu.cn` · 暨南大学 信息科学技术学院 计算机科学系
