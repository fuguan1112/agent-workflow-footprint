<div align="center">

# 智能体工作流与节点足迹数据集

**不只记录智能体答了什么，还记录它怎么计划、实际执行了什么、每个节点花了多少资源。**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![测试](https://img.shields.io/badge/tests-103%20passed-brightgreen.svg)](#快速开始)
[![任务](https://img.shields.io/badge/tasks-3%20%E6%97%8F%20%C3%97%203-9cf.svg)](#任务族)
[![里程碑](https://img.shields.io/badge/milestone-B1%20accepted-informational.svg)](#结果)

[English](README.md) · [设计方案](设计方案.md) · [运行器说明](code/README.md)

</div>

---

## 为什么做这个数据集

现有智能体基准大多只对最终答案判分，看不到三件关键的事：工作流长什么样、
每个节点花了多少资源、计划与执行差在哪里。

本仓库是一个**可复现、可观测的多步智能体任务基准框架**。每个 episode 在隔离、
可重置的工作区里，对真实本地软件（SQLite、Git、pytest、MCP 服务、HTTP 工单服务）
执行任务，并产出四份可回放、可审计的工件。

## 提供什么

- **计划轨**：模型先写出显式 DAG（`plan.json`）——步骤、工具、参数、依赖、
  预期输出与成功标准。
- **执行轨迹**：每次 LLM 调用与工具调用都记入 `trace.jsonl`，包含重试、
  HTTP 尝试、审批决定与错误。
- **节点级足迹**：每次工具调用的延迟、字节数、CPU、RSS、显存、执行模式与环境哈希；
  测不到的值写 `null`，不写 `0`。
- **计划 vs 执行**：计划 DAG 与执行 DAG 的节点/边 P/R/F1，以及顺序违规。
- **可重置世界**：每个任务自带初始工作区，`reset()` 恢复，`snapshot()`
  记录首尾内容摘要。

## 任务族

| 任务族 | 题目 | 世界 | 使用的工具 |
|---|---|---|---|
| 数据核对 | `dr-001`、`data-reconciliation-002`、`-003` | SQLite 账本 + CSV 导出 | `sqlite`、`sqlite.local`、`sqlite.mcp`、`fs`、`filesystem.mcp` |
| 代码修复 | `code-repair-001`、`-002`、`-003` | 小型 git 仓库 + pytest | `git.local`、`pytest.local`、`filesystem.mcp` |
| 客服工单 | `customer-tickets-001`、`-002`、`-003` | HTTP 工单服务 + 策略库 | `tickets.api`、`approval.local`、`sqlite.local` |

另有 `customer-tickets-004` 专测远端工单端点，不属于九题里程碑。

## 架构

```mermaid
flowchart LR
  A["task.json"] --> B["Planner"]
  B --> C["plan.json"]
  C --> D["Orchestrator"]
  D --> E["ToolRuntime"]
  E --> F["trace.jsonl"]
  F --> G["Evaluator"]
  G --> H["eval.json"]
  D --> I["run_meta.json"]
```

## 快速开始

```bash
cd code
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
copy .env.example .env        # 填 DEEPSEEK_API_KEY
.venv/Scripts/python.exe -m runner.cli run --episode episodes/customer-tickets-001-deepseek-02.yaml --force
.venv/Scripts/python.exe -m unittest discover -s tests -v          # 103 条
.venv/Scripts/python.exe scripts/acceptance.py customer-tickets    # 按任务族验收
```

产物写入 `code/runs/<任务族>/<episode>/`，含 `workspace/`、`plan.json`、
`trace.jsonl`、`eval.json`、`run_meta.json`。

## 查看任务 DAG

DAG 是计划模型生成的，不是手写图。`steps` 是节点，`depends_on`（与
`edges` 一致）是边；实际执行路径见 `trace.jsonl` 的 `tool_call`。

```bash
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03 --format mermaid
```

## 结果

九题分三族验收，每题一次、全新工作区，九题全部通过。

| 任务族 | 题目数 | `eval` | `score` |
|---|---|---|---|
| 数据核对 | 3 | 3/3 通过 | 1.0 |
| 代码修复 | 3 | 3/3 通过 | 1.0 |
| 客服工单 | 3 | 3/3 通过 | 1.0 |

计划与执行的一致度只作**描述性指标**：九次运行中八次计划发生偏离但任务仍通过，
这正是数据集要研究的现象。

## 复现与测量规则

- `null` 表示“没测到”（例如无 NVML 时的显存），不会写成 `0`。
- 随机性显式记录：`seed_effective=false` 表示 provider 不承诺确定性采样；
  任务结果稳定，工具调用次数不稳定。
- 本地裸机与云主机分开记：`measurement_location` 区分，云上资源字段为 `null`。
- 工单服务有本地与远端两种模式；本地回环替身标 `network_path=local_loopback_twin`，
  不会冒充真实云端。

## 目录

```text
.
├── README.md / README.zh-CN.md
├── 设计方案.md
├── notes/
└── code/
    ├── runner/     # 编排器、agent、工具、评测
    ├── tasks/      # 任务合同 + 初始工作区
    ├── episodes/   # 运行配置
    ├── tests/      # 测试
    └── scripts/    # 验收、审计、DAG 查看
```

## 下一步

- **B2**：每个任务族扩到 30–50 条，加入检查器规则、失败注入与并行运行。
- 发布前补顶层许可证、数据卡与引用信息。

## 联系方式

甘建邦 — ganjianbang2025@stu2025.jnu.edu.cn
暨南大学 信息科学技术学院 计算机科学系
