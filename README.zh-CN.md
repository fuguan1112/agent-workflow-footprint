<div align="center">

# 智能体复杂任务工作流与时空负载数据集

**不只记录智能体答了什么，还记录它怎么计划、实际执行了什么，以及每个节点在时间和空间上花了多少资源。**

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![测试](https://img.shields.io/badge/tests-202%20passed-brightgreen.svg)](#快速开始)
[![任务](https://img.shields.io/badge/tasks-38-9cf.svg)](#任务族)
[![里程碑](https://img.shields.io/badge/milestone-B1%20accepted-informational.svg)](#结果)

[English](README.md) · [设计方案](设计方案.md) · [运行器说明](code/README.md) · [数据卡](DATA_CARD.md)

</div>

---

## 这个数据集研究什么

本项目构建**智能体复杂任务工作流与时空负载数据集**，研究对象是产业级智能体在处理
**复杂任务**时产生的工作流及其时空负载特性。这里的“复杂任务”指跨多个工具、多个阶段、
可能跨天且失败需要重试的任务；最典型的例子是**从零开始完成一篇论文的全部环节**：
读文献、找代码、装环境、跑实验、失败重试、画图、写稿、改稿、等反馈、提交。

数据集要记录两件事：

1. **工作流**：任务被拆成哪些节点、节点之间怎么依赖、实际执行是否偏离计划、偏离发生在哪一步。
2. **时空负载**：每个节点的延迟、CPU/GPU/内存、字节数、token 用量，以及这些量在时间上
   （阶段、重试、等待）和空间上（本地裸机、云主机、远端工具、网络链路）的分布。

核心口径：**不只记录答案对不对，还记录它是怎么做的、每一步花了多少资源。**

## 当前做到哪一步（B1/B2 过渡）

目标场景“论文全流程”跨天、跨工具、失败是常态，直接采集的成本和工程难度都高。
当前阶段先搭**受控任务底座**，把采集链路、判分、足迹测量和远端工具调用跑通：

- 38 道正式任务：代码修复 31、客服工单 4、数据核对 3；另有 1 道 `fs-001` 冒烟题。
- 105 个 episode 配置（48 个基础配置 + 57 个 L1 配置：12 scripted + 4 deepseek Penguins + 9 条人工门策略 + 32 条 8 题×{oracle,pool20}×2 seed pilot）；40 份 canonical `eval.json`
  （38 道正式任务各 1 份，加 2 份冒烟）。
- 工具形态覆盖文件、SQLite、Git、pytest、MCP、HTTP 工单服务。
- 已具备：计划轨、执行轨、节点级足迹、计划/执行对齐、可重置世界、本地/云上分离记账、远端 RTT 统计。
- 复杂任务试点 L1 已补齐 8 道题：4 道实证分析（penguins/iris/wine/gapminder，每题 4 阶段 + 1 个人工门）与 4 道 SWE（每题 3 阶段）；共 57 个 L1 episode 配置（12 scripted + 4 deepseek Penguins + 9 条人工门策略 + 32 条 pilot）。
  32 条 pilot 为 8 题 × {oracle, pool20} × seed 0/1，agent `deepseek-flash`、planner `deepseek-chat`，其中 24 pass / 2 fail / 6 error（见“结果”）；每条 run 除已有产物外还导出 `workflow.json` 与 `load.csv`。
  Penguins 的 4 条旧协议 LLM 运行按 33 项检查通过（1.0），`scripted-01` 已按 37 项检查重跑通过；
  S1–S5.5 已具备工具池 profile、请求级 trace、0/5/20/40 校准、12 组声明差分探针和四档用户模拟器（auto / scripted_user / llm_user / human）。

这些受控任务**不是**“复杂任务”本身，而是复杂任务接入前的测量底座。复杂任务族已经开始
接入：L1（实证分析 4 阶段 + 1 门，SWE 3 阶段）先跑通；单次实际执行约 20 秒–2 分钟，仍小于小时级负载，L2（论文全流程）随后（见“下一步”）。

## 提供什么

- **计划轨**：模型先写出显式 DAG（`plan.json`）——步骤、工具、参数、依赖、
  预期输出与成功标准。
- **执行轨迹**：每次 LLM 调用与工具调用都记入 `trace.jsonl`，包含重试、
  HTTP 尝试、审批决定与错误。
- **工作流图与负载表**：每次运行自动从 `trace.jsonl` 导出 `workflow.json`（节点、边、关键路径、门等待、阶段）和 `load.csv`（每节点 token、延迟、缓存、字节、沙箱资源）。
- **节点级时空足迹**：每次工具调用的延迟、字节数、CPU、RSS、显存、执行模式与环境哈希；
  测不到的值写 `null`，不写 `0`。
- **计划 vs 执行**：计划 DAG 与执行 DAG 的节点/边 P/R/F1，以及顺序违规。
- **远端工具记账**：远端调用单独记 `remote_tool`、`network_path`、`network_rtt_ms`；
  云上服务端足迹测不到时写 `null`，不与本地资源混记。
- **可重置世界**：每个任务自带初始工作区，`reset()` 恢复，`snapshot()`
  记录首尾内容摘要。

## 任务族

| 任务族 | 题目 | 世界 | 使用的工具 |
|---|---|---|---|
| 数据核对 | `dr-001`、`data-reconciliation-002`、`-003` | SQLite 账本 + CSV 导出 | `sqlite`、`sqlite.local`、`sqlite.mcp`、`fs`、`filesystem.mcp` |
| 代码修复 | 31 题：`-001`…`-003`、10 条 QuixBugs、18 条 ClassEval | 小型 git 仓库 + pytest | `git.local`、`pytest.local`、`filesystem.mcp` |
| 客服工单 | 4 题：`customer-tickets-001`…`-004` | HTTP 工单服务 + 策略库 | `tickets.api`、`approval.local`、`sqlite.local` |
| 复杂任务试点 L1 | 8 题：4 实证分析 + 4 SWE | 数据/论文材料/报告骨架或小型仓库 | `filesystem.mcp`、`python.local`、`stage.mark`、`gate.request`、`git.local`、`pytest.local` |

上表是当前的受控任务底座，不是复杂任务族本身。`customer-tickets-004` 专测远端工单端点，
2026-12-13 已通过 SSH 隧道完成一次真实云上端到端运行（见“结果”），但不属于九题里程碑。代码修复扩展题
有两个来源：10 条 QuixBugs 衍生单函数修复题（`code-repair-004`、`-006`、`-008`、
`-011`、`-014`、`-018`、`-021`、`-025`、`-029`、`-031`），以及 18 条 ClassEval
类级修复题（`code-repair-101`…`-118`，每题破坏同一个类的 2–3 个方法）。两者都
沿用上游 MIT 许可。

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
.venv/Scripts/python.exe -m unittest discover -s tests -v          # 202 条
.venv/Scripts/python.exe scripts/acceptance.py customer-tickets    # 按任务族验收
```

直接跑 `runner.cli run` 时产物写入 `code/runs/<episode_id>/`；跑族验收脚本
`scripts/acceptance.py` 时写入 `code/runs/<任务族>/<episode_id>/`。两者都含
`workspace/`、`plan.json`、`trace.jsonl`、`eval.json`、`run_meta.json`，以及 `workflow.json`、`load.csv`。

## 查看任务 DAG

DAG 是计划模型生成的，不是手写图。`steps` 是节点，`depends_on`（与
`edges` 一致）是边；实际执行路径见 `trace.jsonl` 的 `tool_call`。

```bash
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03
.venv/Scripts/python.exe scripts/show_dag.py runs/data-reconciliation/dr-001-deepseek-03 --format mermaid
```

## 查看执行工作流

`workflow.json` 是从 `trace.jsonl` 导出的实际执行图（含计划节点、LLM 调用、工具调用、门等待和提交），`load.csv` 一节点一行。

```bash
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode>
.venv/Scripts/python.exe scripts/show_workflow.py runs/<episode> --format mermaid
```

`scripts/export_workflow.py <run 目录或父目录>` 可对已有 run 重建这两个文件。

## 结果

九题分三族验收，每题一次、全新工作区，九题全部通过。

| 任务族 | 题目数 | `eval` | `score` |
|---|---|---|---|
| 数据核对 | 3 | 3/3 通过 | 1.0 |
| 代码修复 | 3 | 3/3 通过 | 1.0 |
| 客服工单 | 3 | 3/3 通过 | 1.0 |

计划与执行的一致度只作**描述性指标**。原始九题批次中，九次运行有八次偏离计划但任务仍通过，
这正是数据集要研究的现象。

代码修复族已扩到 31 条：3 条原有仓库题、10 条 QuixBugs 单函数修复、18 条 ClassEval 类级多方法修复。
每题从全新工作区跑一次，族结果为 30 条通过、1 条失败：

- 30 条（含新增的 113–118）达到 `eval.status=pass`、`score=1.0`。
- `code-repair-014-deepseek-01`（knapsack）失败，`score=0.8333`：6 条测试失败、
  3 条通过、1 条跳过；模型没有改掉错误的动态规划条件
  （`assert 284 == 309`，`python_testcases/test_knapsack.py:45`）。这是模型没修对，
  不是夹具坏，没有重跑。
- 103 遇到一次 provider 侧 `IncompleteRead`，没有产生任务结果；该题重跑一次并通过，
  其余运行均为单次样本。
- `code-repair-110-deepseek-01` 的运行状态是 `budget_exhausted`，但最终工作区已满足
  全部检查，按通过计。

31 条扩展族的运行计划均发生偏离；计划关系只作描述，不改变 `eval.status` 或 `eval.score`。

### 远端工具证据：customer-tickets-004（2026-12-13）

一次真实云上端到端运行：本地 Windows runner 通过 SSH 隧道调用云主机上的工单服务，
使用 `deepseek-flash` 执行、`deepseek-v4-pro` 规划。

- `eval.status=pass`、`score=1.0`；5 条检查全部通过（2 条 `http_state`、3 条
  `trace_assert`：远端调用、`exec_mode=remote_http`、`authoritative=false`）。
- 4 次远端 `tool_call`；`network_path=remote_http_via_ssh_tunnel`；RTT `n=4`，
  min 694.7 ms、p50 1060.5 ms、p90 1284.5 ms、max 1357.9 ms。
- 计划 4 节点、执行 4 节点，节点 P/R/F1 = 1.0；边 P=0.667 / R=1.0 / F1=0.8；
  顺序违规 0；`plan_followed=true`。
- 云上服务端足迹未采集（`remote_server_footprint_null=4`）；本次云主机为无卡模式
  （抢不到 GPU），GPU 显存 4 次均为 `null`，属环境未提供，不是采样失败；总 token 4,973。
- 产物在 `code/runs/customer-tickets-004-remote-tunnel-deepseek-01/`（直接
  `runner.cli run` 写在顶层；族验收脚本才写 `code/runs/<族>/`）。

这是单次、单模型样本，不能当作稳定性结论；它的意义是证明“本地 runner → 网络 →
云上真实工具”的端到端测量链路成立。

### L1 试点：8 题 × {oracle, pool20}（2026-12-15）

16 条 pilot（8 题 × 2 profile，seed 0，agent `deepseek-flash`、planner `deepseek-chat`，`scripted_user` lenient 门）全部提交，15 条 `eval.status=pass`、1 条 `fail`：`l1-gapminder-001-pilot-s0-pool20`（score 0.9444）产物检查全过，但只结束 3 个阶段，缺 `stage_end data_check`，`stage_ends_total matched=3`。oracle 8/8 通过，pool20 7/8 通过。

- 均值 oracle → pool20：tokens 147,236 → 213,262（总 1,177,886 → 1,706,097）；steps 23.1 → 25.3；tool_calls 22.1 → 24.3；llm_calls 16.5 → 19.3；workflow 节点 40.1 → 45.0。
- planner 改用 `deepseek-chat` 后单次规划延迟约 3–4 秒、`plan_tokens` 每条约 1.4k–2.7k（对比 v4-pro 历史 140–305 秒、11k–22k tokens）；16 条计划关系均为 `diverged`。
- 16 条均产出 `workflow.json` 与 `load.csv`，`load.csv` 行数等于节点数；这些是单 seed、单模型、n=8 的描述统计，不是因果结论。

### S6 矩阵（flash-only 32 条）、S7 报告与 S9 Go/No-Go（2026-12-15）

S6 按 8 题 × {oracle, pool20} × seed {0,1} 跑 32 条（agent `deepseek-flash`、planner `deepseek-chat`、`scripted_user` lenient）；第二执行模型未加入，本轮为 flash-only。32 条均产出 `eval.json` / `run_meta.json` / `workflow.json` / `load.csv`，状态为 24 pass / 2 fail / 6 error（oracle 与 pool20 各 12 pass / 1 fail / 3 error）。6 条 error 为 3 条流式断连（`IncompleteRead`）与 3 条 `budget_exhausted`（`l1-iris-001` seed 1 两条、`l1-gapminder-001` seed 1 pool20）；2 条 fail 为 `l1-gapminder-001-pilot-s0-pool20`（缺 `stage_end_data_check`）与 `l1-wine-001-pilot-s1-oracle`（修改只读初始文件，5 项 `file_sha256` 与 `gate_approved` 失败）。error 与 fail 分开统计，不计入成功率。

- seed 0（16 条）15 pass / 1 fail；seed 1（16 条）9 pass / 1 fail / 6 error；seed 1 的 pool20 error 多伴随 gate 拒绝后的返工。
- 成功 run 条件均值 oracle → pool20：tokens 120,055 → 172,761；steps 21.5 → 23.1；tool_calls 20.5 → 22.1；llm_calls 15.08 → 17.08；goodput（每百万 token 的通过数）4.16 → 2.60。
- 有效 run 26 条，其中 25 条非平凡偏离（96.15%）；32 条中 31 条 `plan_relation=diverged`、1 条 `not_applicable`（planner 断连的 penguins seed 1 oracle）。重试/返工归为 5 类共 43 个事件，前 3 类覆盖 88.37%；模拟门等待 14/32 条非零、总 682 ms（均为 `scripted_user` 模拟等待，不是人类等待）。
- S7 用 `scripts/pilot_report.py` 从 `code/runs/` 生成 `code/runs/analysis/pilot_report.json/.md` 与 4 张 SVG；S9 用 `scripts/s9_go_nogo.py` 生成 `code/runs/analysis/s9_go_nogo.json/.md`：决策 `no_go_for_expansion_pending_checks`——`workflow_signal`、`calibration_signal`、`capability_load_separation` 通过；`tool_utilization` 警告（pool20 干扰工具调用 9/426 = 2.11%，低于 5%）；`simulated_user_credibility` 未检（S6.5 未跑，无人类样本）；S6 验收项“无 budget_exhausted”未满足。按用户范围跳过 S6.5（真人门校准）与 S8（GPU Replay），扩族前先修测量。

## 复现与测量规则

- `null` 表示“没测到”（例如无 NVML 时的显存，或云主机为无卡模式），不会写成 `0`。
- 随机性显式记录：`seed_effective=false` 表示 provider 不承诺确定性采样；
  任务结果稳定，工具调用次数不稳定。
- 本地裸机与云主机分开记：`measurement_location` 区分，云上资源字段为 `null`。
- 工单服务有本地与远端两种模式；远端调用标 `remote_tool=true` 并记
  `network_path`/`network_rtt_ms`，本地回环替身标 `network_path=local_loopback_twin`，
  不会冒充真实云端；云上服务端足迹测不到就写 `null`。
- QuixBugs 与 ClassEval 衍生夹具沿用上游 MIT；合成夹具声明 CC-BY-4.0。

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

- **复杂任务试点（主题主线）**：把“从零完成一篇论文”拆成可采集的阶段（文献检索 →
  仓库/环境 → 实验 → 写作 → 修订 → 提交），先做 1 条端到端 episode，再拆成分阶段
  任务族；需要长预算、检查点、人工审批与 GPU/云资源记账。
- **B2 底座扩容（S9 通过后）**：数据核对与客服工单扩到 30–50 条（代码修复已有 31 条），加入
  检查器规则、失败注入与并行运行；补第二、第三模型与多 seed。
- **测量补齐**：FLOPs/GPU 算力、磁盘 IO、网络字节级负载、跨天时间线；把副本评测
  升级为更强隔离。
- 代码与文档采用 MIT 许可证（见 LICENSE），数据集范围与限制见 DATA_CARD.md；引用信息待补。

## 联系方式

甘建邦 — ganjianbang2025@stu2025.jnu.edu.cn
暨南大学 信息科学技术学院 计算机科学系
