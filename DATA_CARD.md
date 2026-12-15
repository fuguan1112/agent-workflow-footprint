# 数据卡：智能体复杂任务工作流与时空负载数据集

## 1. 基本信息

- **名称**：Agent Complex-Task Workflow & Spatiotemporal Load Dataset（智能体复杂任务工作流与时空负载数据集）
- **版本**：B1/B2 过渡版（2026-12）
- **维护人**：甘建邦（Gan Jianbang），暨南大学计算机科学系
- **联系方式**：ganjianbang2025@stu2025.jnu.edu.cn
- **代码仓库**：见 README 中的仓库地址
- **许可**：代码与文档为 MIT；合成任务夹具为 CC-BY-4.0；QuixBugs/ClassEval 衍生物保留上游 MIT（详见第 6 节）

## 2. 数据集内容

本数据集记录智能体在受控任务中的**计划轨**、**执行轨**、**判分结果**与**节点级时空足迹**。每次运行产出：

| 文件 | 内容 |
|---|---|
| `plan.json` | planner 输出的 DAG（步骤节点与依赖边） |
| `trace.jsonl` | 追加式事件日志：episode_start、plan、llm_call、tool_call、http_attempt、submit、eval |
| `eval.json` | 逐条 success_check 的结果、分数与通过状态 |
| `run_meta.json` | 主机、预算、token（plan/exec 拆分）、工具版本、workspace 摘要、network RTT 统计、git_commit 来源 |
| `workflow.json` | 从 trace 导出的执行工作流图：节点、边、关键路径、阶段区间、门等待与 summary |
| `load.csv` | 一节点一行的负载表（token、延迟、缓存、字节、沙箱资源等） |
| `workspace/` | 该 episode 的最终世界状态（含任务产物） |

运行产物位于 `code/runs/`，默认不纳入 Git；仓库只分发运行器、任务合同、初始状态、episode 配置和测试。

当前版本的核心价值是**采集与测量链路**：计划、执行、判分、工作流图、负载表、足迹、远端调用都能被复现和审计。38 条受控任务不是复杂任务本身；L1 复杂任务试点 8 道题（4 道实证分析 + 4 道 SWE）已补齐并完成 32 条 pilot（8 题 × {oracle,pool20} × seed 0/1，2026-12-15；24 pass / 2 fail / 6 error），L2 论文全流程仍待接入，见 README 的 Roadmap。

## 3. 任务族与规模

当前正式任务 38 条（另 1 条 `fs-001` 冒烟）、episode 105 条（48 条基础 + 57 条 L1：12 scripted + 4 deepseek Penguins + 9 条门策略 + 32 条 pilot）、基础任务 canonical `eval.json` 40 份（38 条正式任务各 1 份，`fs-001` 冒烟 2 份）：

| 任务族 | 数量 | 说明 |
|---|---:|---|
| code-repair | 31 | 代码修复；含 QuixBugs 与 ClassEval 衍生的夹具 |
| customer-tickets | 4 | 客服工单；001–003 已跑，004 已于 2026-12-13 完成一次真实云上端到端运行（SSH 隧道，非本地回环） |
| data-reconciliation | 3 | 数据核对；SQLite/文件状态比对 |
| fs-001 | 1 | 文件系统冒烟，仅用于链路验证，不计入正式规模 |
| complex-task (L1 试点) | 8 | 4 道实证分析（penguins/iris/wine/gapminder；4 阶段 + 1 门）+ 4 道 SWE（ClassEval 修复；3 阶段）。2026-12-15 的 32 条 pilot（8 题 × oracle/pool20 × seed 0/1，flash-only）24 pass / 2 fail / 6 error；Penguins 另有 scripted 三 profile、4 条旧 LLM 与 9 条门策略运行 |

每条任务包含 `task.json`（提示、工具白名单、预算、success_check、初始状态）、`initial/` 初始世界，以及 `episodes/` 中一条或多条运行配置。success_check 由 9 类程序化检查器组合而成：file_exists、file_equals、json_equals、contains、sql_assert、http_state、trace_assert、pytest、python。

38 条正式任务为分钟级受控任务；L1 试点单次实际执行约 20 秒–2 分钟（实证分析 4 阶段 + 1 门，SWE 3 阶段），尚未形成小时级负载。跨天且失败需重试的 L2 论文全流程尚未纳入。

## 4. 采集与测量口径

- **计划**：需要计划轨的任务在第一次工具调用前输出 `Plan(steps)`，落盘为 `plan.json`；alignment 将计划 DAG 与实际 tool_call 序列对齐，输出节点/边 P/R/F1、顺序冲突、计划覆盖率与首次偏离点。对齐只描述，不参与判分。
- **执行**：每次工具调用记录 `latency_ms`、`bytes_in/out`、`cpu_pct`、`rss_mb`、`gpu_mem_mb`、`exec_mode`、`measurement_location`、`env_hash`；测不到的值写 `null`，不写 0。
- **工作流与负载导出**：`workflow.json`（schema `workflow.v1`）从 `trace.jsonl` 合成节点/边、关键路径、阶段区间和门等待；gate.request 工具节点的 `active_ms` 扣除门等待，门等待单独成节点以免关键路径双算；`load.csv` 输出 39 列、一节点一行。
- **资源**：CPU/RSS 为进程级采样；GPU 显存优先取进程值，NVML 不可用时为 `null`。目前未采集 FLOPs、磁盘 IO 与网络字节级负载。
- **远端工具**：`remote_base_url` 的调用记 `remote_tool=true`、`network_path`、`network_rtt_ms`（来自 `http_attempt`，只统计 remote_tool 调用）；服务端足迹未采集时记 `remote_server_footprint_null`，不把本地资源数字冒充服务端数字。本地回环孪生标 `network_path=local_loopback_twin`，不计作真实云。
- **时空口径**：时间侧记录节点延迟、阶段、重试与等待；空间侧区分 `measurement_location`（local_baremetal / cloud_vm）、`exec_mode`（local / remote_http / mcp）与网络路径。跨天时间线和字节级网络负载仍待补。
- **模型与口径**：已跑数据主要来自 DeepSeek 系列；L1 pilot 执行模型为 `deepseek-flash`，planner 默认 `deepseek-chat`（2026-12-15 起，单次规划延迟约 3–4 秒）；只统计 token，历史美元成本字段仅归档。seed 仅作为采样提示，`seed_effective=false` 表示 provider 不承诺可复现。
- **重复**：多数基础任务只跑一次；L1 pilot 已有 2 seed × 2 profile（单执行模型），跨执行模型与 pass@k 尚在计划中。

## 5. 已知局限

1. **复杂任务覆盖**：38 条正式任务都是受控短程题；L1 试点有 8 道题、32 条 pilot（2 seed、单执行模型），L2 论文全流程尚未纳入。目标场景的工作流与时空负载仍不足以支撑普适结论。
2. **规模**：38 条正式任务、3 个任务族，低于 120–200 条、8 族的目标。
3. **模型覆盖**：仅 DeepSeek 系列有完整运行；L1 pilot 只用了 `deepseek-flash` 执行（flash-only），第二、第三执行模型未完成；seed 仅 0/1 两个。
4. **重复性**：缺少 pass@k 与自动化的重复运行一致性证据。
5. **远端证据**：customer-tickets-004 已于 2026-12-13 完成一次真实云上端到端运行（score=1.0，4 次 remote tool_call，RTT p50≈1060 ms），但仍是单次、单模型样本；服务端 CPU/GPU 足迹未采集（本次云主机为无卡模式，GPU 为 null 属环境原因），不能据此报稳定性。
6. **资源完整度**：GPU 显存采样依赖 NVML；本次 004 云主机为无卡模式（抢不到显卡），GPU 字段为 null 属环境未提供，不是采样器失败；有卡后需补真实 GPU 足迹。FLOPs、磁盘 IO、网络负载未纳入。
7. **计划偏离**：多数运行呈 diverged（L1 32 条 pilot 中 31 条 diverged、1 条 not_applicable），当前只有归因与工作流形状描述，尚无因果结论；门等待在 `scripted_user` 下是模拟等待，不是人类等待。
8. **评测隔离**：检查器在 workspace 副本上运行，但仍是同机同用户子进程，不是强安全沙箱。

## 6. 许可与来源

- **代码与文档**：MIT，见 `LICENSE`。
- **合成任务夹具**：CC-BY-4.0。
- **QuixBugs 与 ClassEval 衍生物**：保留上游 MIT 许可证；再分发时请同时保留上游版权与许可声明。
- **第三方服务**：工单服务为本仓库内的合成实现；不包含真实客户数据、个人数据、密钥或生产凭据。

## 7. 维护

- 任务新增或修改后，运行 `code/scripts/audit_acceptance.py` 与全量 unittest。
- 计划对齐报表：`code/scripts/report_plan_alignment.py`。
- 检查器抽测：`code/scripts/checker_spotcheck.py`。
- 工作流查看与重建：`code/scripts/show_workflow.py`、`code/scripts/export_workflow.py`。
- 旧运行目录不进入版本库；需要对外发布运行样本时，应单独打包并标注来源 commit 与生成时间。
