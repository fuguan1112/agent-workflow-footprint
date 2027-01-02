# 数据卡：智能体复杂任务工作流与时空负载数据集（Dataset Release v1.0）

## 1. 基本信息

- **名称**：Agent Complex-Task Workflow & Spatiotemporal Load Dataset（智能体复杂任务工作流与时空负载数据集）
- **版本**：**Release v1.0**（2027-01-01 补强刷新）
- **维护人**：甘建邦（Gan Jianbang），暨南大学计算机科学系
- **联系方式**：ganjianbang2025@stu2025.jnu.edu.cn
- **代码仓库**：见 [README.md](README.md) / [README.zh-CN.md](README.zh-CN.md)
- **许可**：运行器代码与文档为 **MIT**（见 [LICENSE](LICENSE)）；合成任务夹具为 **CC-BY-4.0**；QuixBugs 与 ClassEval 衍生物保留上游 **MIT**（详见第 6 节）

---

## 2. 发布包结构与精确规模（`code/runs/release_v1/`）

原始运行目录位于 `code/runs/`（默认不纳入 Git）；对外标准发布包由 `code/scripts/export_release_bundle.py` 一键导出至 `code/runs/release_v1/`，全部经过脱敏与 SHA-256 校验（**314 个规范 Episode**，已剔除 `_` 临时目录、`scripted` 冒烟及因欠费中断的过渡测试 `qwen36flash`），并**同步双写 JSONL（`61.24 MB`）与 HuggingFace Snappy Parquet（`3.79 MB`，8/8 子集全覆盖，附带 `release_v1/README.md` HF Dataset Card）**：

| 导出文件（同时提供 `.jsonl` 与 `.parquet`） | 行数 | 内容说明 |
| --- | ---: | --- |
| `tables/episodes.jsonl` | **314** | 每个 Episode 一行：队列、任务、模型、工具档位、状态/得分、错误类、Token 拆分、计划偏离指标、双层返工数、门等待与缓存命中率 |
| `tables/workflows.jsonl` | **314** | 工作流 DAG 摘要与 `derived` 特征（含关键路径、阶段区间与双层返工详情；冻结 L0 目录按内存只读回算补全） |
| `tables/requests.jsonl` | **5,008** | 每次 `llm_call` 一行（已剔除 `messages` 原文，保留 Token/缓存/TTFT/Decode/TPOT/引擎 KV 峰值/Schema 估算与 `rate_limit_wait_ms`） |
| `tables/tools.jsonl` | **6,918** | 每次 `tool_call` 一行（含 `tool_role`、`mock` 标记、`active_ms`、`wait_ms` 与进程/GPU 资源） |
| `tables/stages.jsonl` | **1,106** | `stage.mark` 阶段起止区间与耗时 |
| `tables/engine_metrics.jsonl` | **92,870** | 56 条本地 GPU 运行的 150 ms 级 vLLM `/metrics` 物理采样流（与 `episode_id` 关联） |
| `interop/otel_genai_spans.jsonl` | **5,008** | OpenTelemetry `gen_ai.*` 规范 Span（兼容可观测生态） |
| `interop/aiperf_replay_traces.jsonl` | **5,008** | AIPerf / Mooncake 风格推理回放迹（含 `input_length` / `output_length` / `cached_tokens` / `gate_wait_ms`） |
| `release_manifest.json` / `release_audit.{json,md}` | — | Git commit、队列分布、各文件 SHA-256 与脱敏/许可审计报告 |

---

## 3. 任务套件与模型覆盖

### 3.1 正式任务套件（54 道正式任务 + 1 道 `fs-001` 冒烟题）

| 层级 | 任务族 | 题数 | 领域、工具与合同特点 |
| --- | --- | ---: | --- |
| **L0 受控底座** | `data-reconciliation`、`code-repair`、`customer-tickets` | 38 | SQLite+CSV（3）、QuixBugs/ClassEval git+pytest（31）、HTTP 工单+SSH 隧道（4） |
| **L1 试点（Guided）** | 实证分析 + SWE | 8 | 4 道实证分析（`penguins`/`iris`/`wine`/`gapminder`，4 阶段+1 门）+ 4 道 SWE（`l1-swe-001..004`，3 阶段） |
| **L1 审计（Blind）** | 去提示泄露对照 | 4 | `l1-*-001-blind`：清除提示与 README 泄露线索（残留 `0` 处）并启用隐藏判分器 |
| **L2 异构长程** | 跨领域长程任务 | 4 | `l2-sciml-001`（`ml.train`+`llm_user`，无 token 硬上限）、`l2-swe-multi-001`、`l2-service-net-001`（`service.http`+503 故障注入）、`l2-ops-cycle-001`（`sim.eval` 有环调优） |

### 3.2 模型与实验队列覆盖（314 个规范 Episode）

- **三大家族云端 API**：`DeepSeek`（`deepseek-flash` / `DeepSeek-V4-Pro` / `deepseek-chat` 规划器）、`Qwen`（阿里云百炼 `qwen3.5-flash`）、`Kimi`（Moonshot `kimi-k3.2-flash`）。
- **本地开源推理引擎实测（AutoDL `RTX 4090 D 24GB` & `RTX 6000D 84GB` + vLLM `0.11.0`）**：`Qwen2.5-7B-Instruct`（L1 16 条）、`Qwen2.5-14B-Instruct-AWQ`（L1 16 条 + L2 8 条）与 **`Qwen3-30B-A3B-Instruct-2507` BF16**（L1 16 条，**9/16 pass / 有效通过率 81.82%**，实现端到端高通过率 + 150 ms `/metrics` 物理遥测闭环），共 **56 条**带 150 ms `/metrics` 侧车的物理遥测运行（92,870 条样本）；另有 3 模式真实并发 vLLM HITL-KV 压测（`No-Cache` vs `HBM-LRU (APC)` vs `CPU-KV-Offload`，C=1..16）。
- **核心对照队列**：L0（38）、L1 七臂跨家族（112）、L1 三家族 Blind vs. Guided（24）、L1 三家族双 Seed 嵌套工具池 `pool20`/`pool40`（96，含对应 `oracle` 共 144 条）、S6.5 真人审批门校准（12 条 / 23 次真人决策）、L2 四臂长程任务（32）。

---

## 4. 采集口径与脱敏审计

- **双轨计划对齐**：独立 `Planner`（或首步 `Plan`）产出 `plan.json`，与实际 `tool_call` 执行图对齐，输出 `plan_relation`（`aligned`/`diverged`）、`plan_coverage`、`order_violations`、`depth_ratio` 与 `first_divergence_node`（只描述，不参与判分）。
- **双层返工分类**：区分**执行层**内生试错（`tool_error` / `repeated_validation` / `repeated_execution` / `repeated_read` 等）与**交互层**外部打回（`gate_rejection` / `gate_edit`）。
- **限流与延迟解耦**：遇到 HTTP 429 时按 `Retry-After` 或指数退避单独等待，等待时间记入 `rate_limit_wait_ms` 与 `rate_limit_retries`，**不计入**模型 `ttft_ms` 与 `latency_ms`。
- **脱敏与许可审计结果**（`release_audit.json`）：密钥泄露 **`0`**、宿主机路径泄露 **`0`**（已将本机及云主机绝对路径替换为 `<HOST_PATH>`）、个人邮箱 PII **`0`**、54 道正式任务均声明 `license` 与 `source`（缺失 **`0`**）。

---

## 5. 已知局限与有效性威胁（Limitations & Threats to Validity）

1. **开源强模型物理遥测与高通过率闭环已补齐（L1）**：此前 40 条带 vLLM `/metrics` 的运行均为 `0%` 通过率的 `Qwen2.5-7B / 14B-AWQ`；现已在 AutoDL `RTX 6000D 84GB` 补齐 `Qwen3-30B-A3B-Instruct-2507` BF16 16 条 L1 实测（**9/16 pass，有效通过率 81.82%，237/237 请求对齐，7,773 条物理样本**）。不过高通过率云端 API 家族仍受黑盒限制无法抓取服务端 KV 队列指标，L2 本地强模型物理闭环亦有待后续扩展。
2. **模型家族覆盖范围**：三套云端强模型家族（`DeepSeek`、`Qwen`、`Kimi`）均为国内实验室模型，暂未纳入海外闭源家族（如 `GPT-4.1` / `Claude` / `Gemini`），跨生态外推需结合后续扩展验证。
3. **HITL / KV 保留实证（分析模型 + 真实并发 vLLM 压测双轨）**：[engine_load_coupling.md](code/runs/analysis/engine_load_coupling.md) 第 2 节保留了基于 RTX 4090 容量（`123,776` tokens）与 `15s/25s/45s` 活跃窗口假设的解析模型；同时第 2.2 节已补充 `Qwen3-30B-A3B-Instruct-2507`（受限 HBM 容量 `116,976` tokens、`8.0 s` 门等待）上的真实并发 vLLM（`C=1..16`）对比实验，实测 `C=16` 时 `CPU-KV-Offload` 相比 `HBM-LRU` 将恢复 TTFT 均值从 `3,475.3 ms` 降至 `1,256.0 ms`（前缀命中率由 `0.3%` 保持在 `99.7%`）。
4. **二元计划偏离率接近饱和**：全库 `99.33%（298/300）` 的运行触发二元 `diverged`，因此分析时应以连续严重度指标（`depth_ratio`、`plan_coverage`、`order_violations` 与两层返工数）为主判别维度。
5. **跨家族 API 推理/温度差异与缓存上报缺失**：`kimi-k3.2-flash` 接口强制 `temperature=1.0`；`qwen3.5-flash` 规划器关闭思考而执行器带 `thinking_budget=8192`，且 DashScope 该端点未在 `usage` 中返回 `cached_tokens`（报表记为 `null`，不作 `0%` 处理）。
6. **样本量与执行环境边界**：正式任务共 54 道（其中 L2 冻结为 4 道、S6.5 真人门为 12 条 / 23 次决策且由两名校准员 `H1`/`H2` 完成；工具池扩展已补齐三家族 `seed=0, 1` 共 144 条双 Seed 校验）；`python.local` 在宿主机子进程（而非容器强隔离沙箱）执行。

---

## 6. 许可与一键复现

- **许可边界**：代码与文档采用 MIT（[LICENSE](LICENSE)）；自研任务夹具采用 `CC-BY-4.0`；QuixBugs / ClassEval 衍生夹具保留上游 MIT 许可。工单/服务/仿真数据全部为合成数据，不含真实用户隐私或生产凭据。
- **一键复现与导出（在 `code/` 目录下执行）**：

```powershell
# 1) 全量单元测试（300+ passed）
.\.venv\Scripts\python.exe -m pytest tests -q

# 2) 一键重算全部 M3-A / M3-B 分析报告与 SVG 图表（17 份产物）
.\.venv\Scripts\python.exe scripts\reproduce_all_reports.py

# 3) 导出 Dataset Release v1.0 数据包并执行脱敏/许可审计
.\.venv\Scripts\python.exe scripts\export_release_bundle.py
```
