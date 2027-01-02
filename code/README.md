# code/：采集运行器与实验脚本指南

本目录包含数据集的运行框架、54 道正式任务（L0 38 + L1 12 + L2 4）及 1 道 `fs-001` 冒烟题、工具适配器、判分器与 M1/M2 实验分析脚本。

## 1. 环境与测试

推荐在 `code/` 目录下使用 Python 3.12 虚拟环境：

```powershell
cd code
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env   # 填写 DEEPSEEK_API_KEY
```

运行全量回归测试（当前 **304 passed, 71 subtests passed**）：

```powershell
.venv\Scripts\python.exe -m pytest tests -q
```

单条冒烟运行（无需 API key）：

```powershell
.venv\Scripts\python.exe -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

---

## 2. 核心工具与协议口径

- **L0/L1 工具**：`filesystem.mcp` / `fs`、`sqlite.mcp` / `sqlite.local`、`git.local`、`pytest.local`、`tickets.api`、`python.local`、`http.fetch`、`stage.mark`、`gate.request`。
- **L2 新增工具适配器**：`ml.train`（PyTorch 训练闭环）、`service.http`（HTTP 服务 + 故障注入生命周期）、`sim.eval`（参数仿真器，用于 `l2-ops-cycle-001` 环路调优）。
- **人工门与模拟用户**：`gate.request` 支持 `human`、`auto`、`scripted_user` 与 `llm_user`（默认策略 `human_calibrated`，基于 S6.5 的 23 次真人等待样本校准）。只有 `human` 计为真实人类等待。
- **预算与返工**：预算仅以 `max_steps` / `max_tool_calls` / `max_tokens` 约束，超限记 `error_class=budget`、`eval.status=error`。返工拆为执行层（内生试错）与交互层（`gate_rejection`）。
- **双机口径与不可测字段**：`RUNNER_HOST_ID`（默认 `win-local`）与 `RUNNER_MEASUREMENT_LOCATION`（默认 `local_baremetal`）区分本机与云主机（`cloud_vm`）；测不到的资源字段统一记 `null`，不写 `0`。
- **vLLM 引擎侧车**：`runner/vllm_metrics.py` 以 150 ms 间隔轮询 `/metrics` 落盘 `engine_metrics.jsonl`，并在 `OpenAIAgent` / `Planner` 请求后按时间戳对齐 `decode_ms`、`tpot_ms`、`engine_kv_peak_perc` 与 `engine_waiting_max`。

---

## 3. 主要实验脚本（M1 / M2）

```powershell
# 1) L1 跨家族多模型对比（DeepSeek / Qwen3.5-Flash / Kimi-K3.2-Flash / 本地 Qwen7B/14B）
.venv\Scripts\python.exe scripts\run_model_comparison.py --variant qwen35flash --seed 0 --seed 1
.venv\Scripts\python.exe scripts\compare_models.py --v3 --seeds 0 1   # 输出 model_comparison_v3.{md,json} 与 fig6

# 2) L1 去提示泄露审计（单家族 / 跨家族 Blind vs Guided）
.venv\Scripts\python.exe scripts\blind_audit.py --variant qwen35flash --run
.venv\Scripts\python.exe scripts\blind_audit.py --report-all   # 输出 blind_vs_guided_cross_family.{md,json} 与 fig8

# 3) M3-B 离线分析脚本（嵌套工具池 / 偏离全景矩阵 / 引擎负载与 HITL KV 耦合）
.venv\Scripts\python.exe scripts\analyze_tool_pool.py
.venv\Scripts\python.exe scripts\analyze_plan_divergence.py
.venv\Scripts\python.exe scripts\analyze_engine_coupling.py

# 3) L2 异构长程任务运行与报告（DeepSeek API / Qwen14B-AWQ）
.venv\Scripts\python.exe scripts\run_l2_pilot.py --variant deepseek --seeds 0 1 --force
.venv\Scripts\python.exe scripts\run_l2_pilot.py --variant qwen14b --seeds 0 1 --report-only

# 4) M4 一键复现全部 17 份分析产物 & 导出 Dataset Release v1.0
.venv\Scripts\python.exe scripts\reproduce_all_reports.py
.venv\Scripts\python.exe scripts\export_release_bundle.py
```

---

## 4. 实验结果与产物在哪看

`code/runs/` 已由根目录 `.gitignore` 忽略，实验产物保存在本地：

- **汇总报告与图表**（`code/runs/analysis/`）：
  - `model_comparison_v3.md` / `.json`、`fig6_cross_family_invariance_v3.svg`：M3-A 七臂三家族 L1 对比（V4-Pro 16/16、Qwen3.5-Flash 15/16、Kimi-K3.2-Flash 15/16、flash 12/16、Qwen3-30B-A3B 9/16、Qwen7B/14B-AWQ 0/16）与严格跨家族不变量（另含早期 `model_comparison_v2.*` 与 `fig5_*`）。
  - `tool_pool_cross_family.md` / `.json`、`fig7_tool_pool_cross_family.svg`：三家族双 Seed（`seeds=[0, 1]`，144 条）`oracle ⊂ pool20 ⊂ pool40` 声明税 vs 行为漂移。
  - `blind_vs_guided_cross_family.md` / `.json`、`fig8_blind_vs_guided_cross_family.svg`：三家族 Blind vs Guided 审计（另含早期 `blind_vs_guided.*`）。
  - `plan_divergence_report.md` / `.json`、`fig9_plan_divergence_matrix.svg`：覆盖 302 条运行的跨层级 × 跨家族计划偏离矩阵。
  - `engine_load_coupling.md` / `.json`、`fig10_engine_load_coupling.svg`、`fig11_hitl_kv_simulation.svg`、`fig12_hitl_kv_real_vllm.svg`：92,870 条 vLLM 遥测耦合、HITL KV 保留分析模型与真实并发 vLLM 压测对比（`hitl_kv_real_vllm.json`）。
  - `l2_pilot_report.md` / `.json`（DeepSeek **7/8 pass**）、`l2_pilot_report_kimi32flash.md` / `.json`（Kimi **4/8 pass**）、`l2_pilot_report_qwen35flash.md` / `.json`（Qwen3.5-Flash **2/8 pass**）与 `l2_pilot_report_qwen14b.md` / `.json`（Qwen14B-AWQ 0/8 pass，33,701 条引擎样本）。
  - `release_v1/`（M4 发布包）：**314** 个规范 Episode、`5,008` 条请求、`6,918` 条工具、`1,106` 条阶段、`92,870` 条引擎样本、OTel/AIPerf 互操作迹（双写 JSONL `61.24 MB` + HuggingFace Snappy Parquet `3.79 MB` 8/8 子集 + `release_v1/README.md` Dataset Card）及 `release_audit.md`（**PASS**，0 泄露）。
- **单次运行目录**（`code/runs/<run_id>/`）：
  - `plan.json`、`trace.jsonl`、`eval.json`、`run_meta.json`、`workflow.json`、`load.csv`、`requests.json`、`tools.json`、`stages.json`，GPU 运行另含 `engine_metrics.jsonl`。

---

## 5. 目录结构

```text
code/
  runner/      # 编排器、OpenAIAgent/Planner、工具运行时、vllm_metrics 侧车、工作流导出与判分
  tasks/       # 54 道正式任务 + fs-001 冒烟题（task.json 与初始工作区）
  episodes/    # 运行配置 yaml
  tests/       # 单元测试与回归测试（304 passed）
  scripts/     # 验收、DAG/工作流查看、M1/M2 实验批处理与分析脚本
```
