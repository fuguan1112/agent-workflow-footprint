# code/：运行器与受控任务底座

本目录是数据集的采集与运行框架。它从 A 阶段的“一个任务、一个工具、一个模型”起步，当前覆盖
38 条 L0 正式任务、3 个任务族，以及本地文件、SQLite、Git、pytest、MCP、HTTP 工单、本地 Python、
网络读取、阶段标记、人工门等工具形态；计划轨、执行轨、判分与节点级足迹都已跑通。复杂任务试点
（论文全流程）的任务与 campaign 会逐步加进来，路线见根目录 Roadmap。

## 为什么在本机跑

- 要记录**本地权威的** CPU / RSS / GPU / 延迟，必须在真实硬件上测；云主机是虚拟机，数字不可比。
- 底座早期只用本地文件工具，不需要 GPU；有 5060Ti 的 Windows 本机正合适。
- 以后 AutoDL 只当“工具机/远程服务载体”，trace 里用 `measurement_location=cloud_vm`、资源字段 `null`，不混进本地数据。

## 环境

- Windows 11，Python 3.12（仓库内已建好 `code/.venv`）。
- 依赖：`psutil`、`nvidia-ml-py`、`PyYAML`（核心逻辑只用标准库；缺依赖也能跑，资源字段记 `null`）。
- 编辑器：VS Code，打开 **`code` 文件夹**（不是仓库根），选择解释器
  `code/.venv/Scripts/python.exe`；`.vscode/settings.json` 已配好。

从零重建环境：

```powershell
cd code
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 配置模型

```powershell
copy .env.example .env
# 编辑 .env，填 DEEPSEEK_API_KEY
```

`.env` 已被 git 忽略。模型以 episode yaml 的 `agent.model` 为准（这样每次实验的模型可复现）；
`.env` 里的 `DEEPSEEK_MODEL` 只在 yaml 没写 `model` 时兜底。当前 `fs-001-deepseek.yaml` 用 `deepseek-flash`。

## 跑

先跑脚本化 episode（不需要 API key，用于验证合同与工具）：

```powershell
cd code
.venv\Scripts\python.exe -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

再跑 DeepSeek（需要 `.env`）：

```powershell
.venv\Scripts\python.exe -m runner.cli run --episode episodes/fs-001-deepseek.yaml --force
```

测试：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试要在 `code/` 下跑：用例会用相对路径的 `tests/_tmp_*` 目录，换目录会找不到脚本。

`code-repair-004`…`-031` 中保留了 10 条 QuixBugs 衍生单函数修复题（004、006、008、
011、014、018、021、025、029、031）；另有 18 条 ClassEval（ICSE 2024）类级修复题
`code-repair-101`…`-118`，每题破坏同一个类的 2–3 个方法。两类初始仓库都带 `.git`，
测试当前失败，修复后通过，并沿用上游 MIT 许可。

双机口径：`RUNNER_HOST_ID`（默认 `win-local`）和 `RUNNER_MEASUREMENT_LOCATION`（默认 `local_baremetal`）可覆盖
episode 的 `host` 配置；在 AutoDL 上跑时设成 `cloud_vm`，资源字段记 `null`，不要和本地数据混在一起。
`llm_call` 按逻辑请求计：429/5xx 的 HTTP 重试不单独记一条，重试耗时算在该请求的 `latency_ms` 里。

## 预算与工具白名单

- 工具白名单来自 `task.json` 的 `tools`；`episode.tools` 只做一致性检查，不再被忽略。
  `ToolRuntime` 会拒绝白名单外的工具，agent 也只看到白名单内的 schema。
- `limits.max_usd` 需要 episode 里的 `pricing` 才能折算：
  ```json
  "pricing": {"input_per_1m": 0.28, "output_per_1m": 0.42}
  ```
  这是按 DeepSeek 公开价填的示例，价格变了改这里。没有 `pricing` 时写
  `budget_unenforced` 事件、`run_meta.cost_usd=null`，不会假装已经控住美元预算。
- `max_steps` / `max_tool_calls` / `max_tokens` / `max_usd` 任一耗尽都会写
  `budget_exhausted`（带 `reason`），不会静默结束。
- `task.json` 的 `budget` 是上限，`episode.limits` 只能收紧：同键取较小值，`0`/`null`
  视为“未配置”，实际生效值与来源记在 `run_meta.limits` / `run_meta.limits_sources`。
- 工具调用前按 manifest 的 `input_schema` 校验必填字段、类型与枚举；不合格的调用返回
  `status=error`，不会执行。工具报错会以 `tool_error` 观察回灌给 agent，运行继续
  （仍受 `max_steps` / `max_tool_calls` 约束），不再直接结束 episode。

## 执行、阶段与人工门

复杂任务要真的跑代码、分阶段、等人拍板，所以工具集在 L0 的 fs / git / pytest / sqlite 之外补了四个：

- `python.local`：在 workspace 内跑 `.py` 文件或 `-c` 代码，cwd=workspace，用当前
  `sys.executable` 和已装依赖；`timeout_s` 默认 120、上限 3600。**它是本地子进程，不是安全
  沙箱**，只能用于受信任务，不能拿它隔离不可信代码。
- `http.fetch`：只读 GET；可选 `allowed_hosts`；`max_bytes` 默认 2MB、上限 10MB；
  trace 记 `network_path=internet`、`network_rtt_ms`。
- `stage.mark`：`op=start|end` + `stage`，同一 stage 名 start/end 配对；trace 写
  `stage_start` / `stage_end`，带 `stage_duration_ms`。
- `gate.request`：真实等待人工门。运行中由操作者写 `workspace/gates/<gate_id>.json`
  （`{"decision":"approve|reject|edit", ...}`），`timeout_s` 内没等到就返回 `pending`；
  trace 写 `human_gate_open` / `human_gate_decision`。

`eval.json` / `run_meta.json` 的 `stage_summary` 汇总 stage 数、starts/ends、未闭合 stage、
总时长和逐 stage 明细。人工门的 `gate_wait_ms` 单独记；工具 `latency_ms` 也包含这段等待，
分析时用 `gate_wait_ms` 区分“等人”和“工具本身慢”。

## 复杂任务试点 L1：`l1-penguins-001`

任务：复现 Gorman et al. (2014) 的 Palmer Penguins 描述性形态测量，输出
`analysis/results.json`、`figures/body_mass_by_species_sex.svg` 和六节
`report/report.md`。任务合同固定 4 个阶段（`data_check` / `analysis` / `figure` / `report`）
和 1 个人工门（`pi_review`），共 33 项检查。

```powershell
# 不需要 API key：验证任务合同、阶段、人工门和判分链路
.venv\Scripts\python.exe -m runner.cli run --episode episodes/l1-penguins-001-scripted.yaml --force

# 真实模型：另开一个终端，在 gate 打开后批准
.venv\Scripts\python.exe -m runner.cli run --episode episodes/l1-penguins-001-deepseek-04.yaml --force
.venv\Scripts\python.exe scripts\approve_gate.py runs\l1-penguins-001-deepseek-04 ^
    --gate-id pi_review --decision approve --by <operator> --note "checked"
```

2026-12-13 的预算阶梯（同一任务、`deepseek-flash`、`deepseek-v4-pro` 计划轨）：

- 200k token：`budget_exhausted`，score 0.5294，只完成 results。
- 500k token：`budget_exhausted`，score 0.7619，results + SVG 完成，report 未开始。
- 800k token + `agent.max_tokens=8192`：`submitted`，score 1.0，35 步 / 34 次工具 /
  26 次 LLM / 355,516 token / $0.1104；4 个 stage 全闭合，人工门等待 70.0 秒。
- 同一预算、seed=1：`submitted`，score 1.0，30 步 / 29 次工具 / 21 次 LLM /
  272,639 token / $0.0821；4 个 stage 全闭合，人工门等待 24.1 秒；只剩 1 次
  `python.local` 漏 `op` 的 policy 错误，UTF-8 错误未再出现。

两个 seed 都通过，但 token 相差约 30%（355,516 vs 272,639），执行节点 34 vs 29，
计划边 F1 0.0588 vs 0.0；同一任务内的轨迹方差已经可见，不能把单次运行当成稳定值。

这次运行也暴露了两个可测的失败模式：模型写超大脚本时，单次 completion 的 2048 token
上限会把 tool call 参数截断成 `{"_raw": ...}`；以及 MCP stdio 在 Windows 默认代码页下
遇到 `−`（U+2212）会报 `UnicodeEncodeError`。前者用 `agent.max_tokens=8192` 缓解，
后者已在 `McpToolAdapter` / `mcp_servers/common.py` 固定为 UTF-8，并加了回归测试。

## 路径、状态与复现

- `episode_id` 只接受普通名字：含 `/`、`\`、`..`、Windows 保留名（`CON`/`NUL`/`COM1` 等）会直接报错，不会拼出 `runs/` 之外的目录。
- `ToolRuntime.reset()` 从任务初始状态恢复 workspace；`snapshot()` 返回文件数 + 内容摘要（path+size 的 sha256），`run_meta.workspace_start/end` 各记一次。
- 评测在 workspace 的临时副本上执行：`pytest`/`python` 检查器以副本为 cwd，原 workspace 不参与执行；跑完删除副本，并校验原 workspace 指纹未变（`eval.json` 的 `sandboxed` / `workspace_unchanged`）。
- `permissions` 可收窄工具操作（例如 `{"fs": {"ops": ["list", "read"]}}`），`side_effect=read` 的工具永远不能写；`require_approval` 的操作需要构造 `ToolRuntime(..., approver=...)`，默认拒绝。
- `run_meta` 记 `seed`/`seed_sent`/`seed_effective`、`task_hash`、`episode_hash`、`model`、`model_version`、`request_ids`、`tool_versions`、`pricing`、`llm_calls`、`workspace_start/end`、`network_rtt_ms`/`network_rtt_stats`、`git_commit`/`git_commit_source`。`seed` 只作为采样提示发给 provider，`seed_effective=false` 表示不承诺可复现；`model_version` 取响应的 `system_fingerprint` 或 `model`，provider 没给时为 `null`，不猜。
- 资源采样是进程级：`cpu_pct` 是“进程 CPU 时间增量 / wall time”（单核百分比，可能 >100）；`rss_mb` 是进程 RSS；`gpu_mem_mb` 优先取进程显存，NVML 不可用时为 `null`，`resource_scope.gpu_mem` 写 `process/device/unavailable`。

## 产物

直接 `runner.cli run` 写到 `code/runs/<episode_id>/`；`scripts/acceptance.py` 按族写到 `code/runs/<family>/<episode_id>/`（`family` 为 `code-repair` / `customer-tickets` / `data-reconciliation`）。两类目录都已 git 忽略：

```text
runs/fs-001-scripted-01/
  workspace/        # 该 episode 的隔离世界：data/、out/
  plan.json         # 计划轨（plan_track=true 的任务必填）
  trace.jsonl       # 唯一事实源：episode_start / plan / llm_call / tool_call / stage_* / human_gate_* / submit / eval
  eval.json         # 判分结果 + stage_summary
  run_meta.json     # host_id/host_role/env_hash/tools/limits/token/cost/pricing/llm_calls/network_rtt/git_commit/stage_summary/error
```

`trace.jsonl` 的 `tool_call` 节点带：`latency_ms`、`bytes_in/out`、`cpu_pct`、`rss_mb`、
`gpu_mem_mb`、`exec_mode`、`measurement_location`、`env_hash`。测不到的值是 `null`，不是 `0`。

远端工具的 `tool_call` 额外带 `remote_tool`、`network_path`、`network_rtt_ms`；服务端足迹未采集时
`remote_server_footprint_null`，不与本地资源混算。`stage.mark` / `gate.request` 的 `tool_call`
另带 `stage` / `stage_op` / `gate_id` / `gate_decision` / `gate_wait_ms` / `gate_source`。

`llm_call` 每个真实 provider 请求一条（plan、每批 `tool_calls`、submit），带 `request_id`、
`model`、`model_version`、`usage`、`latency_ms`；`cost_usd` 是本次调用的增量，
`cost_usd_cumulative` 是累计。因此 `Σllm_call.usage.total_tokens == run_meta.tokens`、
`round(Σllm_call.cost_usd, 6) == run_meta.cost_usd`，`run_meta.llm_calls` 等于请求数。
预算拦截前的那次请求也会留节点，token/成本不会漏账。

## 查看计划 DAG

`plan.json` 里 `steps` 是节点，`steps[].depends_on` 与 `edges` 是边。用脚本打印：

```powershell
.venv\Scripts\python.exe scripts\show_dag.py runs\<episode>
.venv\Scripts\python.exe scripts\show_dag.py runs\<episode> --format mermaid
```

默认输出节点表（id、工具、深度、动作）与边；`--format mermaid` 可直接粘进 GitHub 的 mermaid 代码块。

## 目录

```text
code/
  runner/           # 编排器 / agent / tools / observe / eval
  tasks/            # 任务合同 + 初始 workspace（L0 三族 38 题 + 复杂任务试点）
  episodes/         # 运行配置（scripted / deepseek）+ 脚本化动作
  tests/            # 冒烟、mocked OpenAI、工具、策略、服务生命周期、远端、阶段/人工门（132 条）
  scripts/          # 按任务族验收、审计、DAG 查看
  .vscode/          # 解释器与编码设置
  requirements.txt
  .env.example
```
