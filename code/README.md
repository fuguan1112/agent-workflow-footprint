# code/：运行器与受控任务底座

本目录是数据集的采集与运行框架。它从 A 阶段的“一个任务、一个工具、一个模型”起步，当前覆盖
38 条 L0 正式任务、3 个任务族，以及本地文件、SQLite、Git、pytest、MCP、HTTP 工单、本地 Python、
网络读取、阶段标记、人工门等工具形态；计划轨、执行轨、判分与节点级足迹都已跑通。复杂任务试点
（论文全流程）的任务与 campaign 会逐步加进来，路线见根目录 Roadmap。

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
- 预算与负载统计只使用 token（不计算美元成本）：`max_steps` / `max_tool_calls` / `max_tokens` 任一耗尽都会写
  `budget_exhausted`（带 `reason`），同时记 `error_class=budget`、`eval.status=error`、
  `score=0`；预算耗尽不计入能力失败或成功率。
- 旧的 `pricing` / `max_usd` 字段仅作历史遗留保留在任务文件里，运行器忽略它们；
  token 从 provider `usage` 累计，含 planner 请求，并拆成 `plan_tokens` / `exec_tokens`。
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
- `gate.request`：人工门，四档 `gate_mode`：
  - `scripted_user`：确定性策略决定 `lenient` / `strict` / `random`（或 episode 内自定义 `gate_policy`），按 `approve_if`（`checks` / `stages`）、`delay_ms`、`reject_prob`、`max_revisions` 执行；决策写入 `workspace/gates/<gate_id>.decision.json`。S6 主矩阵与历史脚本显式使用该模式。
  - `auto`：立即批准，trace 标 `gate_actor=auto`、`gate_simulated=true`。
  - `llm_user`（默认）：用 `gate_llm` 配置的 OpenAI 兼容模型判断，请求/响应落盘 `workspace/gates/<gate_id>.llm.json`（含 `prompt_sha256`、模型、温度、usage）。
  - 门策略 `human_calibrated`（`gate_policy_id: human_calibrated`）：用 S6.5 真人门的 23 个实测等待样本作为 `delay_ms.empirical.samples_ms`，`reject_prob=0.25`（3/12 次首轮真人拒绝），`max_revisions=1`；`llm_user` 的拒绝由该概率驱动并强制模型按 `forced_decision` 输出决定，模型仍阅读产物并写 `note`；`approve_if` 关闭，避免与概率拒绝重复计数。拒绝后真实 Agent 会继续返工并再次请求门，`rework_tokens`/`rework_llm_calls`/`rework_tool_calls` 在 `eval.json`、`run_meta.json` 与 `workflow.json` 中可见。
  - `human`：真实等待操作者写 `workspace/gates/<gate_id>.json`（`{"decision":"approve|reject|edit", ...}`），`timeout_s` 内没等到就返回 `pending`；trace 写 `human_gate_open` / `human_gate_decision`。
    运行器读到决定后会把它归档到 `workspace/gates/decisions/<gate_id>-request-<n>.json`，并按 `gate_id` 递增 `request_index`；同一 run 里模型返工后再次请求同一门时会重新等待新决定，不会复用旧文件。

  `scripted_user` / `llm_user` 的 `gate_simulated=true`，其等待是策略等待，不能写成真实人类等待；只有 `human` 的等待才是人类等待。
  2026-12-17 起，episode 未写 `gate_mode` 时默认 `llm_user`，未写 `tool_profile` 时默认 `pool40`；全部既有 episode（含 L0/L1、历史 scripted/deepseek 基线、S6 与 S6.5）均已显式写出原值，复跑不漂移，新建 episode 才使用新默认。
  用真实模型跑 `llm_user`/`scripted_user` 校准批可生成并运行 `l1-{penguins,iris}-001-gatecal-{llmuser,scripted}-s{7,12,19}-oracle.yaml`（另含补充样本 `l1-iris-001-gatecal-llmuser-s3-oracle.yaml`，共 9 条）：
  ```powershell
  .venv\Scripts\python.exe scripts\run_gate_calibration.py --generate-only   # 重新生成 9 条配置
  .venv\Scripts\python.exe scripts\run_gate_calibration.py --force            # 调真实 deepseek-flash/deepseek-chat，约数分钟（含模拟等待）
  ```
  2026-12-22 已用该批 9 条真实模型校准 run（penguins 4、iris 4 + 补充 1；全部 pass）验证 `human_calibrated` 链路：`llm_user` 5 条真实 Agent run 中 2 条拒绝并触发真实返工，人均 rework 156,008 tokens；`scripted_user` 44 条真实 Agent 基线 9 条拒绝、人均 rework 64,490.61；S9 的 `simulated_user_credibility` 转为 pass（描述性小样本，阈值人为设定）。

`tool_call`、`human_gate_decision`、`eval.json` 与 `run_meta.json` 记录
`gate_mode`/`gate_actor`/`gate_policy_id`/`gate_policy_version`/`gate_simulated`/
`gate_decision`/`gate_wait_ms`/`gate_reject_reason`/`rejection_count`/
`revision_count_after_reject`/`rework_tokens`/`rework_llm_calls`/`rework_tool_calls`，
并汇总 `gate_summary`。

`eval.json` / `run_meta.json` 的 `stage_summary` 汇总 stage 数、starts/ends、未闭合 stage、
总时长和逐 stage 明细。人工门的 `gate_wait_ms` 单独记；工具 `latency_ms` 也包含这段等待，
分析时用 `gate_wait_ms` 区分“等人”和“工具本身慢”。

## S6.5 人工门校准

S6.5 用小样本真实模型 + 真实人工审批，校准模拟用户的拒绝率与返工量；不进入 S6 主矩阵。

状态（2026-12-22 更新）：人工门矩阵 12 条 S6.5 run（10 pass / 1 fail / 1 error；2 条非 pass 是 2026-12-17 在 SHA/预算修复前跑出的 iris 旧 run：iris H1-01 旧 SHA 合同致 fail，按当前合同重评 pass 但历史状态仍 fail；iris H2-01 在 800k 预算耗尽 837,485 tokens，现为 1M 未重跑）。12 条 run 共 23 次人工门决定：13 approve / 4 reject / 6 edit，无超时，平均等待 68.76 s（最大 303.37 s）；`human_gate_log.json` 完整（12 runs/23 gates/23 decisions，拒绝率 0.1739）。4 次 reject 分别触发返工 333,348 / 592,113 / 421,610 / 204,191 tokens（12 条 run 人均 129,271.83）；edit 未计入 rework_tokens 仍是口径限制。此前 `simulated_user_credibility` 因模拟基线拒绝后无返工而 fail；2026-12-22 已修通 `llm_user` 拒绝→真实 Agent 返工链路并把 23 个真人等待样本接入 `human_calibrated` 策略，真实模型校准批 9 条全部 pass，S9 的 `simulated_user_credibility` 转为 pass（描述性小样本）。

```powershell
# 生成 2 题 × 2 位匿名审批者(H1/H2) × 3 次 = 12 条配置（已生成可直接用 --force 重建）
.venv\Scripts\python.exe scripts\prepare_s6_5.py

# 终端 1：先启动审批 watcher，监听该 run 目录（等模型打开人工门后交互审批）
.venv\Scripts\python.exe scripts\watch_human_gate.py runs\l1-penguins-001-s65-H1-01 --approver H1

# 终端 2：运行 episode（真实 deepseek-flash + deepseek-chat，gate_mode=human，oracle 工具集）
.venv\Scripts\python.exe -m runner.cli run --episode episodes\l1-penguins-001-s65-H1-01.yaml --force

# 汇总人工门日志与拒绝/返工统计（写到 runs/analysis/human_gate_log.json）
.venv\Scripts\python.exe scripts\collect_human_gate_log.py
```

`watch_human_gate.py` 会列出待审产物（`analysis/results.json`、`figures/*.svg`、`report/report.md`），
要求输入 `approve` / `reject` / `edit`；`reject` 和 `edit` 必须填写备注（拒绝/修改原因），
并等 trace 确认该决定被消费后才监听下一次请求。`timeout_s` 不够时可用
`scripts/approve_gate.py runs\<episode> --gate-id <gate_id> --decision reject --by H1 --note <原因>` 手工写决定。
每次决定等待超过 600 秒（`gate.request` 的 `timeout_s`）会记为 `pending`，可在 trace 的 `human_gate_open`
看到门已打开但尚未决定。完整操作步骤见不提交仓库的 `notes/S6.5人工门操作指南.md`。

## 复杂任务试点 L1：8 道题

8 道题 = 4 道实证分析（penguins/iris/wine/gapminder）+ 4 道 SWE（l1-swe-001..004）；
每道 4 阶段 + 1 个人工门。S1–S5.5 已补齐工具池 profile、请求级 trace、0/5/20/40 校准、
12 组声明差分探针和四档用户模拟器（`runner/user_simulator.py`）；校准产物在
`runs/_calibration/`，运行脚本为 `scripts/calibrate_tools.py` 与
`scripts/probe_tool_differential.py`。L1 共 69 条 episode（12 scripted + 4 deepseek
Penguins + 9 条人工门策略 + 32 条 8 题×{oracle,pool20}×2 seed pilot + 12 条 S6.5 人工门配置）。以下以 `l1-penguins-001` 为例。

任务：复现 Gorman et al. (2014) 的 Palmer Penguins 描述性形态测量，输出
`analysis/results.json`、`figures/body_mass_by_species_sex.svg` 和六节
`report/report.md`。任务合同固定 4 个阶段（`data_check` / `analysis` / `figure` / `report`）
和 1 个人工门（`pi_review`），当前共 37 项检查（33 项内容/轨迹检查 + 4 项
`file_sha256` 初始文件只读检查）。

```powershell
# 不需要 API key：验证任务合同、阶段、人工门和判分链路
.venv\Scripts\python.exe -m runner.cli run --episode episodes/l1-penguins-001-scripted.yaml --force

# 真实模型：历史基线 episode 显式固定 gate_mode=scripted_user 与 tool_profile=oracle
# 新 episode 未写 gate_mode/tool_profile 时默认 llm_user/pool40；如需真实人工审批，先设 gate_mode: human，再另开终端：
.venv\Scripts\python.exe -m runner.cli run --episode episodes/l1-penguins-001-deepseek-04.yaml --force
.venv\Scripts\python.exe scripts\approve_gate.py runs\l1-penguins-001-deepseek-04 ^
    --gate-id pi_review --decision approve --by <operator> --note "checked"
```

2026-12-14 用 Penguins 的 5 条 episode 各跑一次（当时是 33 项检查）；随后 `scripted-01`
在 S1/S5.5 按 37 项检查重跑通过，4 条 deepseek 旧配置未重跑：

| episode | seed | 生效 limits（steps/tools/tokens） | steps / tools / LLM | tokens | 结果 |
|---|---|---|---|---|---|
| `l1-penguins-001-scripted-01` | 0 | 40/60/1.2M | 17 / 15 / 0 | 0 | pass 1.0 |
| `l1-penguins-001-deepseek-01` | 0 | 80/100/1.2M | 42 / 41 / 36 | 768,843 | pass 1.0 |
| `l1-penguins-001-deepseek-02` | 0 | 50/70/500k | 38 / 37 / 34 | 473,208 | pass 1.0 |
| `l1-penguins-001-deepseek-03` | 0 | 60/80/800k | 32 / 31 / 25 | 261,929 | pass 1.0 |
| `l1-penguins-001-deepseek-04` | 1 | 60/80/800k | 28 / 27 / 19 | 156,110 | pass 1.0 |

四条 LLM run 都通过 33 项检查，但预算和 seed 不一致，不能当成同协议固定矩阵或
seed 方差；它们保留为 2026-12-14 的旧配置产物，不重跑。四条的计划均为
`plan_relation=diverged`。这些旧 run 发生在美元计费口径下，仅作历史 token 记录；
Penguins 当前 episode 已统一为 80/100/1.2M tokens，运行器不再计算或记录美元成本。2026-12-17 起 iris/wine/gapminder 的研究预算从 800k 提高到 1,000,000 tokens（penguins 保持 1.2M、SWE 保持 400k）；S6.5 的 iris 配置与任务合同已同步，旧 run 记录仍保留当时的 800k 口径。

人工门策略验证（S5.5）：`l1-penguins-001-gate-{lenient,strict,random}-s{0,1,2}` 共 9 条，全部
steps=17、tool_calls=15、llm_calls=0；lenient/strict 共 6 条 pass 1.0；random s1 pass 1.0，
s0/s2 因拒绝后脚本仍按固定顺序 submit 而仅 `gate_approved` 失败（score 0.973，
`gate_decision=reject`，`rejection_count=1`，rework=0）。

L1 pilot（2026-12-15）：8 题 × {oracle, pool20} × seed {0,1} = 32 条（`l1-*-pilot-s*-*`），agent `deepseek-flash`、planner `deepseek-chat`（本轮默认 planner 由 v4-pro 改为 deepseek-chat，默认 max_tokens=4096）、`scripted_user` lenient；第二执行模型未加入，为 flash-only。32 条均产出 `eval.json`/`run_meta.json`/`workflow.json`/`load.csv`，结果 24 pass / 2 fail / 6 error：seed 0 为 15 pass / 1 fail，seed 1 为 9 pass / 1 fail / 6 error；6 条 error 为 3 条流式断连（IncompleteRead）与 3 条 `budget_exhausted`（iris seed 1 两条、gapminder seed 1 pool20）。2 条 fail：gapminder s0 pool20（score 0.9444，缺 `stage_end_data_check`）与 wine s1 oracle（修改只读源文件，score 0.8333，5 项 `file_sha256` 与 `gate_approved` 失败）。成功 run 条件均值 oracle → pool20：tokens 120,055 → 172,761，steps 21.5 → 23.1，tool_calls 20.5 → 22.1，goodput 4.16 → 2.60 通过/百万 token；32 条中 31 条计划关系 diverged、1 条 not_applicable。矩阵脚本为 `scripts/run_s6_matrix.py`（`--generate-only` / `--seed` / `--task` / `--force` / `--status`）。

历史运行还暴露过两个失败模式：模型写超大脚本时，单次 completion 的 2048 token
上限会把 tool call 参数截断成 `{"_raw": ...}`（已用 `agent.max_tokens=8192` 缓解）；
MCP stdio 在 Windows 默认代码页下遇到 `−`（U+2212）会报 `UnicodeEncodeError`
（已在 `McpToolAdapter` / `mcp_servers/common.py` 固定为 UTF-8，并加了回归测试）。

## 路径、状态与复现

- `episode_id` 只接受普通名字：含 `/`、`\`、`..`、Windows 保留名（`CON`/`NUL`/`COM1` 等）会直接报错，不会拼出 `runs/` 之外的目录。
- `ToolRuntime.reset()` 从任务初始状态恢复 workspace；`snapshot()` 返回文件数 + 内容摘要（path+size 的 sha256），`run_meta.workspace_start/end` 各记一次。
- 评测在 workspace 的临时副本上执行：`pytest`/`python` 检查器以副本为 cwd，原 workspace 不参与执行；跑完删除副本，并校验原 workspace 指纹未变（`eval.json` 的 `sandboxed` / `workspace_unchanged`）。
- `permissions` 可收窄工具操作（例如 `{"fs": {"ops": ["list", "read"]}}`），`side_effect=read` 的工具永远不能写；`require_approval` 的操作需要构造 `ToolRuntime(..., approver=...)`，默认拒绝。
- `run_meta` 记 `seed`/`seed_sent`/`seed_effective`、`task_hash`、`episode_hash`、`model`、`model_version`、`request_ids`、`tool_versions`、`pricing`（历史遗留，不再由运行器写入）、`llm_calls`、`tokens`/`prompt_tokens`/`completion_tokens`、`plan_tokens`/`exec_tokens`、`workspace_start/end`、`network_rtt_ms`/`network_rtt_stats`、`git_commit`/`git_commit_source`。`seed` 只作为采样提示发给 provider，`seed_effective=false` 表示不承诺可复现；`model_version` 取响应的 `system_fingerprint` 或 `model`，provider 没给时为 `null`，不猜。
- 资源采样是进程级：`cpu_pct` 是“进程 CPU 时间增量 / wall time”（单核百分比，可能 >100）；`rss_mb` 是进程 RSS；`gpu_mem_mb` 优先取进程显存，NVML 不可用时为 `null`，`resource_scope.gpu_mem` 写 `process/device/unavailable`。

## 产物

直接 `runner.cli run` 写到 `code/runs/<episode_id>/`；`scripts/acceptance.py` 按族写到 `code/runs/<family>/<episode_id>/`（`family` 为 `code-repair` / `customer-tickets` / `data-reconciliation`）。两类目录都已 git 忽略：

```text
runs/fs-001-scripted-01/
  workspace/        # 该 episode 的隔离世界：data/、out/
  plan.json         # 计划轨（plan_track=true 的任务必填）
  trace.jsonl       # 唯一事实源：episode_start / plan / llm_call / tool_call / stage_* / human_gate_* / submit / eval
  eval.json         # 判分结果 + stage_summary
  run_meta.json     # host_id/host_role/env_hash/tools/limits/tokens/plan_tokens/exec_tokens/llm_calls/network_rtt/git_commit/stage_summary/error
  workflow.json     # 从 trace 导出的执行图（节点/边/关键路径/阶段/门等待）
  load.csv          # 兼容宽表：每节点一行（原 39 列）
  requests.json     # 请求级负载 JSON：每次 llm_call 一条（不含 messages）
  tools.json        # 工具级负载 JSON：每次 tool_call 一条（角色/等待/资源）
  stages.json       # 阶段级负载 JSON：每个 stage 一条（起止 seq/step、duration）
```

`trace.jsonl` 的 `tool_call` 节点带：`latency_ms`、`bytes_in/out`、`cpu_pct`、`rss_mb`、
`gpu_mem_mb`、`exec_mode`、`measurement_location`、`env_hash`。测不到的值是 `null`，不是 `0`。

远端工具的 `tool_call` 额外带 `remote_tool`、`network_path`、`network_rtt_ms`；服务端足迹未采集时
`remote_server_footprint_null`，不与本地资源混算。`stage.mark` / `gate.request` 的 `tool_call`
另带 `stage` / `stage_op` / `gate_id` / `gate_decision` / `gate_wait_ms` / `gate_source`，
以及 `gate_mode` / `gate_actor` / `gate_policy_id` / `gate_policy_version` / `gate_simulated` /
`gate_reject_reason` / `revision_count_after_reject` / `request_index` / `planned_delay_ms` /
`gate_decision_file` / `approve_if_ok` / `prompt_sha256` / `llm_model` / `llm_temperature`。

`llm_call` 每个真实 provider 请求一条（plan、每批 `tool_calls`、submit），带 `request_id`、
`model`、`model_version`、`usage`、`latency_ms`、`phase`（plan/exec）。因此
`Σllm_call.usage.total_tokens == run_meta.tokens == run_meta.plan_tokens + run_meta.exec_tokens`
（含 planner 请求），`run_meta.llm_calls` 等于请求数；`eval.token_usage` 记录
`{plan_tokens, exec_tokens, total_tokens, prompt_tokens, completion_tokens}`。
预算拦截前的那次请求也会留节点，token 不会漏账。

## 查看计划 DAG

`plan.json` 里 `steps` 是节点，`steps[].depends_on` 与 `edges` 是边。用脚本打印：

```powershell
.venv\Scripts\python.exe scripts\show_dag.py runs\<episode>
.venv\Scripts\python.exe scripts\show_dag.py runs\<episode> --format mermaid
```

默认输出节点表（id、工具、深度、动作）与边；`--format mermaid` 可直接粘进 GitHub 的 mermaid 代码块。

## 查看执行工作流

`workflow.json`、兼容宽表 `load.csv` 与分文件 JSON 负载表 `requests.json` / `tools.json` /
`stages.json` 由 `runner/workflow.py` 从 `trace.jsonl` 构建（`workflow.v1`）；全部写入同一
episode 的 `trace.jsonl` 所在目录（即 `trace.jsonl` 的同级文件）。`run_episode` 结束时自动写出，
也可对旧 run 原地重建：

```powershell
.venv\Scripts\python.exe scripts\show_workflow.py runs\<episode>
.venv\Scripts\python.exe scripts\show_workflow.py runs\<episode> --format mermaid
.venv\Scripts\python.exe scripts\export_workflow.py runs\<episode>
```

`workflow.json` 节点类型为 plan / llm_call / tool_call / gate_wait / submit；阶段区间在
`derived.stage_spans`，门等待单独成节点且 gate.request 工具节点 `active_ms` 扣除等待，
避免关键路径双算。

分文件负载 JSON（每个文件顶层含 `schema_version`、`episode_id`、`source`、计数和记录数组；
数字/布尔/`null` 保持原生 JSON 类型，`indent=2`，直接可读，也可用 Python 跨 run 汇总）：

- `requests.json`：顶层 `requests`（`request_count` 条），每次 `llm_call` 一条（含 planner 请求），保留 token/缓存/TTFT/上下文增量/工具声明等请求级字段，不写 `messages`；
- `tools.json`：顶层 `tool_calls`（`tool_call_count` 条），每次 `tool_call` 一条，含 `tool_role`（由 `episode_start` 的 `tools_core`/`tools_distractors` 推导）、`mock`（`exec_mode=mock_local`）、等待与 `active_ms`、字节与资源字段；
- `stages.json`：顶层 `stages`（`stage_count` 条），每个 stage 一条，含起止 seq/step、时间戳与 `duration_ms`；
- `load.csv`：保留为每节点一行的兼容宽表（39 列）。

## 分析报告与 S9

```powershell
.venv\Scripts\python.exe scripts\pilot_report.py
.venv\Scripts\python.exe scripts\s9_go_nogo.py
```

`pilot_report.py` 扫描 `runs/l1-*-pilot-s*-*`，写 `runs/analysis/pilot_report.json` / `.md` 与 4 张 SVG（计划 vs 执行、阶段瀑布+门等待、返工/偏离、阶段与请求负载）。返工分两层：**执行层（任务内生试错）**=`tool_error`/`repeated_validation`/`repeated_execution`/`repeated_read`/`repeated_tool_call`/`stage_reopen`/`plan_parse_retry`，**交互层（外部审批打回）**=`gate_rejection`；分类器在 `runner/workflow.py` 的 `classify_rework`，`workflow.json` 的 `derived.rework`/`summary` 与 `pilot_report` 的每行/汇总都带分层字段（`rework_execution_*` / `rework_interaction_*`），旧 `rework_*` 合并字段保留兼容。当前 32 条 pilot：合计 43 事件 = 执行层 33（4 类）+ 交互层 10（`gate_rejection`）。

`s9_go_nogo.py` 读取该报告、最新校准与差分探针报告，以及 `runs/analysis/s8_replay_report.json`（若存在），按 6 条判据（原 5 条 + `s8_engine_replay`）写 `runs/analysis/s9_go_nogo.json` / `.md`。当前决策为 `no_go_for_expansion_pending_checks`：`failed_criteria` 为空、`known_limitations` 为空、`not_checked_criteria` 为空、`scope_skipped` 为空；`simulated_user_credibility` 为 `pass`（12 条人工 run 的 `human_gate_log` 完整；基线比较只纳入真实模型 Agent run：human 12 条/4 次拒绝/人均 rework 129,271.83；llm_user 真实 Agent 5 条/2 次拒绝/人均 156,008；scripted_user 真实 Agent 44 条/9 次拒绝/人均 64,490.61；同题拒绝率差 0.2/0.1333/0.0476/0.1667 均 ≤0.34，返工比值 1.2241/2.4437/1.5512/1.3963 均 ≤3.0；iris llm_user 初始 2 条样本一条零返工使比值 3.6656，补充 1 条首门 approve 样本后为 3 条、比值 2.4437）；`tool_utilization` 为 `pass_with_warning`（pool20 干扰工具调用 9/426 = 2.11% < 5%）仍是 pending check 的原因；`s8_engine_replay` 为 `pass`；`workflow_signal`、`calibration_signal`、`capability_load_separation` 为 `pass`。样本小、阈值人为设定，仅作描述性核对。
## S8 引擎侧回放

```powershell
.venv\Scripts\python.exe scripts\prepare_s8_replay.py --runs-dir runs --probe runs\_calibration\schema_probe_20261214T134238Z.json --out runs\_s8\replay_bundle
# 将 scripts\run_s8_replay.py 与 replay_bundle 上传到 GPU 主机，依次跑 preflight/trace/groups/pace：
python run_s8_replay.py --bundle replay_bundle --stage preflight --out out/preflight.json
python run_s8_replay.py --bundle replay_bundle --stage trace --out out/trace_results.jsonl --metrics-file out/trace_metrics.jsonl --run-info out/trace_run_info.json
python run_s8_replay.py --bundle replay_bundle --stage groups --out out/group_results.jsonl --metrics-file out/group_metrics.jsonl --run-info out/group_run_info.json
python run_s8_replay.py --bundle replay_bundle --stage pace --out out/pace_results.jsonl --metrics-file out/pace_metrics.jsonl --run-info out/pace_run_info.json
# 回传 out/、vllm_stage_a.log、vllm_stage_c.log、requirements.lock.txt 后在本机汇总：
.venv\Scripts\python.exe scripts\collect_s8_report.py --bundle runs\_s8\replay_bundle --results runs\_s8\out --report runs\analysis\s8_replay_report.json --markdown runs\analysis\s8_replay_report.md
```

`prepare_s8_replay.py` 从 32 条 pilot 中分层选 24 条轨迹（SWE 12 + 科研 12）和 S5 探针 12 组参数，写 `runs/_s8/replay_bundle/{manifest.json,traces.jsonl,groups.jsonl}`（本批 465 个逻辑请求、4 条真实节奏轨迹）；`run_s8_replay.py` 只依赖标准库，按 trace 头部历史 `tool_schema_json` 回放，`max_tokens=1`、`temperature=0`，每条轨迹/组前调用 `/reset_prefix_cache`，上下文超长记 `skipped_context_overflow` 不截断；`collect_s8_report.py` 读取 bundle、结果文件、vLLM 日志与 `requirements.lock.txt`，写 `runs/analysis/s8_replay_report.{json,md}` 并做 13 项验收检查。最新真实结果（S8 报告 `complete=true`）：RTX 4090 24564 MiB、驱动 570.124.04、CUDA 12.8、Python 3.12.3、vLLM 0.11.0、Qwen2.5-7B-Instruct、`max_model_len=32768`、`max_num_seqs` stage A=1 / stage C=8、`gpu_memory_utilization=0.9`（由 vLLM 0.11.0 默认值推导，日志未列于 non-default args）、`enable_prefix_caching=true`、KV cache 123,776 tokens；24/24 轨迹 465/465 请求（ok 457、error 2、skipped_context_overflow 6）、12/12 组 48/48 请求全 ok 且 12/12 命中 warm 缓存、4/4 真实节奏流 92/92 请求且 `observed_queueing=true`（4/339 采样 waiting>0，最大 2）；trace 总体 prefix hit rate 0.93，warm TTFT p50 的跨 run 中位数 153.848 ms（cold 无数据）；声明税示例 iris：oracle/pool20/pool40 的 cold prompt 641/1731/3184 tokens、cold TTFT 109.748/208.370/370.513 ms、warm TTFT p50 40.681/47.821/59.731 ms。2 条 error 是 `l1-wine-001-pilot-s1-pool20` 历史 `tool_call` 的 `arguments` 字符串不是合法 JSON，服务端回放时 HTTP 400；6 条超长均为 `l1-iris-001-pilot-s1-oracle` 超过 32768 上下文（32773–37100 tokens），均如实计入而未静默丢样。模型 revision `a09a35458c702b33eeacc393d103063234e8bc28` 由 Hugging Face API 外部查询补充（`recorded_on_host=false`），报告已注明该局限；TTFT 为 `max_tokens=1` 的 prefill 近似，Qwen tokenizer 与 DeepSeek trace token 不能直接等同，均为小样本描述性结果。

## 跨模型小规模对比

```powershell
.venv\Scripts\python.exe scripts\run_model_comparison.py --variant v4pro   # 生成并运行 8 条 modelcmp-v4pro-s0-oracle
.venv\Scripts\python.exe scripts\compare_models.py                       # 输出 runs/analysis/model_comparison.{json,md}
```

`run_model_comparison.py` 只改执行模型为 `deepseek-v4-pro`（planner 固定 `deepseek-chat`），其余同 S6 的 `pilot-s0-oracle`（seed 0、oracle、scripted_user lenient、limits/tools 取自 task）；`compare_models.py` 配对 `l1-*-pilot-s0-oracle` 与 `l1-*-modelcmp-v4pro-s0-oracle`，校验模型/planner/seed/profile/gate/limits（iris/wine/gapminder 历史基线 800k vs 比较臂 1M 仅在观测 token 未触上限时记为 caveat），输出 28 个特征比值与模型级汇总。本批两臂均 8/8 pass：比较臂总 token 1,286,587（均值 160,823/题）vs 基线 1,177,886（147,236/题），逐题比值中位 0.987（0.824–1.727）；节点数/深度/最大宽度/计划覆盖率/缓存命中率 8/8 落在 ±20% 内，步数/模型调用/工具调用/规划 token 7/8；单题 token（5/8）、最大 prompt（4/8）、执行层返工位置、TTFT/延迟/墙钟波动更大；n=8、单 seed、每题 1 条，仅描述性。

## 目录

```text
code/
  runner/           # 编排器 / agent / tools / observe / eval
  tasks/            # 任务合同 + 初始 workspace（L0 三族 38 题 + 复杂任务试点）
  episodes/         # 运行配置（scripted / deepseek）+ 脚本化动作
  tests/            # 冒烟、mocked OpenAI、工具、策略、服务生命周期、远端、阶段/人工门、S1–S5.5、workflow 导出、S6/S7/S9/S6.5/S8/跨模型对比（263 条）
  scripts/          # 按任务族验收、审计、DAG 查看
  .vscode/          # 解释器与编码设置
  requirements.txt
  .env.example
```
