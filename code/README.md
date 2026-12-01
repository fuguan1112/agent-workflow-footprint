# code/：A 阶段主链路

本目录是数据集构建框架的最小可运行版本（A 阶段）：**一个任务、一个工具、一个模型**，把
`task.json → plan.json → trace.jsonl → eval.json` 跑通。B 阶段再扩工具、任务族、失败注入与并行。

## 为什么在本机跑

- 要记录**权威的** CPU / RSS / GPU / 延迟，必须在真实硬件上测；云主机是虚拟机，数字不可比。
- A 阶段只用本地文件工具，不需要 GPU；有 5060Ti 的 Windows 本机正合适。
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

`.env` 已被 git 忽略。模型默认 `deepseek-chat`，走 OpenAI 兼容接口。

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

## 产物

每次运行写到 `code/runs/<episode_id>/`（已 git 忽略）：

```text
runs/fs-001-scripted-01/
  workspace/        # 该 episode 的隔离世界：data/、out/
  plan.json         # 计划轨（plan_track=true 的任务必填）
  trace.jsonl       # 唯一事实源：plan / tool_call / submit / eval 事件
  eval.json         # 判分结果
  run_meta.json     # host_id/host_role/env_hash/limits/模型
```

`trace.jsonl` 的 `tool_call` 节点带：`latency_ms`、`bytes_in/out`、`cpu_pct`、`rss_mb`、
`gpu_mem_mb`、`exec_mode`、`measurement_location`、`env_hash`。测不到的值是 `null`，不是 `0`。

## 目录

```text
code/
  runner/           # 薄 runner：编排器/agent/tools/observe/eval
  tasks/fs-001/     # 任务合同 + 初始 workspace（sales.csv）
  episodes/         # 运行配置（scripted / deepseek）+ 脚本化动作
  tests/            # 合同冒烟测试 + mocked OpenAI 路径
  .vscode/          # 解释器与编码设置
  requirements.txt
  .env.example
```
