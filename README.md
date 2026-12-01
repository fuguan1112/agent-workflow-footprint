# 智能体工作流与节点足迹数据集

第 1 周：调研 + 设计方案 + A 阶段主链路（1 个任务、1 个工具、1 个模型，打通 `task.json → trace.jsonl → eval.json`）。

## 文档

- [设计方案](设计方案.md)
- [第 1 周调研报告](notes/调研报告_第1周.md)

## A 阶段跑什么

`tasks/fs-001` 是一个文件/报表任务：读 `data/sales.csv`，按 `region` 汇总 `amount`，写 `out/summary.csv`。

- 工具：`fs`（`list/read/write`，R0，本地，`state_scope=episode_local`）
- Agent：先用 `scripted`（不花钱、不依赖 API），再接 DeepSeek
- 产物：`runs/<episode_id>/` 下的 `trace.jsonl`、`eval.json`、`run_meta.json`、`plan.json`

## 本机环境（A 阶段）

A 阶段在**本机**跑，因为要测权威的延迟/CPU/内存；云端只作工具机（见设计方案 §4.10）。

- Python 3.12（官方安装包即可，安装时勾选 `Add python.exe to PATH`）
- VSCode + Python 扩展 + Pylance
- 虚拟环境：项目根目录 `.venv`
- A 阶段只强依赖标准库；`psutil` 可选（有它才记 CPU/RSS），`pynvml` 可选（有它才记显存）

```powershell
# 1) 建虚拟环境（Windows）
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 可选依赖（A 阶段不装也能跑）
pip install -r requirements.txt
```

VSCode：`Ctrl+Shift+P` → `Python: Select Interpreter` → 选 `.venv\Scripts\python.exe`。

## 跑通 A 阶段

```powershell
python -m runner.cli run --episode episodes/fs-001-scripted.yaml --force
```

预期：`status=submitted`、`eval.status=pass`，`runs/fs-001-scripted-01/` 下出现四个文件。

接 DeepSeek（可选）：把 `.env.example` 复制成 `.env`，填 `DEEPSEEK_API_KEY`，再跑：

```powershell
python -m runner.cli run --episode episodes/fs-001-deepseek.yaml --force
```

## 目录

```text
runner/        # 薄 runner：cli/config/episode/tools/agent/observe/eval/orchestrator
tasks/         # 任务合同 + 初始状态
episodes/      # 一次运行的配置（scripted / deepseek）
runs/          # 运行产物（不进 git）
```
