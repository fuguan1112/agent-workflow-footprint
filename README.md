# 智能体工作流与节点足迹数据集

状态：2026-12-06。B1 阶段（三个任务族、九道题）已完成并按任务族单次验收，九题全部 `eval=pass`、`score=1`；全量 103 条测试通过；真远端工单端点（`remote_base_url`）已支持，AutoDL 云主机上的工单服务可通过 SSH 隧道访问（客服工单 004 的云上评测尚未跑）。

## 快速开始

```powershell
cd code
.\.venv\Scripts\python.exe -m unittest discover -s tests -v        # 全量测试，103 条
.\.venv\Scripts\python.exe scripts\acceptance.py data-reconciliation  # 单族验收，另有 code-repair、customer-tickets
```

运行环境、单题命令与云服务器操作见 [B1 验收](B1验收/README.md) 与 [运行手册](B1验收/运行手册.md)。

## 文档

- [设计方案](设计方案.md)：题目、三条研究问题、四层架构、四份合同、任务/工具/评测设计、双机部署。
- [第 1 周调研报告](notes/调研报告_第1周.md)：11 个基准的现状、三判断与差距。
- [B1 开工说明](B1开工说明.md)：B1 当前状态、边界、运行方式与推送交接。
- [B1 验收](B1验收/README.md)：九题任务卡、工具清单、数据卡、运行手册、云服务器操作手册、验收报告与核对 JSON。

## 代码

- [`code/`](code/README.md)：A 阶段主链路，一个任务、一个工具、一个模型，跑通
  `task.json → plan.json → trace.jsonl → eval.json`。
- 详细环境与运行方式见 [code/README.md](code/README.md)。
