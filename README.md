# 智能体工作流与节点足迹数据集

本仓库包含两类内容：

## 文档

- [设计方案](设计方案.md)：题目、三条研究问题、四层架构、四份合同、任务/工具/评测设计、双机部署。
- [第 1 周调研报告](notes/调研报告_第1周.md)：11 个基准的现状、三判断与差距。

## 代码

- [`code/`](code/README.md)：A 阶段主链路，一个任务、一个工具、一个模型，跑通
  `task.json → plan.json → trace.jsonl → eval.json`。
- 详细环境与运行方式见 [code/README.md](code/README.md)。
