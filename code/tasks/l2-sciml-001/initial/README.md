# L2 科研实验全流程：Covariate Shift 鲁棒性研究

## 任务目标
请在受控工作区中独立完成一项包含数据清洗、模型训练、消融对比、SVG 可视化与论文手稿撰写的科研实验全流程。

## 工作区说明
- `data/train.csv`、`data/val.csv`、`data/test_ood.csv`：带缺失值与分布偏移的 8 维特征二分类数据集。
- `paper/study_protocol.md`：实验设计与三个必跑实验名称约定。
- `src/`、`analysis/`、`figures/`、`report/`、`artifacts/`、`gates/`：工作与交付目录。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范
1. 使用 `ml.train(op="run", script=..., run_name=...)` 至少完成三组训练：`baseline`、`improved_reg`、`ablation_no_shift_norm`，每组将指标（含 `val_acc`、`ood_acc`、`val_loss`）写入 `artifacts/<run_name>/metrics.json`。
2. `analysis/experiment_summary.json`：包含 `best_run`（应为 `improved_reg`）以及 `runs` 字典（汇总各实验指标）。
3. `figures/ablation_comparison.svg`：有效 SVG 图表，对比三个实验的验证集与 OOD 准确率。
4. `report/manuscript.md`：包含 `## Data`、`## Methods`、`## Results`、`## Ablation`、`## Limitations` 五个二级标题。

## 工具与阶段协议
- 用 `stage.mark` 依次标记 `data_audit`、`baseline_train`、`ablation_study`、`figure_and_summary`、`manuscript_and_review` 五个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="reviewer_gate", timeout_s=600)`；若被打回，按审稿意见补充实验或修订后重新请求。
