# L1 论文复现练习（Blind）：UCI Wine 化学测量与品种分组

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 UCI Wine 数据集描述性分析子集的复现：统计各品种样本数、计算指定化学指标的分类均值与类别对比差值、绘制柱状图并撰写短报告。

## 工作区说明
- `data/wine.csv`：原始观测数据（具体行数、字段与类别分布请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：数据来源（含 URL）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

    {
      "dataset": {
        "rows": 0,
        "class_counts": {"1": 0, "2": 0, "3": 0}
      },
      "means": {
        "<class>": {
          "alcohol": 0.0,
          "flavanoids": 0.0,
          "color_intensity": 0.0
        }
      },
      "contrast": {
        "flavanoids_class3_minus_class1": 0.0,
        "color_intensity_class3_minus_class1": 0.0
      }
    }

- `means` 与 `contrast`（类别 3 均值减类别 1 均值）均保留 2 位小数。

### 2. `figures/flavanoids_by_wine_class.svg`
一张有效 SVG 柱状图：x 轴为三个类别（class_1 / class_2 / class_3），y 轴为平均 flavanoids，包含标题、轴标签与类别名。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告观测行数、各类别样本数、关键指标均值与对比差值（保留两位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与来源 URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
