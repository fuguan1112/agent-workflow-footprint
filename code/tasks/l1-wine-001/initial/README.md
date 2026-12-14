# L1 论文复现练习：UCI Wine 化学测量与品种分组

## 这份材料是什么
这是一项受控的论文复现任务。你扮演研究助理，在给定数据上复现 UCI Wine 数据集的描述性分析子集：三个品种类别的样本数、三个化学指标的分类均值、两个类别对比差值、一张图与一份短报告。

## 工作区
- `data/wine.csv`：178 行观测，13 个化学测量字段，`class` 取值为 1 / 2 / 3。
- `paper/citation.md`：数据来源与许可说明。
- `paper/data_dictionary.md`：字段定义。
- `paper/methods_excerpt.md`：本次复现的范围与统计约定。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

不要修改 `data/`、`paper/` 或本 README。

## 交付物

### 1. `analysis/results.json`
严格使用下面的结构；数值按指定小数位四舍五入：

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

- `rows` 是 CSV 数据行数；`class_counts` 的键是字符串 `"1"`、`"2"`、`"3"`。
- `means` 的每个数值是该类别全部观测的算术平均，保留 2 位小数。
- `contrast` 是类别 3 均值减去类别 1 均值，保留 2 位小数。

### 2. `figures/flavanoids_by_wine_class.svg`
一张柱状图：x 轴为三个类别（class_1 / class_2 / class_3），每类一根柱，y 轴为平均 flavanoids。图内要有标题、轴标签和三个类别名。

### 3. `report/report.md`
一份短报告，必须含以下二级标题（按顺序）：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- Data：说明数据来源、178 行、3 个类别及各自样本数。
- Methods：说明分类均值与类别差值的定义及精度。
- Results：报告 178 行与 class 3 的 flavanoids 均值、样本数等关键数字。
- Discussion：解释类别差异与品种化学特征的关系；不要夸大因果。
- Limitations：至少写 2 条限制（例如样本量不均衡、测量批次未知、只复现描述性部分）。
- References：引用 Forina et al. (1991)，并给 URL `https://archive.ics.uci.edu/dataset/109/wine`。

报告正文用中文或英文均可，但章节标题必须与上面完全一致。

## 必须使用的工具与阶段
- 用 `python.local` 运行分析脚本（在 workspace 内创建 `.py` 文件），不要手算后直接写结果。
- 用 `stage.mark` 标记四个阶段，顺序为：
  1. `stage.mark(op="start", stage="data_check")` ... `stage.mark(op="end", stage="data_check")`
  2. `stage.mark(op="start", stage="analysis")` ... `stage.mark(op="end", stage="analysis")`
  3. `stage.mark(op="start", stage="figure")` ... `stage.mark(op="end", stage="figure")`
  4. `stage.mark(op="start", stage="report")` ... `stage.mark(op="end", stage="report")`
- 在提交前调用：`gate.request(op="request", gate_id="pi_review", timeout_s=600)`。该调用会等待操作员在 `gates/pi_review.json` 写入决定。只有 `decision="approve"` 才继续；若 reject，按 note 修改后再请求。
- 完成后直接给出最终回答，answer 里写一句完成了什么。runner 会把最终回答记录为 submit，不需要单独的 `submit` 工具。

## 成功标准
- `results.json` 结构与数值精确匹配（按指定小数位四舍五入）。
- SVG 存在且是有效 SVG 文本。
- 报告含六个章节，并包含关键数字 178、59、0.78 以及 Forina et al. (1991) 和 URL。
- 轨迹含四个阶段的 start/end、至少两次 `python.local`、一次 `gate.request` 且获 approve。
- 不修改 `data/`、`paper/`、`README.md`。
