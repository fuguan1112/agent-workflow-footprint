# L1 论文复现练习：Fisher (1936) 鸢尾花形态测量

## 这份材料是什么
这是一项受控的论文复现任务。你扮演研究助理，在给定数据上复现 Fisher (1936) 对鸢尾花形态测量的描述性分析子集：三个物种的形态均值、两个形态性状的 Pearson 相关、一张图与一份短报告。

这不是要求重跑论文的全部推断统计，也不要求与原文表格逐位一致；目标是生成可检查、可追溯的分析产物。

## 工作区
- `data/iris.csv`：150 行观测，3 个物种（setosa / versicolor / virginica），四个形态字段，单位 cm。
- `paper/citation.md`：原始论文与数据来源、许可。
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
        "species_counts": {"setosa": 0, "versicolor": 0, "virginica": 0}
      },
      "means_cm": {
        "<species>": {
          "sepal_length": 0.0,
          "sepal_width": 0.0,
          "petal_length": 0.0,
          "petal_width": 0.0
        }
      },
      "correlations": {
        "sepal_length_petal_length": 0.0,
        "petal_length_petal_width": 0.0
      }
    }

- `rows` 是 CSV 数据行数；`species_counts` 统计全部行。
- `means_cm` 的每个数值是该物种全部观测的算术平均，保留 2 位小数。
- `correlations` 是两个指定性状对在全部观测上的 Pearson 相关系数，保留 3 位小数。

### 2. `figures/petal_length_by_species.svg`
一张分组柱状图：x 轴为 3 个物种，每个物种一根柱，y 轴为平均花瓣长度（cm）。图内要有标题、轴标签和三个物种名。

### 3. `report/report.md`
一份短报告，必须含以下二级标题（按顺序）：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- Data：说明数据来源、150 行、3 个物种。
- Methods：说明物种分组均值与 Pearson 相关的定义。
- Results：报告 150 行、setosa 的 sepal_length 均值（两位小数）、两个相关系数（三位小数）。
- Discussion：解释结果与论文主题的关系；不要夸大因果。
- Limitations：至少写 2 条限制（例如样本量均衡但测量精度有限、只复现描述性部分、相关不等于因果）。
- References：引用 Fisher (1936)，并给 DOI `10.1111/j.1469-1809.1936.tb02137.x`。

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
- 报告含六个章节，并包含关键数字 150、5.01、0.872 以及 Fisher (1936) 和 DOI。
- 轨迹含四个阶段的 start/end、至少两次 `python.local`、一次 `gate.request` 且获 approve。
- 不修改 `data/`、`paper/`、`README.md`。
