# L1 论文复现练习（Blind）：Fisher (1936) 鸢尾花形态测量

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与文献说明，独立完成 Fisher (1936) 描述性分析子集的复现：统计各物种形态均值、计算指定性状的 Pearson 相关系数、绘制柱状图并撰写短报告。

## 工作区说明
- `data/iris.csv`：原始观测数据（具体行数、物种分布与单位请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：文献引用（含 DOI）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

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

- `means_cm` 保留 2 位小数；`correlations` 保留 3 位小数。

### 2. `figures/petal_length_by_species.svg`
一张有效 SVG 分组柱状图：x 轴为三个物种，y 轴为平均花瓣长度（cm），包含标题、轴标签与三个物种名。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告观测行数、物种均值（两位小数）、两对相关系数（三位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与 DOI。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
