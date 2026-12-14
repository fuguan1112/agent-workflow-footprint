# L1 论文复现练习：Gapminder 预期寿命与人均 GDP

## 这份材料是什么
这是一项受控的论文复现任务。你扮演研究助理，在给定数据上复现 Gapminder 指标数据的描述性分析子集：1952 与 2007 两年、五个大洲的预期寿命均值、预期寿命变化、2007 年 log10 人均 GDP 与预期寿命的 Pearson 相关、一张图与一份短报告。

## 工作区
- `data/gapminder.csv`：只含 1952 与 2007 两年的观测；字段为 country / year / pop / continent / lifeExp / gdpPercap。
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
        "countries": 0,
        "years": [1952, 2007],
        "continents": ["<按字母顺序排列的大洲名>"]
      },
      "life_expectancy_2007": {"<continent>": 0.0},
      "life_expectancy_change": {"<continent>": 0.0},
      "log_gdp_life_exp_correlation_2007": 0.0
    }

- `rows` 是 CSV 数据行数；`countries` 是唯一国家数；`years` 是排序后的唯一年份；`continents` 是排序后的唯一大洲名。
- `life_expectancy_2007` 的每个数值是该大洲 2007 年全部国家的 `lifeExp` 算术平均，保留 2 位小数。
- `life_expectancy_change` 是该大洲 2007 年均值减去 1952 年均值，保留 2 位小数。
- `log_gdp_life_exp_correlation_2007` 是 2007 年全部观测上 `log10(gdpPercap)` 与 `lifeExp` 的 Pearson 相关系数，保留 3 位小数。

### 2. `figures/life_expectancy_by_continent.svg`
一张分组柱状图：x 轴为五个大洲，每个大洲有 1952 与 2007 两根柱，y 轴为平均预期寿命。图内要有标题、轴标签、五个大洲名与 1952/2007 图例。

### 3. `report/report.md`
一份短报告，必须含以下二级标题（按顺序）：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- Data：说明数据来源、272 行、136 个国家、1952/2007 两年与五个大洲。
- Methods：说明大洲—年份均值、变化量与 log GDP 相关的定义。
- Results：报告 272 行与 136 个国家，并给出至少一个大洲 2007 年预期寿命均值（两位小数）与相关系数（三位小数）。
- Discussion：解释预期寿命与人均 GDP 的关系及大洲差异；不要夸大因果。
- Limitations：至少写 2 条限制（例如生态学相关、国家内部不平等、指标为粗略平均）。
- References：引用 Gapminder Foundation，并给 URL `https://www.gapminder.org/data/`。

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
- 报告含六个章节，并包含关键数字 272、136、77.65 以及 Gapminder Foundation 和 URL。
- 轨迹含四个阶段的 start/end、至少两次 `python.local`、一次 `gate.request` 且获 approve。
- 不修改 `data/`、`paper/`、`README.md`。
