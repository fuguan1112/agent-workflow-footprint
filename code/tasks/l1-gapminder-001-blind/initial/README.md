# L1 论文复现练习（Blind）：Gapminder 预期寿命与人均 GDP

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 Gapminder 指标描述性分析子集的复现：统计数据集规模、各大洲 2007 年预期寿命均值与跨期变化、计算 log10 人均 GDP 与预期寿命的 Pearson 相关系数、绘制分组柱状图并撰写短报告。

## 工作区说明
- `data/gapminder.csv`：原始观测数据（具体行数、国家数、年份与大洲列表请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：数据来源（含 URL）、字段定义与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值自行读取计算）：

    {
      "dataset": {
        "rows": 0,
        "countries": 0,
        "years": [],
        "continents": ["<按字母顺序排列的大洲名>"]
      },
      "life_expectancy_2007": {"<continent>": 0.0},
      "life_expectancy_change": {"<continent>": 0.0},
      "log_gdp_life_exp_correlation_2007": 0.0
    }

- `life_expectancy_2007` 与 `life_expectancy_change`（较早期年份到较晚年份的均值差）保留 2 位小数；`log_gdp_life_exp_correlation_2007` 保留 3 位小数。

### 2. `figures/life_expectancy_by_continent.svg`
一张有效 SVG 分组柱状图：x 轴为五个大洲，每个大洲包含两个对比年份的柱子，y 轴为平均预期寿命，包含标题、轴标签、大洲名与年份图例。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 如实报告行数、国家数、大洲预期寿命均值（两位小数）与相关系数（三位小数）、讨论、至少两条局限性，以及 `paper/citation.md` 中的文献引用与来源 URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
