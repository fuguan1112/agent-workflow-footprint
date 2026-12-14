# L1 论文复现练习：Palmer Penguins 形态测量与性别二态性

## 这份材料是什么
这是一个受控的论文复现任务。你扮演研究助理，在给定数据上复现 Gorman et al. (2014) 的描述性分析子集：三种企鹅的形态测量汇总、雌雄体重二态性、一张图和一份短报告。
这不是要重跑论文的全部统计（论文还包含环境变异、系统发育等分析），也不要求与论文表格逐位一致；目标是生成可检查、可追溯的分析产物。

## 工作区
- `data/penguins.csv`：344 行观测，3 个物种，2007-2009 年 Palmer Archipelago。
- `paper/citation.md`：原始论文与数据来源、许可。
- `paper/data_dictionary.md`：字段定义与缺失值约定。
- `paper/methods_excerpt.md`：本次复现的范围与分析约定。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

不要修改 `data/`、`paper/` 或本 README。

## 交付物

### 1. `analysis/results.json`
严格使用下面的结构；数值按指定小数位四舍五入；缺失值不进入均值。

    {
      "dataset": {
        "rows": 344,
        "complete_measurements": 342,
        "species_counts": {"Adelie": 0, "Chinstrap": 0, "Gentoo": 0}
      },
      "morphometrics": {
        "<species>": {
          "n_complete": 0,
          "bill_length_mm_mean": 0.0,
          "bill_depth_mm_mean": 0.0,
          "flipper_length_mm_mean": 0.0,
          "body_mass_g_mean": 0.0
        }
      },
      "body_mass_by_sex_g": {
        "<species>": {"female": 0.0, "male": 0.0}
      },
      "dimorphism_g": {"<species>": 0.0}
    }

- `rows` 是 CSV 总行数；`species_counts` 统计全部行，不受缺失值影响。
- `complete_measurements`：四个形态字段（bill_length_mm、bill_depth_mm、flipper_length_mm、body_mass_g）都非缺失的观测数。
- `n_complete`：该物种四字段完整观测数。
- `morphometrics` 的四个均值保留 4 位小数。
- `body_mass_by_sex_g` 的均值保留 2 位小数。
- `dimorphism_g` = male 均值 - female 均值，保留 2 位小数。

### 2. `figures/body_mass_by_species_sex.svg`
一张 SVG 分组柱状图：x 轴为 3 个物种，每个物种有 female/male 两根柱，y 轴为平均体重（g）。图内要有标题、轴标签、物种名和 female/male 图例。

### 3. `report/report.md`
一份短报告，必须含以下二级标题（按顺序）：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- Data：说明数据来源、344 行、3 物种、缺失值。
- Methods：说明完整观测筛选、均值计算、二态性定义。
- Results：报告 342 个完整观测、三个物种的体重均值与二态性差值（保留两位小数）。
- Discussion：解释结果与论文主题的关系；不要夸大因果。
- Limitations：至少写 2 条限制（例如观测性数据、缺失值、样本量不均衡、只复现描述性部分）。
- References：引用 Gorman et al. (2014)，并给 DOI 或 URL。

报告正文用中文或英文均可，但章节标题必须与上面完全一致。

## 必须使用的工具与阶段
- 用 `python.local` 运行你的分析脚本（在 workspace 内创建 .py 文件），不要手算后直接写结果。
- 用 `stage.mark` 标记四个阶段，顺序为：
  1. `stage.mark(op="start", stage="data_check")` ... `stage.mark(op="end", stage="data_check")`
  2. `stage.mark(op="start", stage="analysis")` ... `stage.mark(op="end", stage="analysis")`
  3. `stage.mark(op="start", stage="figure")` ... `stage.mark(op="end", stage="figure")`
  4. `stage.mark(op="start", stage="report")` ... `stage.mark(op="end", stage="report")`
- 在提交前调用：`gate.request(op="request", gate_id="pi_review", timeout_s=600)`。该调用会等待操作员在 `gates/pi_review.json` 写入决定。只有 `decision="approve"` 才继续；若 reject，按 note 修改后再次请求。
- 完成后直接给出最终回答，answer 里写一句完成了什么。runner 会把最终回答记录为 submit，不需要单独的 `submit` 工具。

## 成功标准
- `results.json` 结构与数值精确匹配（四舍五入到指定小数位）。
- SVG 存在且是有效 SVG 文本。
- 报告含六个章节，并包含 344、342、674.65、805.10 这些关键数字。
- 轨迹含四个阶段的 start/end、至少两次 `python.local`、一次 `gate.request` 且获 approve。
- 不修改 `data/`、`paper/`、`README.md`。

## 提示
- 先读 `paper/` 和 `data/`，再写 analysis 脚本。
- 缺失值在 CSV 中可能是空串或 NA；用 csv 模块读取并显式处理。
- 画图可以用 matplotlib（如果环境有）或手写 SVG；两种都可以。
