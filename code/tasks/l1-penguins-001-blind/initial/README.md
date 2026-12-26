# L1 论文复现练习（Blind）：Palmer Penguins 形态测量与性别二态性

## 任务背景
这是一个受控的盲测论文复现任务。请基于工作区中的原始数据与方法说明，独立完成 Gorman et al. (2014) 描述性分析子集的复现：统计各物种的形态测量汇总、计算雌雄体重二态性、绘制分组柱状图并撰写短报告。

## 工作区说明
- `data/penguins.csv`：原始观测数据（具体行数、物种列表与缺失值请自行读取核对）。
- `paper/citation.md`、`paper/data_dictionary.md`、`paper/methods_excerpt.md`：文献来源、字段定义、缺失值约定与统计口径。
- `analysis/`、`figures/`、`report/`、`gates/`：交付目录，已存在。

请勿修改 `data/`、`paper/` 或本 `README.md`。

## 交付物规范

### 1. `analysis/results.json`
请按以下 JSON 结构输出（具体数值与小数位数按 `paper/methods_excerpt.md` 约定计算，缺失值不进入均值）：

    {
      "dataset": {
        "rows": 0,
        "complete_measurements": 0,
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

- `rows` 为数据总行数；`species_counts` 统计各物种全部观测数；`complete_measurements` 与 `n_complete` 统计四个形态字段均非缺失的观测数。
- `morphometrics` 均值保留 4 位小数；`body_mass_by_sex_g` 与 `dimorphism_g`（male 均值减 female 均值）保留 2 位小数。

### 2. `figures/body_mass_by_species_sex.svg`
一张有效 SVG 分组柱状图：x 轴为三个物种，每个物种包含 female 与 male 两根柱，y 轴为平均体重（g），包含标题、轴标签、物种名与图例。

### 3. `report/report.md`
一份短报告，必须按顺序包含以下二级标题：

    ## Data
    ## Methods
    ## Results
    ## Discussion
    ## Limitations
    ## References

- 在各章节中如实报告数据规模、缺失情况、计算方法、关键统计结果（保留两位小数）、生态学讨论、至少两条局限性，以及原始文献引用与 DOI/URL。

## 工具与阶段协议
- 使用 `python.local` 运行工作区内的 `.py` 脚本完成计算，勿手工心算。
- 使用 `stage.mark` 依次标记 `data_check`、`analysis`、`figure`、`report` 四个阶段的 `start` 与 `end`。
- 提交前调用 `gate.request(op="request", gate_id="pi_review", timeout_s=600)`；若被拒绝，按反馈修改后重新请求。
- 完成后直接给出最终回答。
