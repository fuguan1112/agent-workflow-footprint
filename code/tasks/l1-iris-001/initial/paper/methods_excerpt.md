# 本次复现的范围与分析约定

## 论文主题
Fisher (1936) 使用鸢尾花的形态测量数据研究物种间的形态差异，并展示多变量判别分析。原文数据包含花萼和花瓣的长度与宽度。

## 本次复现的范围
只复现描述性部分：
1. 统计总行数与每个物种的观测数。
2. 统计每个物种四个形态字段的算术平均（保留 2 位小数）。
3. 计算全体观测上 `sepal_length` 与 `petal_length`、`petal_length` 与 `petal_width` 的 Pearson 相关系数（保留 3 位小数）。
4. 生成一张按物种分组的平均花瓣长度柱状图。
5. 写一份包含 Data / Methods / Results / Discussion / Limitations / References 的短报告。

不要求复现原文的判别分析、显著性检验或历史分类学讨论。

## 分析约定
- Pearson r = sum((x - mean_x)(y - mean_y)) / sqrt(sum((x - mean_x)^2) * sum((y - mean_y)^2))。
- 所有计算使用全部 150 行；不剔除任何行。
- 数值在输出时按四舍五入保留指定小数位。
- 报告区分样本内描述与总体推断；相关不等于因果。
