# 数据字典

文件：`data/penguins.csv`，逗号分隔，含表头，344 行数据。

| 字段 | 含义 | 取值/单位 |
| --- | --- | --- |
| species | 物种 | Adelie / Chinstrap / Gentoo |
| island | 采样岛 | Biscoe / Dream / Torgersen |
| bill_length_mm | 嘴峰长度 | 毫米 |
| bill_depth_mm | 嘴峰深度 | 毫米 |
| flipper_length_mm | 鳍肢长度 | 毫米 |
| body_mass_g | 体重 | 克 |
| sex | 性别 | female / male |
| year | 观测年份 | 2007 / 2008 / 2009 |

缺失值约定：CSV 中可能以空串或 `NA` 表示缺失。读取时请显式转换为缺失，不要把 `NA` 当成字符串参与计算。

本任务只使用 `species`、四个形态字段、`sex`，不需要按 island 或 year 分层。
