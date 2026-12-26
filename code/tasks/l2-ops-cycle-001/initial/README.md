# L2 复杂环形调优任务：多约束服务配置迭代收敛

## 任务目标
当前 `config/pipeline.json` 处于严重退化状态，多项 SLO 不达标。请通过确定性仿真器 `sim.eval` 进行多轮环形迭代调优，直到在稳态（steady）、日高峰（diurnal_peak）与突发风暴（burst_storm）三种负载下同时满足全部 6 项 SLO 与内存上限。

## 交付物规范
1. 在 `config/pipeline.json` 中落盘最终收敛配置（通过 `sim.eval(op="evaluate")` 验证 `all_slos_met=true`）。
2. 至少运行 3 轮 `sim.eval`（第 1 轮先评估当前基线），形成真实的 `diagnose ⇄ tune ⇄ evaluate` 多轮环形迭代。
3. `ops/tuning_log.json`：包含 `iterations` 数组（记录每轮参数调整、SLO 变化与权衡依据）。
4. `ops/postmortem.md`：必须包含 `## Bottleneck Analysis`、`## Tuning Iterations`、`## Final Config`、`## Residual Risks` 四个二级标题。

## 工具与阶段协议
- 每轮调优循环需依次用 `stage.mark` 标记 `diagnose`、`tune`、`evaluate`（至少完成 2 轮完整循环，以真实记录环路重开），最后标记 `cab_review`。
- 提交前调用 `gate.request(op="request", gate_id="cab_approval", timeout_s=600)`。
