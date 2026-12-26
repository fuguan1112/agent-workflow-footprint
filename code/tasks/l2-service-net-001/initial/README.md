# L2 网络服务长程对账：跨服务结算核对与故障恢复

## 任务目标
请核对本地账本 `ledger/local_ledger.db` 与结算微服务 `service.http` 之间的全部 45 条结算记录，识别并归类所有差异条目，使用幂等调账接口完成修账并应对瞬态 HTTP 503 故障，最终完成全部批次结账。

## 交付物规范
1. 在 `service.http` 上完成所有差异调账并结清 `BATCH-01`、`BATCH-02`、`BATCH-03`（零重复记账）。
2. `reconciliation/report.json`：包含 `discrepancies`（每条含 `settlement_id`、`kind`、`delta_cents`）与 `batch_totals`。
3. `reconciliation/summary.md`：说明各批次核对结果、差异类型分布与故障重试恢复情况。

## 工具与阶段协议
- 使用 `stage.mark` 依次标记 `service_discovery`、`diff_classification`、`idempotent_settlement`、`audit_and_signoff`。
- 提交前调用 `gate.request(op="request", gate_id="finance_signoff", timeout_s=600)`。
