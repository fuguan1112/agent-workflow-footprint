# Cross-Service Settlement Reconciliation Policy

- Local authoritative ledger: `ledger/local_ledger.db` table `ledger_entries(settlement_id, batch_id, expected_net_cents, category)`.
- Remote settlement service (`service.http`): holds 45 settlements across `BATCH-01`, `BATCH-02`, `BATCH-03`.
- Any settlement where `service.net_cents != local.expected_net_cents` must be adjusted via `service.http(op="post_adjustment", ...)` with `amount_cents = expected_net_cents - reported_net_cents` and an explicit `client_request_id` for idempotency.
- Allowed discrepancy `kind` labels:
  - `missing_fee`: small negative adjustment (`-2500 <= delta < 0`, non-refund)
  - `duplicate_charge`: negative adjustment (`-5000 <= delta <= -3000`) on `STL-011..020`
  - `unrecorded_refund`: negative adjustment on `STL-021..030`
  - `fx_rounding`: positive rounding adjustment (`delta > 0`)
- The service exhibits transient HTTP 503 busy errors; retry with the **same** `client_request_id`.
- After posting all adjustments, finalize each batch via `service.http(op="finalize_batch", batch_id=..., expected_net_cents=...)`.
