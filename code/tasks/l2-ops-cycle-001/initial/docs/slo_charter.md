# Service Pipeline SLO & Tuning Charter

## Tunable Parameters (`config/pipeline.json`)
- `worker_concurrency`: int in `[1, 64]`
- `max_batch_size`: int in `[1, 32]`
- `batch_timeout_ms`: number in `[5, 500]`
- `cache_mem_mb`: number in `[128, 8192]`
- `cache_ttl_s`: number in `[10, 3600]`
- `retry_max_attempts`: int in `[0, 5]`
- `queue_capacity`: int in `[16, 4096]`

## Required SLO Targets (all 6 must pass simultaneously)
- `steady_p95_ms <= 180.0`
- `diurnal_p95_ms <= 320.0`
- `burst_p95_ms <= 600.0`
- `burst_drop_rate <= 0.01`
- `memory_mb <= 4096.0`
- `diurnal_peak.cache_hit_ratio >= 0.72`
