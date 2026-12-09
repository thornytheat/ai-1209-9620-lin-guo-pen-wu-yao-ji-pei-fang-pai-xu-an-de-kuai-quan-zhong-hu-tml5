# System Design — `orchard_spray_rank`

## 1. Domain Problem & Precision Guarantees

Variable-rate orchard spraying recommends ranked chemical formulations per orchard block based on canopy leaf-area index (`canopy_lai`), leaf surface wetness (`leaf_wetness_pct`), relative humidity (`relative_humidity_pct`), pest pressure (`pest_pressure_idx`), and wind speed (`wind_speed_mps`). Telemetry arrives asynchronously from zone sensors, drone passes, and late efficacy inspections.

To ensure reproducible formulation rankings in production:

- **Execution Topology Equivalence**: Scoring and gradient accumulation over single records, micro-batches, full batches, arbitrary record shuffles, and multi-zone shard trees yield identical floating-point ranking weights and ordered formulation scores.
- **Large-Baseline & Flat-Plot Stability**: Sensor channels carrying large elevation or baseline offsets subtract a deterministic anchor value prior to second-moment accumulation, preventing catastrophic cancellation. Homogeneous blocks with near-zero variance or empty active counts clamp safely without division errors.
- **Zero-Contribution Masking**: Fallow plots, non-target buffer strips, batch-alignment padding slots, offline sensor flags, and sentinel placeholders (`-999.0`, `NaN`, `Inf`) are excluded from normalization moments, reduction sums, drift denominators, and ranking weight gradients.
- **Temporal & Version Isolation**: Forecasts beyond `cutoff_epoch_s` are held back at intake. Commits or feedback shards carrying superseded `rule_version` tags or outdated `generation_id` tokens are rejected at the drift guard before modifying active accumulators.
- **Transactional Rollback & Retraction**: All committed parcel shards and rule snapshots reside in a SQLite WAL ledger guarded by `BEGIN IMMEDIATE` optimistic concurrency (`expected_lock_rev`) and payload-verified idempotency keys. Late efficacy retractions and rule rollbacks rebuild or cancel exact high-precision deltas and increment `generation_id`, purging stale in-memory accumulator buffers across downstream modules.

## 2. Module Dependency DAG

```
parcel_plot_feed
   ├──> fallow_slot_zero ──> foliar_dose_reduce ──> spray_weight_step
   │                                │                       │
   └──> drift_nozzle_guard ─────────┴───────────────────────┴──> agronomy_wal_ckpt
                                                                        │
plot_revert_probe ──> (verifies all domain services & coordinator) <────┘
```

Cross-module calls strictly target public `__init__.py`, `contracts.py`, or `service.py` interfaces.

## 3. Extended-Precision Reduction & Bounded Memory

Rather than retaining raw observation lists across streaming batches, `foliar_dose_reduce` maintains fixed-size sufficient-statistic buckets keyed by `(formulation_id, feature_key)` using 34-digit `Decimal` accumulators (`count`, `anchor`, `shifted_sum`, `shifted_sq_sum`, `weighted_efficacy_sum`). Combining arbitrary shard trees and subtracting retracted shards remains exact and order-independent while keeping memory bounded to `O(formulations * features)` regardless of total parcel count `N`.
