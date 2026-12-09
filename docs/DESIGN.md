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

Cross-module calls strictly target public `__init__.py`, `contracts.py`, or `service.py` interfaces. The `zone_screen` package is a thin domain facade over the zone-screening additions in `drift_nozzle_guard` (`ZoneScreeningService` subclasses `DriftNozzleGuardService`); it introduces no new dependency edge or stateful reducer.

## 3. Extended-Precision Reduction & Bounded Memory

Rather than retaining raw observation lists across streaming batches, `foliar_dose_reduce` maintains fixed-size sufficient-statistic buckets keyed by `(formulation_id, feature_key)` using 34-digit `Decimal` accumulators (`count`, `anchor`, `shifted_sum`, `shifted_sq_sum`, `weighted_efficacy_sum`). Combining arbitrary shard trees and subtracting retracted shards remains exact and order-independent while keeping memory bounded to `O(formulations * features)` regardless of total parcel count `N`.

## 4. Zone Screening: Whole-Area Block vs Extreme Trim

The incident scenario is a ranking board skewed by a few extreme-wind plots while a batch containing even one superseded-`rule_version` plot failed wholesale, leaving the ledger on old numbers. The screening layer sits at the intake boundary ahead of reduction:

1. **Independent hard gates first.** Status masking, rule-version fencing, causal cutoff, and sensor/sentinel/area validity are evaluated per parcel. A stale-criteria plot receives `rejected_stale_version` and is excluded from the zone wind population; it never raises for the batch and never reaches the ledger. This preserves the strict `commit_parcels(strict_version=True)` / HTTP `422` contract for callers that want fail-fast fencing.
2. **Zone-level drift decision over the complete canonical population.** For each `zone_id`, wind statistics (min/median/mean/max and strict exceedance counts against `wind_threshold_mps=6.5` and `extreme_wind_mps=10.0`) drive a deterministic three-way verdict:
   - coordinated signature (`exceed_count >= 3` and `exceed_ratio >= 0.6`) → `block_zone`: the whole 片区 is held, with every valid plot dispositioned `blocked_zone` and the metrics/predicates written to evidence;
   - otherwise any plot above the extreme line → `trim_extremes`: exactly those extreme IDs are removed and every other plot (including sub-`1 m/s` sheltered micro-climate plots) is retained;
   - no tail → `accept_all`.
   Thresholds are config-driven (`config/defaults.json` → `zone_screen`) and the full predicate basis is serialized in each report's `evidence` and persisted as `ZONE_SCREEN_*` audit events.
3. **Partition/order equivalence by construction.** The kernel sorts records by `ParcelObservation.canonical_key()` and computes only commutative aggregates plus fixed thresholds, so shuffling or partitioning the input cannot change the decision, dispositions, or `plan_digest`. `commit_zone_screen_parts` screens the concatenation of split batches once, maps each part's records to the global retained canonical-key set, and commits one chained shard per non-empty part. `ZoneScreenSession` provides the same union semantics for staging calls with canonical-key deduplication. Once retained rows are committed, the existing Decimal sufficient-statistic tree and the WAL's `_recompute_state_from_shards` (ordered by `shard_id`, associative merge, one deterministic optimizer step from baseline) make the final weights and ranking identical to a single whole-batch commit; `tests/test_zone_screen.py` asserts exact score equality across whole / split-parts / shuffled / split-ledger-shards / session topologies.
4. **Bounded cost.** Screening is one canonical sort plus per-zone sorted wind samples: `O(N log N)` time worst case (sum of `n_z log n_z`) and `O(N + Z)` transient verdict/report references — no per-parcel Decimal state, no quadratic scans, and no raw-list retention inside the reducer. At 2000 parcels the built-in `screen` probe measures ~47 ms and ~0.7 MB traced peak, inside the existing `bench` baseline envelope, and the screening path adds no per-item retained accumulator state.
