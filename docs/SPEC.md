# Data & API Specification — `orchard_spray_rank`

## 1. Core Contracts

### ParcelObservation
| Field | Type | Description |
|---|---|---|
| `parcel_id` | `str` | Unique orchard parcel identifier |
| `zone_id` | `str` | Orchard micro-climate zone shard identifier |
| `formulation_id` | `str` | Candidate spray formulation identifier |
| `forecast_epoch_s` | `int` | Observation or weather window timestamp (UTC seconds) |
| `rule_version` | `str` | Formulation rule schema tag (e.g. `rule-v1`) |
| `plot_status` | `str` | `active`, `fallow`, `buffer_zone`, `padded`, or `sensor_offline` |
| `canopy_lai` | `float` | Canopy leaf-area index |
| `leaf_wetness_pct` | `float` | Leaf surface wetness percentage |
| `relative_humidity_pct` | `float` | Ambient relative humidity percentage |
| `pest_pressure_idx` | `float` | Observed pest pressure index |
| `wind_speed_mps` | `float` | Local wind speed in meters per second |
| `efficacy_feedback` | `float` | Observed or baseline spray efficacy score in `[0.0, 1.0]` |
| `parcel_area_ha` | `float` | Parcel area weight in hectares (`> 0` for active plots) |
| `observation_seq` | `int` | Deterministic tie-breaker sequence number |

### RuleCheckpoint & Optimistic Lock
- `lock_rev` (`int`): Monotonically incremented on every committed shard, retraction, or rollback inside SQLite `BEGIN IMMEDIATE`.
- `generation_id` (`int`): Incremented on every rule activation or rollback; downstream accumulators reject states whose `generation_id` mismatches the active ledger generation.
- `idempotency_key` (`str`): Unique commit key; identical key + matching payload digest returns a deduplicated receipt without re-applying deltas, while identical key + differing payload digest raises an idempotency mismatch error.

## 2. CLI Subcommands

- `demo`: Runs an end-to-end orchard formulation ranking scenario including fallow masking, late-parcel retraction, and rule version rollback, emitting JSON.
- `bench --items N`: Executes streaming parity and `tracemalloc` linear-memory profiling over `N` parcel records, emitting JSON metrics.
- `fault-replay`: Replays stale-version commits, future-timestamp windows, optimistic lock conflicts, duplicate idempotency keys, and extreme wind-drift spikes, emitting JSON verification status.
- `screen` / `zone-screen`: Runs the deterministic zone-screening acceptance scenario (three verdict archetypes, stale self-rejection, split/shuffle/session parity, and screening time/memory metrics) and emits JSON; exit code is non-zero when any invariant fails.
- `screen --input PATH [--commit] [--db-path PATH] [--output PATH]`: Screens a JSON manifest shaped as a bare observation list, `{"observations": [...]}`, `{"zones": {"zone-id": [...]}}`, or split `{"batches": [[...], ...]}`. Without `--commit` returns the `ZoneScreenBatchReport`; with `--commit` commits only retained parcels through the WAL ledger (split `batches` use `commit_zone_screen_parts`).
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` HTTP API.

## 2.1 Zone Screening Contracts

`ZoneScreenPolicy` (thresholds, sourced from the `zone_screen` config block):
| Field | Default | Meaning |
|---|---|---|
| `wind_threshold_mps` | `6.5` | Drift exceedance line (from `drift_wind_threshold_mps`) |
| `extreme_wind_mps` | `10.0` | Extreme-tail line (`wind_threshold + outlier_z_limit` when unset) |
| `coordinated_exceed_ratio` | `0.60` | Minimum share of gate-valid plots above the drift line for a whole-zone block |
| `coordinated_min_exceed` | `3` | Minimum count of exceeding plots for a whole-zone block |
| `extreme_trim_max_ratio` / `extreme_trim_max_count` | `0.25` / `6` | Evidence caps describing an isolated extreme tail |

Decisions (`ZoneScreenReport.decision`): `accept_all`, `trim_extremes` (remove exactly the plots with `wind_speed_mps > extreme_wind_mps`), `block_zone` (coordinated exceedance signature; every gate-valid plot dispositioned `blocked_zone`). Per-parcel dispositions: `retained`, `rejected_stale_version`, `rejected_future`, `rejected_inactive`, `rejected_invalid_telemetry`, `trimmed_extreme`, `blocked_zone`.

A `ZoneScreenReport` carries counts, wind `min/median/mean/max`, ratio predicates, `trimmed_parcel_ids`, `blocked_parcel_ids`, canonical `retained_parcel_ids`/`retained_observations`, per-parcel `ZoneParcelVerdict`s, an `evidence` basis object, and an order-independent `plan_digest`. `ZoneScreenBatchReport` aggregates all zones of a payload and exposes `blocked_zone_ids` / `trimmed_zone_ids`. The kernel sorts inputs by `ParcelObservation.canonical_key()` and evaluates only fixed thresholds, so the report for the union of split batches equals the whole-batch report (`screen_zone_parts` / `ZoneScreenSession.finalize`).

Coordinator entry points: `screen_zone_report(observations, cutoff_epoch_s=None)`, `commit_zone_screen(...)`, `commit_zone_screen_parts(parts, ...)`, and `open/stage/finalize/close_zone_screen_session(...)`. Screening decisions are written to `audit_events` as `ZONE_SCREEN_ACCEPT` / `ZONE_SCREEN_TRIM` / `ZONE_SCREEN_BLOCK`; rejected, trimmed, and blocked parcels are filtered before `accumulate_raw_batch` and therefore never appear in `shard_journal` or checkpoint digests.

## 3. HTTP Endpoints

| Method & Path | Description |
|---|---|
| `GET /healthz` | Liveness and active SQLite WAL rule-ledger status |
| `GET /routes` | Lists supported HTTP endpoints |
| `POST /api/v1/rank/commit` | Masks, normalizes, reduces, guards, and commits a parcel shard with `expected_lock_rev` and `idempotency_key`; default strict version/future fencing preserves the `422` contract, and `"zone_screen": true` opt-in routes through tolerant zone screening |
| `POST /api/v1/rank/retract` | Retracts a previously committed late-parcel shard and updates formulation weights |
| `POST /api/v1/rules/rollback` | Rolls back active rule weights to a target `rule_version` and increments `generation_id` |
| `GET /api/v1/rank/scores` | Returns current ranked formulations and ledger state |
| `POST /api/v1/zones/screen` | Runs zone screening over `observations`/`zones` and returns the full report without ledger mutation |
| `POST /api/v1/zones/commit-screen` | Screens and commits only retained parcels; accepts `observations`, `zones`, or split `batches`; persists `ZONE_SCREEN_*` evidence events and returns the report plus commit receipts and rankings |
