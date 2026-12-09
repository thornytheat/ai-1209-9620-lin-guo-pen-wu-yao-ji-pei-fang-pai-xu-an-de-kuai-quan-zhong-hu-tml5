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
- `serve --host H --port P`: Starts the `ThreadingHTTPServer` HTTP API.

## 3. HTTP Endpoints

| Method & Path | Description |
|---|---|
| `GET /healthz` | Liveness and active SQLite WAL rule-ledger status |
| `GET /routes` | Lists supported HTTP endpoints |
| `POST /api/v1/rank/commit` | Masks, normalizes, reduces, guards, and commits a parcel shard with `expected_lock_rev` and `idempotency_key` |
| `POST /api/v1/rank/retract` | Retracts a previously committed late-parcel shard and updates formulation weights |
| `POST /api/v1/rules/rollback` | Rolls back active rule weights to a target `rule_version` and increments `generation_id` |
| `GET /api/v1/rank/scores` | Returns current ranked formulations and ledger state |
