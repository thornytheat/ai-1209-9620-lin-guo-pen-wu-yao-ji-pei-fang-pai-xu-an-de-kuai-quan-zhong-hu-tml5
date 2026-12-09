> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Orchard Spray Formulation Ranking (`orchard_spray_rank`)

Python 3.11 standard-library engine for precision variable-rate orchard spray formulation recommendation and ranking across heterogeneous parcel zones, featuring deterministic cross-parcel weight reduction, fallow/padding zero-contribution masking, meteorological drift gating, and SQLite WAL versioned checkpoint rollback.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m orchard_spray_rank.cli demo
PYTHONPATH=src python3 -m orchard_spray_rank.cli bench --items 400
PYTHONPATH=src python3 -m orchard_spray_rank.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m orchard_spray_rank.cli serve --host 0.0.0.0 --port 8000

# 4. Zone (片区) screening acceptance scenario: stale-plot self-rejection,
#    whole-zone drift block vs isolated-extreme trim, split/shuffle parity,
#    and screening time/memory metrics (emits JSON, exits non-zero on failure)
PYTHONPATH=src python3 -m orchard_spray_rank.cli screen
# Screen a JSON manifest (list / {"observations": [...]} / {"batches": [[...]]});
# add --commit to commit only the screened-retained parcels (--db-path for SQLite)
PYTHONPATH=src python3 -m orchard_spray_rank.cli screen --input zone_request.json --commit
```

## Architecture Overview

The codebase is organized as seven decoupled domain subpackages under `src/orchard_spray_rank/` wired through a strict acyclic dependency graph:

1. `parcel_plot_feed`: Parcel spray-candidate intake, canonical key ordering, fallow/buffer/padding masking, and future meteorological window cutoff enforcement.
2. `fallow_slot_zero`: Shifted-baseline canopy and humidity scaling, flat-plot zero-variance clamping, empty-bucket fallbacks, and strict zero-contribution isolation for masked slots.
3. `foliar_dose_reduce`: Extended-precision decimal sufficient-statistic accumulation, arbitrary micro-batch/shard tree reduction, and exact retraction cancellation.
4. `spray_weight_step`: Formulation ranking weight gradient accumulation, L2 norm clipping, decay scheduling, and generation-tagged accumulator clearing.
5. `drift_nozzle_guard`: Max-anchored log-domain wind-drift anomaly attenuation, extreme score overflow/underflow protection, and stale rule-version gating.
6. `agronomy_wal_ckpt`: SQLite WAL (`PRAGMA journal_mode=WAL`) ledger with `BEGIN IMMEDIATE` optimistic locking, idempotency deduplication, late-parcel efficacy feedback retraction, and rule version rollback.
7. `plot_revert_probe`: End-to-end equivalence verifier across single-item, micro-batch, full-batch, shuffled, padded, and multi-shard topologies plus `tracemalloc` linear memory profiling.

## Zone Screening (片区筛查)

The wind-drift guard additionally implements a deterministic per-zone screening decision (`DriftNozzleGuardService.screen_zone` / `screen_zones`, exposed through the `orchard_spray_rank.zone_screen` facade as `ZoneScreeningService`):

- **Independent per-parcel gates** — plots carrying a superseded `rule_version` (上一版准则), forecasts beyond the cutoff, inactive statuses, or invalid/sentinel wind sensors are rejected by their own disposition (`rejected_stale_version`, `rejected_future`, `rejected_inactive`, `rejected_invalid_telemetry`). One expired plot no longer fails the whole submission; the valid plots still rank.
- **Zone verdict with evidence** — over the gate-valid population of each `zone_id`:
  - `block_zone` (`coordinated_widespread_exceedance`): at least `zone_coordinated_min_exceed` (default 3) plots exceed `drift_wind_threshold_mps` (6.5 m/s) and the exceedance ratio is ≥ `zone_coordinated_exceed_ratio` (0.6) → the whole 片区 is held and creates no ledger shard; every valid plot is recorded as `blocked_zone` with the wind stats and rule basis.
  - `trim_extremes` (`isolated_extreme_trim`): otherwise, plots above `extreme_wind_mps` (default `wind_threshold + outlier_z_limit` = 10.0 m/s) are removed as extreme tail values; all calm/low-wind micro-climate plots are retained.
  - `accept_all`: no exceedance/extreme signature; every plot retained.
  - Every report carries per-parcel verdicts, wind min/median/mean/max, predicate flags, the configured thresholds, a human-readable rationale, and a content `plan_digest`. Decisions are persisted as `ZONE_SCREEN_*` audit events in the WAL ledger; blocked/trimmed/rejected parcels never enter `shard_journal` or the reduction digests.
- **Split / reorder consistency** — the verdict is a pure function of the canonicalized complete zone population. `commit_zone_screen` screens one payload; `commit_zone_screen_parts` screens the union of split batches once and commits each part's retained rows as chained shards; `open/stage/finalize_zone_screen_session` stages shuffled chunks with canonical-key deduplication. Because the reducer is order-independent exact Decimal sufficient statistics and the WAL recomputes weights from all committed shards, split batches, shuffled re-reports, session staging, and split ledger shards produce the same retained parcel set and ranking as one whole-batch submission (verified with zero score difference in `tests/test_zone_screen.py` and the `screen` scenario's parity block).
- **Performance** — screening is a single O(N) canonical pass plus per-zone sorted wind stats (O(N log N) worst case, O(N + Z) transient verdict state); the built-in `screen` scenario reports 2000 parcels at ~47 ms / ~0.7 MB traced peak versus the streaming `bench` baseline, with no new per-item retained state in the reducer.

Entry points:

- CLI: `orchard_spray_rank.cli screen` (built-in scenario + parity/perf self-check) or `screen --input request.json [--commit] [--db-path ...] [--output ...]`; aliases `zone-screen`, `screen-zones`, `area-screen`, `run`. `zone-bench --items N` reports screening latency/traced peak alongside the streaming `bench` baseline.
- HTTP: `POST /api/v1/zones/screen` (report only), `POST /api/v1/zones/commit-screen` (screen + commit retained + evidence; accepts `observations`, `zones`, or split `batches`), and the existing `POST /api/v1/rank/commit` accepts an opt-in `"zone_screen": true` flag. The default strict commit contract (stale parcel → `422 StaleRuleVersionError`) is unchanged.
- Config knobs live under `zone_screen` in `config/defaults.json` (`extreme_wind_mps`, `coordinated_exceed_ratio`, `coordinated_min_exceed`, `extreme_trim_max_ratio`, `extreme_trim_max_count`).

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18379` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18379/healthz
docker compose down --remove-orphans -v
```
