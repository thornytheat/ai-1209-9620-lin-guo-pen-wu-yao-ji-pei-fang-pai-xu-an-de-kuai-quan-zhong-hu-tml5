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

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18379` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18379/healthz
docker compose down --remove-orphans -v
```
