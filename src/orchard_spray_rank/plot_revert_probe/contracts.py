"""Contracts for topology parity auditing, fault replay, and memory probing."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ParityTopologyResult:
    """Comparison outcome of one execution topology against the full-batch baseline."""

    topology_name: str
    weights_match: bool
    ranking_match: bool
    max_weight_diff: float
    max_score_diff: float
    active_count: int


@dataclass(frozen=True)
class ParityAuditReport:
    """Comprehensive equivalence verification report across execution topologies."""

    all_passed: bool
    reference_weights: Dict[str, float]
    reference_ranking: Tuple[str, ...]
    topology_results: Tuple[ParityTopologyResult, ...]
    padded_equivalence: bool
    retraction_equivalence: bool
    rollback_isolation_passed: bool


@dataclass(frozen=True)
class MemoryBenchReport:
    """Streaming memory and latency benchmark output via tracemalloc."""

    item_count: int
    peak_traced_bytes: int
    retained_state_bytes: int
    bytes_per_item: float
    elapsed_ms: float
    items_per_sec: float
    bucket_count: int
    linear_bounded: bool


@dataclass(frozen=True)
class FaultReplayReport:
    """Deterministic fault-replay verification report across failure modes."""

    stale_version_blocked: bool
    future_window_blocked: bool
    optimistic_lock_blocked: bool
    idempotency_deduplicated: bool
    idempotency_mismatch_blocked: bool
    extreme_drift_bounded: bool
    all_passed: bool
