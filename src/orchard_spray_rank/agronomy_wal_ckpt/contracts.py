"""Contracts and transactional exceptions for the SQLite WAL formulation ledger."""

from dataclasses import dataclass

from orchard_spray_rank.foliar_dose_reduce.contracts import ParcelShardDigest
from orchard_spray_rank.spray_weight_step.contracts import FormulationWeights


class OptimisticLockConflictError(RuntimeError):
    """Raised when expected_lock_rev does not match the current ledger lock_rev."""


class IdempotencyPayloadMismatchError(ValueError):
    """Raised when an idempotency key is reused with a different shard payload."""


class RuleSnapshotNotFoundError(LookupError):
    """Raised when a target rule version snapshot cannot be found for rollback."""


class ShardNotFoundError(LookupError):
    """Raised when a shard referenced for retraction is absent or already retracted."""


@dataclass(frozen=True)
class LedgerHeadState:
    """Current active head metadata stored in the SQLite WAL ledger."""

    active_rule_version: str
    generation_id: int
    lock_rev: int
    committed_shard_count: int
    retracted_shard_count: int
    journal_mode: str
    updated_epoch_s: int


@dataclass(frozen=True)
class RuleVersionCheckpoint:
    """Persisted checkpoint snapshot for a formulation rule version and generation."""

    rule_version: str
    generation_id: int
    lock_rev: int
    parent_rule_version: str
    baseline_weights: FormulationWeights
    current_weights: FormulationWeights
    aggregate_digest: ParcelShardDigest
    created_epoch_s: int


@dataclass(frozen=True)
class CommitReceipt:
    """Confirmation returned after committing or deduplicating a parcel shard."""

    shard_id: str
    idempotency_key: str
    rule_version: str
    generation_id: int
    lock_rev: int
    deduplicated: bool
    weights_after: FormulationWeights
    aggregate_digest: ParcelShardDigest


@dataclass(frozen=True)
class RetractionReceipt:
    """Confirmation returned after retracting a late or erroneous parcel shard."""

    shard_id: str
    reason: str
    rule_version: str
    generation_id: int
    lock_rev: int
    weights_after: FormulationWeights
    aggregate_digest: ParcelShardDigest


@dataclass(frozen=True)
class RollbackReceipt:
    """Confirmation returned after rolling back active rules to a prior checkpoint."""

    target_rule_version: str
    previous_rule_version: str
    new_generation_id: int
    lock_rev: int
    restored_weights: FormulationWeights
    restored_digest: ParcelShardDigest
    cleared_stale_shard_count: int
