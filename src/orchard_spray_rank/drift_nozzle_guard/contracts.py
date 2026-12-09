"""Contracts and domain exceptions for drift anomaly and version gating."""

from dataclasses import dataclass
from typing import Dict, Tuple

from orchard_spray_rank.parcel_plot_feed.contracts import ParcelObservation


class StaleRuleVersionError(ValueError):
    """Raised when an incoming parcel batch or shard carries an outdated rule version."""


class FutureWindowLeakError(ValueError):
    """Raised when telemetry exceeds the causal meteorological cutoff timestamp."""


@dataclass(frozen=True)
class DriftGuardPolicy:
    """Configuration for wind-drift attenuation, version fencing, and cutoff gating."""

    active_rule_version: str = "rule-v1"
    active_generation_id: int = 1
    cutoff_epoch_s: int = 1765200000
    wind_threshold_mps: float = 6.5
    outlier_z_limit: float = 3.5
    penalty_temperature: float = 1.25
    max_logit_span: float = 700.0
    min_trust_floor: float = 1e-4


@dataclass(frozen=True)
class DriftVerdict:
    """Per-parcel gating and wind-drift attenuation outcome."""

    parcel_id: str
    accepted: bool
    reason: str
    drift_trust_weight: float
    outlier_attenuated: bool


@dataclass(frozen=True)
class GuardReport:
    """Aggregated drift screening and version fence audit report."""

    rule_version: str
    generation_id: int
    accepted_observations: Tuple[ParcelObservation, ...]
    verdicts: Tuple[DriftVerdict, ...]
    rejected_stale_count: int
    rejected_future_count: int
    rejected_inactive_count: int
    attenuated_drift_count: int
    normalized_trust_weights: Dict[str, float]
