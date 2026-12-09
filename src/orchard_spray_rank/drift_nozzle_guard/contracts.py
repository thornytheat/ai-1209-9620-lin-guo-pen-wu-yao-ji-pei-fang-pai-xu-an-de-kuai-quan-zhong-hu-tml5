"""Contracts and domain exceptions for drift anomaly and version gating."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from orchard_spray_rank.parcel_plot_feed.contracts import ParcelObservation


class StaleRuleVersionError(ValueError):
    """Raised when an incoming parcel batch or shard carries an outdated rule version."""


class FutureWindowLeakError(ValueError):
    """Raised when telemetry exceeds the causal meteorological cutoff timestamp."""


# ---------------------------------------------------------------------------
# Zone (片区) screening decisions and per-parcel dispositions
# ---------------------------------------------------------------------------

#: Every plot in the zone is wind-healthy (no exceedance, no extreme tail).
ZONE_DECISION_ACCEPT_ALL = "accept_all"
#: Only a small isolated set of extreme wind plots is removed; the low-wind
#: micro-climate plots are retained and still rank.
ZONE_DECISION_TRIM_EXTREMES = "trim_extremes"
#: Coordinated area-wide drift signature (or an oversized extreme tail): the
#: whole zone report is held and none of its valid plots enter the ledger.
ZONE_DECISION_BLOCK_ZONE = "block_zone"

ZONE_DECISIONS: Tuple[str, ...] = (
    ZONE_DECISION_ACCEPT_ALL,
    ZONE_DECISION_TRIM_EXTREMES,
    ZONE_DECISION_BLOCK_ZONE,
)

#: Parcel passed every gate and is retained for ranking/commit.
DISPOSITION_RETAINED = "retained"
#: Carries a superseded rule version (上一版准则); rejected by itself only.
DISPOSITION_REJECTED_STALE = "rejected_stale_version"
#: Forecast window beyond the causal cutoff.
DISPOSITION_REJECTED_FUTURE = "rejected_future"
#: Fallow / buffer / padded / sensor-offline / non-active status.
DISPOSITION_REJECTED_INACTIVE = "rejected_inactive"
#: Missing/sentinel/non-finite wind or telemetry, or non-positive area.
DISPOSITION_REJECTED_INVALID = "rejected_invalid_telemetry"
#: Isolated extreme wind plot removed by the trim-extremes decision.
DISPOSITION_TRIMMED_EXTREME = "trimmed_extreme"
#: Valid plot held because its zone was judged as coordinated whole-area drift.
DISPOSITION_BLOCKED_ZONE = "blocked_zone"

PARCEL_DISPOSITIONS: Tuple[str, ...] = (
    DISPOSITION_RETAINED,
    DISPOSITION_REJECTED_STALE,
    DISPOSITION_REJECTED_FUTURE,
    DISPOSITION_REJECTED_INACTIVE,
    DISPOSITION_REJECTED_INVALID,
    DISPOSITION_TRIMMED_EXTREME,
    DISPOSITION_BLOCKED_ZONE,
)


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
    # Zone-level (片区) coordinated-drift / extreme-trim decision thresholds.
    zone_coordinated_exceed_ratio: float = 0.60
    zone_coordinated_min_exceed: int = 3
    zone_extreme_trim_max_ratio: float = 0.25
    zone_extreme_trim_max_count: int = 6
    zone_extreme_wind_mps: Optional[float] = None


@dataclass(frozen=True)
class ZoneScreenPolicy:
    """Thresholds governing the per-zone whole-block vs trim-extremes decision.

    The rule is a pure function of the complete canonicalized zone population,
    so splitting a zone into batches or re-reporting it in another order cannot
    change the decision or the retained parcel set.
    """

    wind_threshold_mps: float = 6.5
    extreme_wind_mps: float = 10.0
    coordinated_exceed_ratio: float = 0.60
    coordinated_min_exceed: int = 3
    extreme_trim_max_ratio: float = 0.25
    extreme_trim_max_count: int = 6
    min_candidate_count: int = 1

    @classmethod
    def from_guard_policy(
        cls, guard_policy: "DriftGuardPolicy", **overrides: Any
    ) -> "ZoneScreenPolicy":
        """Derive zone thresholds from the legacy drift guard policy."""
        extreme_cutoff = guard_policy.zone_extreme_wind_mps
        if extreme_cutoff is None:
            # Keep the historical outlier semantics: excess > outlier_z_limit
            # above the drift threshold flags an extreme spike.
            extreme_cutoff = guard_policy.wind_threshold_mps + guard_policy.outlier_z_limit
        values: Dict[str, Any] = {
            "wind_threshold_mps": guard_policy.wind_threshold_mps,
            "extreme_wind_mps": float(extreme_cutoff),
            "coordinated_exceed_ratio": guard_policy.zone_coordinated_exceed_ratio,
            "coordinated_min_exceed": int(guard_policy.zone_coordinated_min_exceed),
            "extreme_trim_max_ratio": guard_policy.zone_extreme_trim_max_ratio,
            "extreme_trim_max_count": int(guard_policy.zone_extreme_trim_max_count),
        }
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe threshold snapshot used as screening evidence."""
        return {
            "wind_threshold_mps": self.wind_threshold_mps,
            "extreme_wind_mps": self.extreme_wind_mps,
            "coordinated_exceed_ratio": self.coordinated_exceed_ratio,
            "coordinated_min_exceed": self.coordinated_min_exceed,
            "extreme_trim_max_ratio": self.extreme_trim_max_ratio,
            "extreme_trim_max_count": self.extreme_trim_max_count,
            "min_candidate_count": self.min_candidate_count,
        }


@dataclass(frozen=True)
class DriftVerdict:
    """Per-parcel gating and wind-drift attenuation outcome."""

    parcel_id: str
    accepted: bool
    reason: str
    drift_trust_weight: float
    outlier_attenuated: bool


@dataclass(frozen=True)
class ZoneParcelVerdict:
    """Per-parcel zone-screening disposition with the exact basis code."""

    parcel_id: str
    zone_id: str
    disposition: str
    reason: str
    wind_speed_mps: Optional[float]
    wind_excess_mps: float
    is_extreme: bool
    retained: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialize one parcel verdict to a JSON-compatible dictionary."""
        return {
            "parcel_id": self.parcel_id,
            "zone_id": self.zone_id,
            "disposition": self.disposition,
            "reason": self.reason,
            "wind_speed_mps": self.wind_speed_mps,
            "wind_excess_mps": self.wind_excess_mps,
            "is_extreme": self.is_extreme,
            "retained": self.retained,
        }


@dataclass(frozen=True)
class ZoneScreenReport:
    """Auditable screening result for one orchard zone (片区).

    ``retained_observations`` are the canonical-ordered parcels that may enter
    the ledger. Every other parcel is accounted for in ``verdicts`` with a
    machine-readable disposition and reason.
    """

    zone_id: str
    decision: str
    rationale: str
    rule_code: str
    total_count: int
    candidate_count: int
    retained_count: int
    stale_count: int
    future_count: int
    inactive_count: int
    invalid_count: int
    exceedance_count: int
    extreme_count: int
    exceedance_ratio: float
    extreme_ratio: float
    wind_min_mps: float
    wind_median_mps: float
    wind_mean_mps: float
    wind_max_mps: float
    coordinated_exceedance: bool
    isolated_extremes: bool
    trimmed_parcel_ids: Tuple[str, ...]
    blocked_parcel_ids: Tuple[str, ...]
    retained_parcel_ids: Tuple[str, ...]
    verdicts: Tuple[ZoneParcelVerdict, ...]
    retained_observations: Tuple[ParcelObservation, ...] = field(default_factory=tuple)
    policy: ZoneScreenPolicy = field(default_factory=ZoneScreenPolicy)
    evidence: Dict[str, Any] = field(default_factory=dict)
    plan_digest: str = ""

    def to_dict(self, include_observations: bool = True) -> Dict[str, Any]:
        """Serialize the zone report (observations included by default)."""
        payload: Dict[str, Any] = {
            "zone_id": self.zone_id,
            "decision": self.decision,
            "rationale": self.rationale,
            "rule_code": self.rule_code,
            "total_count": self.total_count,
            "candidate_count": self.candidate_count,
            "retained_count": self.retained_count,
            "stale_count": self.stale_count,
            "future_count": self.future_count,
            "inactive_count": self.inactive_count,
            "invalid_count": self.invalid_count,
            "exceedance_count": self.exceedance_count,
            "extreme_count": self.extreme_count,
            "exceedance_ratio": round(self.exceedance_ratio, 9),
            "extreme_ratio": round(self.extreme_ratio, 9),
            "wind_min_mps": self.wind_min_mps,
            "wind_median_mps": self.wind_median_mps,
            "wind_mean_mps": self.wind_mean_mps,
            "wind_max_mps": self.wind_max_mps,
            "coordinated_exceedance": self.coordinated_exceedance,
            "isolated_extremes": self.isolated_extremes,
            "trimmed_parcel_ids": list(self.trimmed_parcel_ids),
            "blocked_parcel_ids": list(self.blocked_parcel_ids),
            "retained_parcel_ids": list(self.retained_parcel_ids),
            "verdicts": [v.to_dict() for v in self.verdicts],
            "policy": self.policy.to_dict(),
            "evidence": self.evidence,
            "plan_digest": self.plan_digest,
        }
        if include_observations:
            payload["retained_observations"] = [o.to_dict() for o in self.retained_observations]
        return payload


@dataclass(frozen=True)
class ZoneScreenBatchReport:
    """Screening result spanning every zone present in one report payload."""

    rule_version: str
    generation_id: int
    zones: Tuple[ZoneScreenReport, ...]
    total_count: int
    retained_observations: Tuple[ParcelObservation, ...]
    retained_parcel_ids: Tuple[str, ...]
    quarantined_parcel_ids: Tuple[str, ...]
    decision_counts: Dict[str, int]
    plan_digest: str

    @property
    def zone_count(self) -> int:
        """Number of screened zones."""
        return len(self.zones)

    @property
    def blocked_zone_ids(self) -> Tuple[str, ...]:
        """Zones judged as whole-area coordinated drift."""
        return tuple(z.zone_id for z in self.zones if z.decision == ZONE_DECISION_BLOCK_ZONE)

    @property
    def trimmed_zone_ids(self) -> Tuple[str, ...]:
        """Zones where only isolated extreme plots were removed."""
        return tuple(z.zone_id for z in self.zones if z.decision == ZONE_DECISION_TRIM_EXTREMES)

    def zone(self, zone_id: str) -> Optional[ZoneScreenReport]:
        """Return the report for one zone or ``None`` when absent."""
        for report in self.zones:
            if report.zone_id == zone_id:
                return report
        return None

    def to_dict(self, include_observations: bool = True) -> Dict[str, Any]:
        """Serialize the multi-zone screening report."""
        return {
            "rule_version": self.rule_version,
            "generation_id": self.generation_id,
            "zone_count": self.zone_count,
            "total_count": self.total_count,
            "retained_count": len(self.retained_parcel_ids),
            "quarantined_count": len(self.quarantined_parcel_ids),
            "retained_parcel_ids": list(self.retained_parcel_ids),
            "quarantined_parcel_ids": list(self.quarantined_parcel_ids),
            "blocked_zone_ids": list(self.blocked_zone_ids),
            "trimmed_zone_ids": list(self.trimmed_zone_ids),
            "decision_counts": dict(sorted(self.decision_counts.items())),
            "plan_digest": self.plan_digest,
            "zones": [z.to_dict(include_observations=include_observations) for z in self.zones],
            "retained_observations": (
                [o.to_dict() for o in self.retained_observations] if include_observations else []
            ),
        }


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
