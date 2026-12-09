"""Public data contracts for orchard parcel spray-candidate intake."""

from dataclasses import dataclass, field
from typing import Dict, Mapping, Sequence, Tuple

FEATURE_KEYS: Tuple[str, ...] = (
    "canopy_lai",
    "leaf_wetness_pct",
    "relative_humidity_pct",
    "pest_pressure_idx",
)

INACTIVE_STATUSES: frozenset[str] = frozenset(
    {"fallow", "buffer_zone", "padded", "sensor_offline"}
)

DEFAULT_SENTINELS: Tuple[float, ...] = (-999.0, -9999.0, -32768.0)


@dataclass(frozen=True)
class ParcelObservation:
    """Single parcel telemetry and spray formulation candidate record."""

    parcel_id: str
    zone_id: str
    formulation_id: str
    forecast_epoch_s: int
    rule_version: str
    plot_status: str
    canopy_lai: float
    leaf_wetness_pct: float
    relative_humidity_pct: float
    pest_pressure_idx: float
    wind_speed_mps: float
    efficacy_feedback: float
    parcel_area_ha: float
    observation_seq: int = 0

    def canonical_key(self) -> Tuple[str, str, int, int, str]:
        """Deterministic sort key independent of arrival order."""
        return (
            self.parcel_id,
            self.formulation_id,
            self.forecast_epoch_s,
            self.observation_seq,
            self.zone_id,
        )

    def feature_map(self) -> Dict[str, float]:
        """Return ordered mapping of agronomic feature values."""
        return {
            "canopy_lai": float(self.canopy_lai),
            "leaf_wetness_pct": float(self.leaf_wetness_pct),
            "relative_humidity_pct": float(self.relative_humidity_pct),
            "pest_pressure_idx": float(self.pest_pressure_idx),
        }

    def to_dict(self) -> Dict[str, object]:
        """Serialize observation to a plain JSON-compatible dictionary."""
        return {
            "parcel_id": self.parcel_id,
            "zone_id": self.zone_id,
            "formulation_id": self.formulation_id,
            "forecast_epoch_s": self.forecast_epoch_s,
            "rule_version": self.rule_version,
            "plot_status": self.plot_status,
            "canopy_lai": self.canopy_lai,
            "leaf_wetness_pct": self.leaf_wetness_pct,
            "relative_humidity_pct": self.relative_humidity_pct,
            "pest_pressure_idx": self.pest_pressure_idx,
            "wind_speed_mps": self.wind_speed_mps,
            "efficacy_feedback": self.efficacy_feedback,
            "parcel_area_ha": self.parcel_area_ha,
            "observation_seq": self.observation_seq,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ParcelObservation":
        """Construct observation from untyped dictionary input."""
        return cls(
            parcel_id=str(payload["parcel_id"]),
            zone_id=str(payload.get("zone_id", "zone-alpha")),
            formulation_id=str(payload["formulation_id"]),
            forecast_epoch_s=int(payload["forecast_epoch_s"]),
            rule_version=str(payload.get("rule_version", "rule-v1")),
            plot_status=str(payload.get("plot_status", "active")),
            canopy_lai=float(payload["canopy_lai"]),
            leaf_wetness_pct=float(payload["leaf_wetness_pct"]),
            relative_humidity_pct=float(payload["relative_humidity_pct"]),
            pest_pressure_idx=float(payload["pest_pressure_idx"]),
            wind_speed_mps=float(payload.get("wind_speed_mps", 1.5)),
            efficacy_feedback=float(payload.get("efficacy_feedback", 0.5)),
            parcel_area_ha=float(payload.get("parcel_area_ha", 1.0)),
            observation_seq=int(payload.get("observation_seq", 0)),
        )


@dataclass(frozen=True)
class FeedPolicy:
    """Validation, masking, and temporal window constraints for parcel intake."""

    cutoff_epoch_s: int
    active_rule_version: str = "rule-v1"
    micro_batch_size: int = 4
    sentinel_values: Tuple[float, ...] = DEFAULT_SENTINELS
    inactive_statuses: frozenset[str] = INACTIVE_STATUSES
    min_area_ha: float = 1e-6


@dataclass(frozen=True)
class MaskedParcelBatch:
    """Canonicalized parcel batch accompanied by strict active-slot bitmasks."""

    observations: Tuple[ParcelObservation, ...]
    active_mask: Tuple[bool, ...]
    masked_reasons: Tuple[str, ...]
    gated_future_ids: Tuple[str, ...]
    active_count: int
    masked_count: int
    padded_count: int
    canonical_digest: str


@dataclass(frozen=True)
class ParcelSlicePlan:
    """Micro-batch slicing schedule generated from a masked parcel batch."""

    slices: Tuple[MaskedParcelBatch, ...] = field(default_factory=tuple)
    total_observations: int = 0
    active_total: int = 0
