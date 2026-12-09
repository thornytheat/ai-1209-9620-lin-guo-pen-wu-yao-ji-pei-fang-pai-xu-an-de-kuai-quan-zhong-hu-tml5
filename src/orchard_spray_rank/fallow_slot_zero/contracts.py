"""Public contracts for masked feature scaling and flat-plot variance guarding."""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class ScalingConfig:
    """Numerical safety bounds for shifted-baseline normalization and confidence weights."""

    variance_floor: float = 1e-9
    suitability_temperature: float = 1.25
    max_logit_span: float = 700.0
    area_normalize: bool = True


@dataclass(frozen=True)
class FeatureMomentStats:
    """Shifted-baseline summary moments for a single agronomic feature."""

    feature_key: str
    active_count: int
    anchor_offset: float
    mean: float
    variance: float
    std_dev: float
    flat_plot_guarded: bool
    empty_bucket: bool


@dataclass(frozen=True)
class NormalizedParcelSlot:
    """Scaled parcel observation with strict zero-contribution guarantees when masked."""

    parcel_id: str
    zone_id: str
    formulation_id: str
    forecast_epoch_s: int
    rule_version: str
    is_active: bool
    effective_area_weight: float
    scaled_features: Dict[str, float]
    raw_suitability_score: float
    confidence_weight: float
    efficacy_feedback: float


@dataclass(frozen=True)
class ScaledParcelBatch:
    """Batch of normalized parcel slots paired with estimated feature moments."""

    slots: Tuple[NormalizedParcelSlot, ...]
    moments: Dict[str, FeatureMomentStats]
    active_count: int
    masked_count: int
    generation_id: int
