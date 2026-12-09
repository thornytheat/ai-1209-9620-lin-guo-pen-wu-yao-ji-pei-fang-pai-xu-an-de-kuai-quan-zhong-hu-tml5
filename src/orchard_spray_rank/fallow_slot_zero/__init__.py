"""Canopy and humidity feature scaling, fallow-slot zeroing, and flat-plot variance guard."""

from .contracts import (
    FeatureMomentStats,
    NormalizedParcelSlot,
    ScaledParcelBatch,
    ScalingConfig,
)
from .service import FallowSlotZeroService

__all__ = [
    "FallowSlotZeroService",
    "FeatureMomentStats",
    "NormalizedParcelSlot",
    "ScaledParcelBatch",
    "ScalingConfig",
]
