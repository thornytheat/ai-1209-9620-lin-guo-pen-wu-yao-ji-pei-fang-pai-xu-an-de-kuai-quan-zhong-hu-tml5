"""Public contracts for the zone (片区) screening facade.

The concrete contract definitions live in
:mod:`orchard_spray_rank.drift_nozzle_guard.contracts` because zone screening
is an extension of the wind-drift guard; this module re-exports them under the
domain package name for stable imports.
"""

from orchard_spray_rank.drift_nozzle_guard.contracts import (
    DISPOSITION_BLOCKED_ZONE,
    DISPOSITION_REJECTED_FUTURE,
    DISPOSITION_REJECTED_INACTIVE,
    DISPOSITION_REJECTED_INVALID,
    DISPOSITION_REJECTED_STALE,
    DISPOSITION_RETAINED,
    DISPOSITION_TRIMMED_EXTREME,
    ZONE_DECISIONS,
    ZONE_DECISION_ACCEPT_ALL,
    ZONE_DECISION_BLOCK_ZONE,
    ZONE_DECISION_TRIM_EXTREMES,
    ZoneScreenBatchReport,
    ZoneScreenPolicy,
    ZoneParcelVerdict,
    ZoneScreenReport,
)

__all__ = [
    "DISPOSITION_BLOCKED_ZONE",
    "DISPOSITION_REJECTED_FUTURE",
    "DISPOSITION_REJECTED_INACTIVE",
    "DISPOSITION_REJECTED_INVALID",
    "DISPOSITION_REJECTED_STALE",
    "DISPOSITION_RETAINED",
    "DISPOSITION_TRIMMED_EXTREME",
    "ZONE_DECISIONS",
    "ZONE_DECISION_ACCEPT_ALL",
    "ZONE_DECISION_BLOCK_ZONE",
    "ZONE_DECISION_TRIM_EXTREMES",
    "ZoneScreenBatchReport",
    "ZoneScreenPolicy",
    "ZoneParcelVerdict",
    "ZoneScreenReport",
]
