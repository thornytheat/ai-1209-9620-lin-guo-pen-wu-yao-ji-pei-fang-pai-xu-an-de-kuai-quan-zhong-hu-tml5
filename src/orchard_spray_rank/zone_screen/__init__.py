"""Zone (片区) screening facade.

The screening kernel lives in :mod:`orchard_spray_rank.drift_nozzle_guard`
(the module that already owns wind-drift gating and rule-version fencing).
This package exposes the same capability under the domain name used by the
orchard area-screening workflow:

* :class:`ZoneScreeningService` -- deterministic per-zone decision kernel
  (``accept_all`` / ``trim_extremes`` / ``block_zone``) with evidence.
* :class:`ZoneScreenSession` -- order-independent staging for split or
  shuffled re-report batches.
* :class:`ZoneScreenPolicy`, :class:`ZoneScreenReport`,
  :class:`ZoneScreenBatchReport`, :class:`ZoneParcelVerdict`.
"""

from .contracts import (
    DISPOSITION_BLOCKED_ZONE,
    DISPOSITION_REJECTED_FUTURE,
    DISPOSITION_REJECTED_INACTIVE,
    DISPOSITION_REJECTED_INVALID,
    DISPOSITION_REJECTED_STALE,
    DISPOSITION_RETAINED,
    DISPOSITION_TRIMMED_EXTREME,
    ZONE_DECISION_ACCEPT_ALL,
    ZONE_DECISION_BLOCK_ZONE,
    ZONE_DECISION_TRIM_EXTREMES,
    ZoneScreenBatchReport,
    ZoneScreenPolicy,
    ZoneParcelVerdict,
    ZoneScreenReport,
)
from .service import ZoneScreenSession, ZoneScreeningService

__all__ = [
    "DISPOSITION_BLOCKED_ZONE",
    "DISPOSITION_REJECTED_FUTURE",
    "DISPOSITION_REJECTED_INACTIVE",
    "DISPOSITION_REJECTED_INVALID",
    "DISPOSITION_REJECTED_STALE",
    "DISPOSITION_RETAINED",
    "DISPOSITION_TRIMMED_EXTREME",
    "ZONE_DECISION_ACCEPT_ALL",
    "ZONE_DECISION_BLOCK_ZONE",
    "ZONE_DECISION_TRIM_EXTREMES",
    "ZoneScreenBatchReport",
    "ZoneScreenPolicy",
    "ZoneParcelVerdict",
    "ZoneScreenReport",
    "ZoneScreenSession",
    "ZoneScreeningService",
]
