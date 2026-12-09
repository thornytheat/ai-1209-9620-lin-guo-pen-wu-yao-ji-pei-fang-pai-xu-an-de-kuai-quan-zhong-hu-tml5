"""Zone (片区) screening service facade.

The deterministic kernel and staging session are implemented by
:class:`orchard_spray_rank.drift_nozzle_guard.service.DriftNozzleGuardService`
and :class:`...ZoneScreenSession`; :class:`ZoneScreeningService` adds
workflow-friendly aliases under the zone-screening domain name.
"""

from orchard_spray_rank.drift_nozzle_guard.service import (
    DriftNozzleGuardService,
    ZoneScreenSession,
)


class ZoneScreeningService(DriftNozzleGuardService):
    """Area/zone screening service with workflow-friendly method aliases."""

    def screen(self, observations, policy=None, zone_id=None, zone_policy=None):
        """Screen one payload spanning one or more zones."""
        return self.screen_zones(observations, policy=policy, zone_policy=zone_policy)

    def screen_zone_batch(self, observations, policy=None, zone_policy=None):
        """Alias for :meth:`screen_zones`."""
        return self.screen_zones(observations, policy=policy, zone_policy=zone_policy)

    def screen_split_batches(self, parts, policy=None, zone_policy=None):
        """Screen the union of split batches as one consistent zone population."""
        return self.screen_zone_parts(parts, policy=policy, zone_policy=zone_policy)


__all__ = ["ZoneScreeningService", "ZoneScreenSession", "DriftNozzleGuardService"]
