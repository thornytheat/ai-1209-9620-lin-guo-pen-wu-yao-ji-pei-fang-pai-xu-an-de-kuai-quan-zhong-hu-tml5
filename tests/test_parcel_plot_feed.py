"""Unit tests for orchard parcel spray-candidate intake and masking."""

import math
import unittest

from orchard_spray_rank.parcel_plot_feed.contracts import (
    FeedPolicy,
    ParcelObservation,
)
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService


def _obs(
    parcel_id: str,
    zone_id: str = "zone-north",
    formulation_id: str = "copper_hydroxide_wg",
    epoch_s: int = 1765199000,
    plot_status: str = "active",
    canopy_lai: float = 3.2,
    area_ha: float = 2.0,
    seq: int = 0,
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=parcel_id,
        zone_id=zone_id,
        formulation_id=formulation_id,
        forecast_epoch_s=epoch_s,
        rule_version="rule-v1",
        plot_status=plot_status,
        canopy_lai=canopy_lai,
        leaf_wetness_pct=45.0,
        relative_humidity_pct=65.0,
        pest_pressure_idx=0.65,
        wind_speed_mps=2.2,
        efficacy_feedback=0.80,
        parcel_area_ha=area_ha,
        observation_seq=seq,
    )


class TestParcelPlotFeed(unittest.TestCase):
    """Covers canonical sorting, fallow/padding/sentinel masking, and causal cutoff."""

    def setUp(self) -> None:
        self.svc = ParcelPlotFeedService()
        self.policy = FeedPolicy(cutoff_epoch_s=1765200000, micro_batch_size=2)

    def test_canonical_digest_order_invariance(self) -> None:
        a = _obs("p-02", seq=2)
        b = _obs("p-01", seq=1)
        c = _obs("p-03", seq=3)
        batch_forward = self.svc.ingest_batch([a, b, c], self.policy)
        batch_reverse = self.svc.ingest_batch([c, b, a], self.policy)
        self.assertEqual(batch_forward.canonical_digest, batch_reverse.canonical_digest)
        self.assertEqual(
            [o.parcel_id for o in batch_forward.observations],
            ["p-01", "p-02", "p-03"],
        )

    def test_fallow_buffer_and_padding_mask_isolation(self) -> None:
        items = [
            _obs("p-active", plot_status="active"),
            _obs("p-fallow", plot_status="fallow"),
            _obs("p-buffer", plot_status="buffer_zone"),
            _obs("p-offline", plot_status="sensor_offline"),
            _obs("p-zero-area", area_ha=0.0),
        ]
        padded = self.svc.pad_to_batch_size(items, target_size=8)
        batch = self.svc.ingest_batch(padded, self.policy)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.padded_count, 3)
        self.assertEqual(batch.masked_count, 7)
        rows = self.svc.active_feature_rows(batch)
        self.assertEqual(len(rows), 1)

    def test_sentinel_and_nonfinite_rejection(self) -> None:
        items = [
            _obs("p-ok", canopy_lai=2.8),
            _obs("p-sent", canopy_lai=-999.0),
            _obs("p-nan", canopy_lai=math.nan),
            _obs("p-inf", canopy_lai=math.inf),
        ]
        batch = self.svc.ingest_batch(items, self.policy)
        self.assertEqual(batch.active_count, 1)
        self.assertEqual(batch.masked_count, 3)
        self.assertTrue(all(r == "sentinel_or_nonfinite" for r, m in zip(batch.masked_reasons, batch.active_mask) if not m))

    def test_future_window_leakage_fence(self) -> None:
        items = [
            _obs("p-past", epoch_s=1765199999),
            _obs("p-edge", epoch_s=1765200000),
            _obs("p-future", epoch_s=1765200001),
        ]
        batch = self.svc.ingest_batch(items, self.policy)
        self.assertEqual(batch.active_count, 2)
        self.assertEqual(batch.gated_future_ids, ("p-future",))

    def test_micro_batch_slicing_preserves_counts(self) -> None:
        items = [_obs(f"p-{i:02d}", plot_status="fallow" if i % 2 == 1 else "active") for i in range(5)]
        batch = self.svc.ingest_batch(items, self.policy)
        plan = self.svc.slice_micro_batches(batch, micro_batch_size=2)
        self.assertEqual(len(plan.slices), 3)
        self.assertEqual(plan.total_observations, 5)
        self.assertEqual(plan.active_total, 3)
        self.assertEqual(sum(s.active_count for s in plan.slices), 3)

    def test_partition_by_zone_and_serialization_roundtrip(self) -> None:
        a = _obs("p-1", zone_id="zone-east")
        b = _obs("p-2", zone_id="zone-west")
        rehydrated = ParcelObservation.from_dict(a.to_dict())
        self.assertEqual(a, rehydrated)
        zones = self.svc.partition_by_zone([b, a], self.policy)
        self.assertEqual(list(zones.keys()), ["zone-east", "zone-west"])
        self.assertEqual(zones["zone-east"].active_count, 1)
