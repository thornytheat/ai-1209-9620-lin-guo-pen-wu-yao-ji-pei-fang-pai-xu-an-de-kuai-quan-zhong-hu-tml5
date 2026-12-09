"""Unit tests for wind-drift anomaly gating, overflow protection, and version fence."""

import math
import unittest

from orchard_spray_rank.drift_nozzle_guard.contracts import (
    DriftGuardPolicy,
    FutureWindowLeakError,
    StaleRuleVersionError,
)
from orchard_spray_rank.drift_nozzle_guard.service import DriftNozzleGuardService
from orchard_spray_rank.fallow_slot_zero.contracts import ScalingConfig
from orchard_spray_rank.fallow_slot_zero.service import FallowSlotZeroService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService


def _obs(
    pid: str,
    wind: float = 2.5,
    rule_version: str = "rule-v2",
    epoch_s: int = 1765199500,
    status: str = "active",
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=pid,
        zone_id="zone-north",
        formulation_id="spinosad_sc",
        forecast_epoch_s=epoch_s,
        rule_version=rule_version,
        plot_status=status,
        canopy_lai=3.0,
        leaf_wetness_pct=45.0,
        relative_humidity_pct=65.0,
        pest_pressure_idx=0.70,
        wind_speed_mps=wind,
        efficacy_feedback=0.80,
        parcel_area_ha=2.0,
    )


class TestDriftNozzleGuard(unittest.TestCase):
    """Covers extreme drift weight stabilization, stale rule fence, and future cutoff."""

    def setUp(self) -> None:
        self.guard = DriftNozzleGuardService()
        self.policy = DriftGuardPolicy(
            active_rule_version="rule-v2",
            active_generation_id=2,
            cutoff_epoch_s=1765200000,
            wind_threshold_mps=6.5,
            outlier_z_limit=3.5,
        )

    def test_extreme_turbulence_weight_overflow_underflow(self) -> None:
        weights_hi = self.guard.stabilized_trust_distribution([1800.0, 1799.0, -1800.0])
        weights_lo = self.guard.stabilized_trust_distribution([-1800.0, -1805.0, -2500.0])
        for dist in (weights_hi, weights_lo):
            self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in dist))
            self.assertAlmostEqual(sum(dist), 1.0, places=12)

    def test_wind_drift_outlier_attenuation(self) -> None:
        calm = _obs("p-calm", wind=2.0)
        gust = _obs("p-gust", wind=14.0)
        report = self.guard.screen_observations([calm, gust], self.policy)
        self.assertEqual(report.attenuated_drift_count, 1)
        self.assertGreater(
            report.normalized_trust_weights["p-calm"],
            report.normalized_trust_weights["p-gust"],
        )
        shear = self.guard.summarize_zone_wind_shear([calm, gust], self.policy)
        self.assertAlmostEqual(shear["zone-north"]["shear_span_mps"], 12.0, places=9)
        counts = self.guard.quarantine_counts(report)
        self.assertEqual(counts["accepted"], 2)

    def test_stale_calibration_version_fence(self) -> None:
        stale = _obs("p-stale", rule_version="rule-v1")
        with self.assertRaises(StaleRuleVersionError):
            self.guard.screen_observations([stale], self.policy, strict_version=True)

        quarantined = self.guard.screen_observations([stale, _obs("p-ok")], self.policy, strict_version=False)
        self.assertEqual(quarantined.rejected_stale_count, 1)
        self.assertEqual(len(quarantined.accepted_observations), 1)

    def test_future_shard_timestamp_gated(self) -> None:
        future = _obs("p-future", epoch_s=1765200500)
        with self.assertRaises(FutureWindowLeakError):
            self.guard.screen_observations([future], self.policy, strict_future=True)

        quarantined = self.guard.screen_observations([future, _obs("p-ok")], self.policy, strict_future=False)
        self.assertEqual(quarantined.rejected_future_count, 1)

    def test_validate_shard_version_blocks_stale_generation(self) -> None:
        with self.assertRaises(StaleRuleVersionError):
            self.guard.validate_shard_version("rule-v2", 1, self.policy)
        self.guard.validate_shard_version("rule-v2", 2, self.policy)

    def test_attenuate_scaled_batch_preserves_masked_zeros(self) -> None:
        feed = ParcelPlotFeedService()
        scaler = FallowSlotZeroService()
        obs = [_obs("p-ok", wind=2.0), _obs("p-fallow", wind=20.0, status="fallow")]
        batch = feed.ingest_batch(obs, FeedPolicy(cutoff_epoch_s=1765200000, active_rule_version="rule-v2"))
        scaled = scaler.scale_batch(batch, ScalingConfig(), generation_id=2)
        report = self.guard.screen_observations(obs, self.policy)
        att = self.guard.attenuate_scaled_batch(scaled, report.normalized_trust_weights, self.policy)
        fallow_slot = next(s for s in att.slots if not s.is_active)
        self.assertEqual(fallow_slot.effective_area_weight, 0.0)
        self.assertEqual(fallow_slot.confidence_weight, 0.0)
