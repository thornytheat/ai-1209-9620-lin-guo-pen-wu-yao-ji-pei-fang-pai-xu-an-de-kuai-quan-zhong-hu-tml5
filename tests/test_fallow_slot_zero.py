"""Unit tests for shifted-baseline feature scaling and fallow zeroing."""

import math
import unittest

from orchard_spray_rank.fallow_slot_zero.contracts import ScalingConfig
from orchard_spray_rank.fallow_slot_zero.service import FallowSlotZeroService
from orchard_spray_rank.parcel_plot_feed.contracts import (
    FEATURE_KEYS,
    FeedPolicy,
    ParcelObservation,
)
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService


def _mk_obs(
    parcel_id: str,
    canopy_lai: float,
    humidity: float = 60.0,
    wind: float = 2.0,
    status: str = "active",
    area_ha: float = 1.5,
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=parcel_id,
        zone_id="zone-alpha",
        formulation_id="spinosad_sc",
        forecast_epoch_s=1765199500,
        rule_version="rule-v1",
        plot_status=status,
        canopy_lai=canopy_lai,
        leaf_wetness_pct=40.0,
        relative_humidity_pct=humidity,
        pest_pressure_idx=0.6,
        wind_speed_mps=wind,
        efficacy_feedback=0.8,
        parcel_area_ha=area_ha,
    )


class TestFallowSlotZero(unittest.TestCase):
    """Verifies large-offset variance stability, flat-plot guard, and zero masking."""

    def setUp(self) -> None:
        self.feed = ParcelPlotFeedService()
        self.scaler = FallowSlotZeroService()
        self.policy = FeedPolicy(cutoff_epoch_s=1765200000)
        self.cfg = ScalingConfig()

    def test_large_offset_variance_stability(self) -> None:
        offset = 1e10
        small_vals = [1.0, 2.0, 3.0, 4.0]
        shifted_vals = [offset + v for v in small_vals]
        stat_ref = self.scaler.estimate_feature_moment(small_vals, "canopy_lai")
        stat_shifted = self.scaler.estimate_feature_moment(shifted_vals, "canopy_lai")
        self.assertAlmostEqual(stat_shifted.variance, stat_ref.variance, places=9)
        self.assertAlmostEqual(stat_shifted.std_dev, stat_ref.std_dev, places=9)
        self.assertFalse(stat_shifted.flat_plot_guarded)

    def test_zero_variance_flat_plot_and_empty_bucket_guard(self) -> None:
        flat_obs = [_mk_obs("p-1", 3.5), _mk_obs("p-2", 3.5), _mk_obs("p-3", 3.5)]
        flat_batch = self.feed.ingest_batch(flat_obs, self.policy)
        scaled_flat = self.scaler.scale_batch(flat_batch, self.cfg)
        self.assertTrue(scaled_flat.moments["canopy_lai"].flat_plot_guarded)
        for slot in scaled_flat.slots:
            self.assertEqual(slot.scaled_features["canopy_lai"], 0.0)

        empty_obs = [_mk_obs("p-fallow", 3.5, status="fallow")]
        empty_batch = self.feed.ingest_batch(empty_obs, self.policy)
        scaled_empty = self.scaler.scale_batch(empty_batch, self.cfg)
        self.assertTrue(scaled_empty.moments["canopy_lai"].empty_bucket)
        self.assertEqual(scaled_empty.slots[0].confidence_weight, 0.0)

    def test_fallow_and_padded_slots_strict_zero_contribution(self) -> None:
        active_only = [
            _mk_obs("p-a", canopy_lai=2.0, humidity=55.0, area_ha=2.0),
            _mk_obs("p-b", canopy_lai=4.0, humidity=75.0, area_ha=3.0),
        ]
        with_noise = active_only + [
            _mk_obs("p-f1", canopy_lai=999.0, humidity=99.0, status="fallow", area_ha=50.0),
            _mk_obs("p-f2", canopy_lai=-500.0, humidity=10.0, status="buffer_zone", area_ha=50.0),
        ]
        with_noise = list(self.feed.pad_to_batch_size(with_noise, target_size=8))

        b_clean = self.feed.ingest_batch(active_only, self.policy)
        b_noisy = self.feed.ingest_batch(with_noise, self.policy)
        s_clean = self.scaler.scale_batch(b_clean, self.cfg)
        s_noisy = self.scaler.scale_batch(b_noisy, self.cfg)

        for key in FEATURE_KEYS:
            self.assertAlmostEqual(
                s_clean.moments[key].mean, s_noisy.moments[key].mean, places=12
            )
            self.assertAlmostEqual(
                s_clean.moments[key].variance, s_noisy.moments[key].variance, places=12
            )

        clean_by_id = {s.parcel_id: s for s in s_clean.slots}
        for slot in s_noisy.slots:
            if slot.is_active:
                self.assertAlmostEqual(
                    slot.confidence_weight, clean_by_id[slot.parcel_id].confidence_weight, places=12
                )
            else:
                self.assertEqual(slot.effective_area_weight, 0.0)
                self.assertEqual(slot.confidence_weight, 0.0)
                self.assertTrue(all(v == 0.0 for v in slot.scaled_features.values()))

    def test_extreme_suitability_confidence_no_overflow_or_underflow(self) -> None:
        high = self.scaler.stabilized_confidence_weights([2500.0, 2499.0, -2500.0], [True, True, True])
        low = self.scaler.stabilized_confidence_weights([-2500.0, -2501.0, -2600.0], [True, True, True])
        for dist in (high, low):
            self.assertTrue(all(math.isfinite(x) for x in dist))
            self.assertAlmostEqual(sum(dist), 1.0, places=12)

    def test_area_normalization_sums_to_one_over_active_only(self) -> None:
        obs = [
            _mk_obs("p-1", 2.0, area_ha=1.0),
            _mk_obs("p-2", 3.0, area_ha=3.0),
            _mk_obs("p-3", 4.0, status="fallow", area_ha=10.0),
        ]
        batch = self.feed.ingest_batch(obs, self.policy)
        scaled = self.scaler.scale_batch(batch, self.cfg)
        total_w = sum(s.effective_area_weight for s in scaled.slots)
        self.assertAlmostEqual(total_w, 1.0, places=12)

    def test_precomputed_moments_reuse(self) -> None:
        obs = [_mk_obs("p-1", 2.2), _mk_obs("p-2", 3.8)]
        batch = self.feed.ingest_batch(obs, self.policy)
        moments = self.scaler.estimate_batch_moments(batch, self.cfg)
        s1 = self.scaler.scale_batch(batch, self.cfg, precomputed_moments=moments)
        s2 = self.scaler.scale_batch(batch, self.cfg)
        self.assertEqual(
            [x.scaled_features for x in s1.slots],
            [x.scaled_features for x in s2.slots],
        )
        m_left = self.scaler.estimate_feature_moment([1e9 + 2.2], "canopy_lai")
        m_right = self.scaler.estimate_feature_moment([1e9 + 3.8], "canopy_lai")
        m_merged = self.scaler.merge_feature_moments(m_left, m_right)
        m_full = self.scaler.estimate_feature_moment([1e9 + 2.2, 1e9 + 3.8], "canopy_lai")
        self.assertAlmostEqual(m_merged.variance, m_full.variance, places=10)
        cov = self.scaler.summarize_mask_coverage(s1)
        self.assertAlmostEqual(cov["active_ratio"], 1.0, places=12)
