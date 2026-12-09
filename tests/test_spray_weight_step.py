"""Unit tests for formulation ranking weight updates and rollback isolation."""

import math
import unittest

from orchard_spray_rank.fallow_slot_zero.contracts import ScalingConfig
from orchard_spray_rank.fallow_slot_zero.service import FallowSlotZeroService
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService
from orchard_spray_rank.spray_weight_step.contracts import (
    FormulationWeights,
    OptimizerPolicy,
)
from orchard_spray_rank.spray_weight_step.service import SprayWeightStepService


def _obs(
    pid: str,
    fid: str,
    eff: float,
    status: str = "active",
    rule_version: str = "rule-v1",
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=pid,
        zone_id="zone-a",
        formulation_id=fid,
        forecast_epoch_s=1765199000,
        rule_version=rule_version,
        plot_status=status,
        canopy_lai=3.0,
        leaf_wetness_pct=40.0,
        relative_humidity_pct=60.0,
        pest_pressure_idx=0.7,
        wind_speed_mps=2.0,
        efficacy_feedback=eff,
        parcel_area_ha=2.0,
    )


class TestSprayWeightStep(unittest.TestCase):
    """Covers gradient clipping, fallow zero-grad, rollback buffer clearing, and ranking."""

    def setUp(self) -> None:
        self.feed = ParcelPlotFeedService()
        self.scaler = FallowSlotZeroService()
        self.reducer = FoliarDoseReduceService()
        self.opt = SprayWeightStepService()
        self.policy = FeedPolicy(cutoff_epoch_s=1765200000)
        self.opt_policy = OptimizerPolicy(gradient_clip_l2=0.5, learning_rate=0.2, weight_decay=0.05)

    def test_gradient_accumulation_order_and_fallow_isolation(self) -> None:
        active = [
            _obs("p-1", "copper_hydroxide_wg", 0.90),
            _obs("p-2", "spinosad_sc", 0.40),
        ]
        with_fallow = active + [
            _obs("p-3", "abamectin_ec", 1.0, status="fallow"),
            _obs("p-4", "potassium_phosphite_sl", 1.0, status="buffer_zone"),
        ]
        b_clean = self.feed.ingest_batch(active, self.policy)
        b_fallow = self.feed.ingest_batch(with_fallow, self.policy)
        s_clean = self.scaler.scale_batch(b_clean, ScalingConfig(), generation_id=1)
        s_fallow = self.scaler.scale_batch(b_fallow, ScalingConfig(), generation_id=1)

        acc_clean = self.opt.accumulate_scaled_slot_grads(
            self.opt.zero_grad_accumulator("rule-v1", 1), s_clean
        )
        acc_fallow = self.opt.accumulate_scaled_slot_grads(
            self.opt.zero_grad_accumulator("rule-v1", 1), s_fallow
        )
        self.assertEqual(acc_clean.grad_by_formulation, acc_fallow.grad_by_formulation)

    def test_l2_gradient_clipping_and_weight_bounds(self) -> None:
        weights = self.opt.initial_weights("rule-v1", 1, self.opt_policy)
        acc = self.opt.zero_grad_accumulator("rule-v1", 1)
        extreme_obs = [_obs("p-x", "spinosad_sc", 1000.0)]
        scaled = self.scaler.scale_batch(
            self.feed.ingest_batch(extreme_obs, self.policy), ScalingConfig(), generation_id=1
        )
        acc = self.opt.accumulate_scaled_slot_grads(acc, scaled)
        next_w = self.opt.apply_step(weights, acc, self.opt_policy)
        vel_norm = math.sqrt(sum(v * v for v in next_w.velocity.values()))
        self.assertLessEqual(vel_norm, self.opt_policy.gradient_clip_l2 + 1e-9)

    def test_stale_generation_accumulator_rejected(self) -> None:
        weights = self.opt.initial_weights("rule-v1", generation_id=3, policy=self.opt_policy)
        stale_acc = self.opt.zero_grad_accumulator("rule-v1", generation_id=2)
        with self.assertRaises(ValueError):
            self.opt.apply_step(weights, stale_acc, self.opt_policy)

    def test_rollback_reset_clears_velocity_and_rebinds_generation(self) -> None:
        dirty = FormulationWeights(
            rule_version="rule-v1",
            generation_id=1,
            step_index=4,
            weights={"copper_hydroxide_wg": 1.25, "spinosad_sc": 0.92},
            velocity={"copper_hydroxide_wg": 0.45, "spinosad_sc": -0.31},
        )
        clean_w, fresh_acc = self.opt.reset_for_rollback(dirty, new_generation_id=5)
        self.assertEqual(clean_w.generation_id, 5)
        self.assertEqual(clean_w.velocity["copper_hydroxide_wg"], 0.0)
        self.assertEqual(fresh_acc.generation_id, 5)
        self.assertEqual(fresh_acc.active_parcel_count, 0)

    def test_deterministic_ranking_order_with_tie_break(self) -> None:
        weights = FormulationWeights(
            rule_version="rule-v1",
            generation_id=1,
            step_index=1,
            weights={"spinosad_sc": 1.2, "abamectin_ec": 1.2, "copper_hydroxide_wg": 0.9},
        )
        digest = self.reducer.tree_reduce_shards([], "rule-v1", 1)
        reduced = self.reducer.summarize_state(digest)
        ranking = self.opt.rank_formulations(weights, reduced)
        self.assertEqual(
            [r.formulation_id for r in ranking],
            ["abamectin_ec", "spinosad_sc", "copper_hydroxide_wg"],
        )

    def test_merge_accumulators_associative_across_shards(self) -> None:
        b1 = self.feed.ingest_batch([_obs("p-1", "copper_hydroxide_wg", 0.85)], self.policy)
        b2 = self.feed.ingest_batch([_obs("p-2", "spinosad_sc", 0.65)], self.policy)
        s1 = self.scaler.scale_batch(b1, ScalingConfig(), generation_id=1)
        s2 = self.scaler.scale_batch(b2, ScalingConfig(), generation_id=1)
        a1 = self.opt.accumulate_scaled_slot_grads(self.opt.zero_grad_accumulator("rule-v1", 1), s1)
        a2 = self.opt.accumulate_scaled_slot_grads(self.opt.zero_grad_accumulator("rule-v1", 1), s2)
        m12 = self.opt.merge_accumulators(a1, a2)
        m21 = self.opt.merge_accumulators(a2, a1)
        self.assertEqual(m12.grad_by_formulation, m21.grad_by_formulation)
