"""Unit tests for cross-parcel extended-precision feature reduction."""

from decimal import Decimal
import random
import unittest

from orchard_spray_rank.foliar_dose_reduce.contracts import (
    DecimalAccumulatorState,
    ParcelShardDigest,
)
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService


def _parcel(
    pid: str,
    zone: str,
    fid: str,
    lai: float,
    eff: float = 0.75,
    area: float = 1.5,
    status: str = "active",
    seq: int = 0,
) -> ParcelObservation:
    return ParcelObservation(
        parcel_id=pid,
        zone_id=zone,
        formulation_id=fid,
        forecast_epoch_s=1765199000,
        rule_version="rule-v1",
        plot_status=status,
        canopy_lai=lai,
        leaf_wetness_pct=42.0 + seq * 0.5,
        relative_humidity_pct=62.0 + seq * 0.3,
        pest_pressure_idx=0.55 + seq * 0.02,
        wind_speed_mps=2.5,
        efficacy_feedback=eff,
        parcel_area_ha=area,
        observation_seq=seq,
    )


class TestFoliarDoseReduce(unittest.TestCase):
    """Covers order invariance, tree reduction, shard retraction, and serialization."""

    def setUp(self) -> None:
        self.feed = ParcelPlotFeedService()
        self.reducer = FoliarDoseReduceService()
        self.policy = FeedPolicy(cutoff_epoch_s=1765200000)

    def test_order_and_shard_partition_equivalence(self) -> None:
        parcels = [
            _parcel(f"p-{i:02d}", f"zone-{i % 3}", "copper_hydroxide_wg" if i % 2 == 0 else "spinosad_sc", 2.0 + i * 0.17, seq=i)
            for i in range(12)
        ]
        full_batch = self.feed.ingest_batch(parcels, self.policy)
        full_digest = self.reducer.accumulate_raw_batch(full_batch, "full", "rule-v1", 1)

        shuffled = list(parcels)
        random.Random(31).shuffle(shuffled)
        shuf_batch = self.feed.ingest_batch(shuffled, self.policy, sort_canonical=False)
        shuf_shards = [
            self.reducer.accumulate_raw_batch(slc, f"s-{idx}", "rule-v1", 1)
            for idx, slc in enumerate(self.feed.slice_micro_batches(shuf_batch, 3).slices)
        ]
        tree_digest = self.reducer.tree_reduce_shards(shuf_shards, "rule-v1", 1)

        self.assertEqual(full_digest.canonical_checksum, tree_digest.canonical_checksum)
        ref_state = self.reducer.summarize_state(full_digest)
        tree_state = self.reducer.summarize_state(tree_digest)
        self.assertEqual(ref_state.formulation_summaries, tree_state.formulation_summaries)

    def test_large_offset_parallel_accumulator_merge(self) -> None:
        base = 1e9
        vals = [base + 0.11, base + 0.49, base + 0.93, base + 1.37]
        accs = [
            DecimalAccumulatorState(count=1, anchor=Decimal(str(v)))
            for v in vals
        ]
        left_right = self.reducer.merge_scalar_acc(
            self.reducer.merge_scalar_acc(accs[0], accs[1]),
            self.reducer.merge_scalar_acc(accs[2], accs[3]),
        )
        right_left = self.reducer.merge_scalar_acc(
            accs[3],
            self.reducer.merge_scalar_acc(accs[2], self.reducer.merge_scalar_acc(accs[1], accs[0])),
        )
        self.assertEqual(left_right, right_left)

    def test_subtract_shard_exact_retraction_parity(self) -> None:
        p1 = [_parcel("p-1", "z1", "copper_hydroxide_wg", 2.4, eff=0.70, area=2.0, seq=1)]
        p2 = [_parcel("p-2", "z2", "copper_hydroxide_wg", 4.6, eff=0.92, area=3.0, seq=2)]
        p3 = [_parcel("p-3", "z3", "spinosad_sc", 3.1, eff=0.81, area=1.5, seq=3)]

        d1 = self.reducer.accumulate_raw_batch(self.feed.ingest_batch(p1, self.policy), "z1", "rule-v1", 1)
        d2 = self.reducer.accumulate_raw_batch(self.feed.ingest_batch(p2, self.policy), "z2", "rule-v1", 1)
        d3 = self.reducer.accumulate_raw_batch(self.feed.ingest_batch(p3, self.policy), "z3", "rule-v1", 1)

        all_three = self.reducer.tree_reduce_shards([d1, d2, d3], "rule-v1", 1)
        after_retract = self.reducer.subtract_shard(all_three, d2)
        only_one_three = self.reducer.tree_reduce_shards([d1, d3], "rule-v1", 1)

        s_ret = self.reducer.summarize_state(after_retract)
        s_ref = self.reducer.summarize_state(only_one_three)
        self.assertEqual(s_ret.total_active_count, s_ref.total_active_count)
        self.assertAlmostEqual(s_ret.total_area_ha, s_ref.total_area_ha, places=12)
        for a, b in zip(s_ret.formulation_summaries, s_ref.formulation_summaries):
            self.assertAlmostEqual(a.weighted_efficacy, b.weighted_efficacy, places=12)
            self.assertAlmostEqual(a.dose_priority_index, b.dose_priority_index, places=12)

    def test_empty_and_all_fallow_shard_reduction(self) -> None:
        fallow_only = [_parcel("p-f", "z1", "abamectin_ec", 3.0, status="fallow")]
        d = self.reducer.accumulate_raw_batch(self.feed.ingest_batch(fallow_only, self.policy), "z1", "rule-v1", 1)
        self.assertEqual(d.active_count, 0)
        moments = self.reducer.to_feature_moments(d)
        self.assertTrue(moments["canopy_lai"].empty_bucket)

    def test_digest_json_roundtrip_preserves_decimal_precision(self) -> None:
        p = [_parcel("p-1", "z1", "potassium_phosphite_sl", 3.1415926535, seq=1)]
        d = self.reducer.accumulate_raw_batch(self.feed.ingest_batch(p, self.policy), "z1", "rule-v1", 1)
        restored = ParcelShardDigest.from_dict(d.to_dict())
        self.assertEqual(d.canonical_checksum, restored.canonical_checksum)
        self.assertEqual(d.total_area_ha, restored.total_area_ha)

    def test_mismatched_version_rejected_during_tree_reduce(self) -> None:
        p = [_parcel("p-1", "z1", "spinosad_sc", 2.5)]
        b = self.feed.ingest_batch(p, self.policy)
        d1 = self.reducer.accumulate_raw_batch(b, "z1", "rule-v1", 1)
        d2 = self.reducer.accumulate_raw_batch(b, "z2", "rule-v2", 1)
        with self.assertRaises(ValueError):
            self.reducer.tree_reduce_shards([d1, d2], "rule-v1", 1)
