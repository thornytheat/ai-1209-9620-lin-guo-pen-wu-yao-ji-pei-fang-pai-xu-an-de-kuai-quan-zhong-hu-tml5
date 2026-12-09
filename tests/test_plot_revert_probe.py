"""Unit tests for multi-parcel parity auditing, fault replay, and memory probing."""

import unittest

from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy
from orchard_spray_rank.plot_revert_probe.service import PlotRevertProbeService


class TestPlotRevertProbe(unittest.TestCase):
    """Verifies topology parity, padded equivalence, retraction/rollback, and O(K) memory."""

    def setUp(self) -> None:
        self.probe = PlotRevertProbeService()
        self.policy = FeedPolicy(cutoff_epoch_s=1765200000, active_rule_version="rule-v1")

    def test_single_micro_full_shuffle_exact_parity(self) -> None:
        samples = self.probe.generate_synthetic_parcels(24, seed=19)
        report = self.probe.run_topology_parity_probe(samples, self.policy)
        self.assertTrue(report.all_passed)
        for res in report.topology_results:
            self.assertTrue(res.weights_match, msg=res.topology_name)
            self.assertTrue(res.ranking_match, msg=res.topology_name)
            self.assertLessEqual(res.max_weight_diff, 1e-12)

    def test_padded_vs_unpadded_zero_contribution(self) -> None:
        samples = self.probe.generate_synthetic_parcels(16, seed=77, include_fallow=True)
        report = self.probe.run_topology_parity_probe(samples, self.policy)
        self.assertTrue(report.padded_equivalence)

    def test_retraction_and_rollback_probe_parity(self) -> None:
        samples = self.probe.generate_synthetic_parcels(20, seed=55)
        retract_ok, rollback_ok = self.probe.run_retraction_and_rollback_probe(samples, self.policy)
        self.assertTrue(retract_ok)
        self.assertTrue(rollback_ok)

    def test_linear_memory_footprint_probe(self) -> None:
        mem_report = self.probe.run_memory_bench(item_count=120, chunk_size=16)
        self.assertTrue(mem_report.linear_bounded)
        self.assertEqual(mem_report.item_count, 120)
        self.assertLessEqual(mem_report.bucket_count, 4)

    def test_fault_replay_all_scenarios_pass(self) -> None:
        faults = self.probe.run_fault_replay()
        self.assertTrue(faults.all_passed)
        self.assertTrue(faults.stale_version_blocked)
        self.assertTrue(faults.future_window_blocked)
        self.assertTrue(faults.optimistic_lock_blocked)
        self.assertTrue(faults.idempotency_deduplicated)
        self.assertTrue(faults.idempotency_mismatch_blocked)
        self.assertTrue(faults.extreme_drift_bounded)

    def test_synthetic_generator_determinism(self) -> None:
        s1 = self.probe.generate_synthetic_parcels(10, seed=123)
        s2 = self.probe.generate_synthetic_parcels(10, seed=123)
        self.assertEqual(s1, s2)
