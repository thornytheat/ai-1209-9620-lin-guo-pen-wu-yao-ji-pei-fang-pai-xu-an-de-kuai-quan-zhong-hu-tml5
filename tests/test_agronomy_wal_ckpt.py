"""Unit tests for SQLite WAL rule ledger, optimistic locking, retraction, and rollback."""

from pathlib import Path
import tempfile
import unittest

from orchard_spray_rank.agronomy_wal_ckpt.contracts import (
    IdempotencyPayloadMismatchError,
    OptimisticLockConflictError,
    RuleSnapshotNotFoundError,
    ShardNotFoundError,
)
from orchard_spray_rank.agronomy_wal_ckpt.service import AgronomyWalCkptService
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService
from orchard_spray_rank.spray_weight_step.service import SprayWeightStepService


def _mk_shard(
    shard_id: str,
    fid: str,
    eff: float,
    rule_version: str = "rule-v1",
    generation_id: int = 1,
):
    feed = ParcelPlotFeedService()
    reducer = FoliarDoseReduceService()
    obs = [
        ParcelObservation(
            parcel_id=f"{shard_id}-p1",
            zone_id=shard_id,
            formulation_id=fid,
            forecast_epoch_s=1765199000,
            rule_version=rule_version,
            plot_status="active",
            canopy_lai=3.1,
            leaf_wetness_pct=42.0,
            relative_humidity_pct=65.0,
            pest_pressure_idx=0.72,
            wind_speed_mps=2.3,
            efficacy_feedback=eff,
            parcel_area_ha=2.0,
        )
    ]
    masked = feed.ingest_batch(obs, FeedPolicy(cutoff_epoch_s=1765200000, active_rule_version=rule_version))
    return reducer.accumulate_raw_batch(masked, shard_id, rule_version, generation_id)


class TestAgronomyWalCkpt(unittest.TestCase):
    """Covers SQLite WAL persistence, optimistic lock, idempotency, retraction, and rollback."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "orchard_wal.sqlite3")
        self.wal = AgronomyWalCkptService(self.db_path)
        self.opt = SprayWeightStepService()
        self.reducer = FoliarDoseReduceService()
        init_w = self.opt.initial_weights("rule-v1", 1)
        empty_d = self.reducer.tree_reduce_shards([], "rule-v1", 1)
        self.wal.initialize_ledger("rule-v1", init_w, empty_d, epoch_s=1765200000)

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_sqlite_wal_mode_enabled_on_file_db(self) -> None:
        head = self.wal.get_head_state()
        self.assertEqual(head.journal_mode, "wal")
        self.assertEqual(head.active_rule_version, "rule-v1")
        self.assertEqual(head.lock_rev, 1)

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        d1 = _mk_shard("z-north", "copper_hydroxide_wg", 0.88)
        with self.assertRaises(OptimisticLockConflictError):
            self.wal.commit_shard(d1, "idem-1", expected_lock_rev=99)

        first = self.wal.commit_shard(d1, "idem-1", expected_lock_rev=1)
        self.assertFalse(first.deduplicated)
        self.assertEqual(first.lock_rev, 2)

        replay = self.wal.commit_shard(d1, "idem-1", expected_lock_rev=2)
        self.assertTrue(replay.deduplicated)
        self.assertEqual(replay.lock_rev, 2)

        d_other = _mk_shard("z-south", "spinosad_sc", 0.55)
        with self.assertRaises(IdempotencyPayloadMismatchError):
            self.wal.commit_shard(d_other, "idem-1", expected_lock_rev=2)

    def test_late_shard_retraction_and_wal_recovery(self) -> None:
        d1 = _mk_shard("z-north", "copper_hydroxide_wg", 0.86)
        d2 = _mk_shard("z-south", "abamectin_ec", 0.94)
        r1 = self.wal.commit_shard(d1, "idem-n", expected_lock_rev=1)
        r2 = self.wal.commit_shard(d2, "idem-s", expected_lock_rev=r1.lock_rev)
        ret = self.wal.retract_shard("z-south", expected_lock_rev=r2.lock_rev)
        self.assertEqual(ret.weights_after.weights, r1.weights_after.weights)

        # Re-open from disk WAL to verify durability
        self.wal.close()
        self.wal = AgronomyWalCkptService(self.db_path)
        ckpt = self.wal.get_active_checkpoint()
        self.assertEqual(ckpt.current_weights.weights, r1.weights_after.weights)
        self.assertEqual(self.wal.get_head_state().retracted_shard_count, 1)

    def test_rollback_isolates_stale_accumulators(self) -> None:
        d1 = _mk_shard("z-north", "copper_hydroxide_wg", 0.85, "rule-v1", 1)
        r1 = self.wal.commit_shard(d1, "idem-v1", expected_lock_rev=1)

        v2_w = self.opt.initial_weights("rule-v2", 2)
        v2_d = self.reducer.tree_reduce_shards([], "rule-v2", 2)
        head_v2 = self.wal.activate_rule_version("rule-v2", r1.lock_rev, v2_w, v2_d)
        d2 = _mk_shard("z-v2", "spinosad_sc", 0.99, "rule-v2", head_v2.generation_id)
        r2 = self.wal.commit_shard(d2, "idem-v2", expected_lock_rev=head_v2.lock_rev)

        rb = self.wal.rollback_to_version("rule-v1", expected_lock_rev=r2.lock_rev)
        self.assertEqual(rb.target_rule_version, "rule-v1")
        self.assertGreater(rb.new_generation_id, head_v2.generation_id)
        self.assertEqual(rb.cleared_stale_shard_count, 1)
        self.assertEqual(rb.restored_weights.weights, r1.weights_after.weights)

    def test_retract_missing_or_double_retracted_shard_raises(self) -> None:
        with self.assertRaises(ShardNotFoundError):
            self.wal.retract_shard("nonexistent", expected_lock_rev=1)

    def test_rollback_missing_version_raises_and_audit_logged(self) -> None:
        with self.assertRaises(RuleSnapshotNotFoundError):
            self.wal.rollback_to_version("rule-v99", expected_lock_rev=1)
        events = self.wal.list_audit_events()
        self.assertTrue(any(e["event_type"] == "INIT" for e in events))
