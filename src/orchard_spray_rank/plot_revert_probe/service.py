"""Parity verification, fault-replay suite, and bounded-memory streaming probe."""

import math
import random
import time
import tracemalloc
from typing import List, Sequence, Tuple

from orchard_spray_rank.agronomy_wal_ckpt.contracts import (
    IdempotencyPayloadMismatchError,
    OptimisticLockConflictError,
)
from orchard_spray_rank.agronomy_wal_ckpt.service import AgronomyWalCkptService
from orchard_spray_rank.drift_nozzle_guard.contracts import (
    DriftGuardPolicy,
    FutureWindowLeakError,
    StaleRuleVersionError,
)
from orchard_spray_rank.drift_nozzle_guard.service import DriftNozzleGuardService
from orchard_spray_rank.fallow_slot_zero.service import FallowSlotZeroService
from orchard_spray_rank.foliar_dose_reduce.contracts import ParcelShardDigest
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService
from orchard_spray_rank.spray_weight_step.contracts import (
    DEFAULT_FORMULATIONS,
    FormulationWeights,
    OptimizerPolicy,
    RankedFormulationScore,
)
from orchard_spray_rank.spray_weight_step.service import SprayWeightStepService

from .contracts import FaultReplayReport, MemoryBenchReport, ParityAuditReport, ParityTopologyResult


class PlotRevertProbeService:
    """Verifies topology parity, WAL retraction/rollback invariants, and memory bounds."""

    def __init__(self) -> None:
        self.feed = ParcelPlotFeedService()
        self.scaler = FallowSlotZeroService()
        self.reducer = FoliarDoseReduceService()
        self.optimizer = SprayWeightStepService()
        self.drift_guard = DriftNozzleGuardService()

    @staticmethod
    def generate_synthetic_parcels(
        count: int, seed: int = 42, rule_version: str = "rule-v1",
        cutoff_epoch_s: int = 1765200000, include_fallow: bool = True,
    ) -> List[ParcelObservation]:
        """Generate deterministic synthetic orchard parcel observations."""
        rng = random.Random(seed)
        zones = ("zone-north", "zone-south", "zone-east", "zone-west")
        statuses = ("active", "active", "active", "fallow", "buffer_zone")
        observations: List[ParcelObservation] = []
        for idx in range(count):
            status = statuses[idx % len(statuses)] if include_fallow and idx % 7 == 3 else "active"
            is_sentinel = include_fallow and idx % 17 == 11
            lai = -999.0 if is_sentinel else round(1.8 + rng.uniform(0.0, 3.6), 4)
            observations.append(
                ParcelObservation(
                    parcel_id=f"parcel-{idx:05d}", zone_id=zones[idx % len(zones)],
                    formulation_id=DEFAULT_FORMULATIONS[idx % len(DEFAULT_FORMULATIONS)],
                    forecast_epoch_s=cutoff_epoch_s - (idx % 3600), rule_version=rule_version,
                    plot_status=status, canopy_lai=lai,
                    leaf_wetness_pct=round(25.0 + rng.uniform(0.0, 55.0), 3),
                    relative_humidity_pct=round(45.0 + rng.uniform(0.0, 45.0), 3),
                    pest_pressure_idx=round(0.2 + rng.uniform(0.0, 0.8), 4),
                    wind_speed_mps=round(1.0 + rng.uniform(0.0, 6.0), 3),
                    efficacy_feedback=round(0.35 + rng.uniform(0.0, 0.60), 4),
                    parcel_area_ha=round(0.8 + rng.uniform(0.2, 4.0), 3), observation_seq=idx,
                )
            )
        return observations

    def _evaluate_via_micro_slices(
        self, observations: Sequence[ParcelObservation], policy: FeedPolicy,
        optimizer_policy: OptimizerPolicy, slice_size: int, generation_id: int = 1,
    ) -> Tuple[ParcelShardDigest, FormulationWeights, Tuple[RankedFormulationScore, ...]]:
        masked = self.feed.ingest_batch(observations, policy, sort_canonical=True)
        plan = self.feed.slice_micro_batches(masked, micro_batch_size=slice_size)
        shards = [
            self.reducer.accumulate_raw_batch(slc, f"slice-{idx:04d}", policy.active_rule_version, generation_id)
            for idx, slc in enumerate(plan.slices)
        ]
        agg = self.reducer.tree_reduce_shards(shards, policy.active_rule_version, generation_id)
        return self._score_from_digest(agg, policy.active_rule_version, generation_id, optimizer_policy)

    def _score_from_digest(
        self, agg: ParcelShardDigest, rule_version: str, generation_id: int, optimizer_policy: OptimizerPolicy,
    ) -> Tuple[ParcelShardDigest, FormulationWeights, Tuple[RankedFormulationScore, ...]]:
        reduced = self.reducer.summarize_state(agg)
        base_w = self.optimizer.initial_weights(rule_version, generation_id, optimizer_policy)
        acc = self.optimizer.accumulate_reduced_state(
            self.optimizer.zero_grad_accumulator(rule_version, generation_id), reduced
        )
        stepped = self.optimizer.apply_step(base_w, acc, optimizer_policy)
        return agg, stepped, self.optimizer.rank_formulations(stepped, reduced)

    @staticmethod
    def _compare_outcomes(
        name: str, ref_w: FormulationWeights, ref_rank: Tuple[RankedFormulationScore, ...],
        cand_w: FormulationWeights, cand_rank: Tuple[RankedFormulationScore, ...],
        active_count: int, tol: float = 1e-12,
    ) -> ParityTopologyResult:
        w_diffs = [abs(ref_w.weights.get(k, 0.0) - cand_w.weights.get(k, 0.0)) for k in set(ref_w.weights) | set(cand_w.weights)]
        ref_map = {r.formulation_id: r.final_score for r in ref_rank}
        cand_map = {r.formulation_id: r.final_score for r in cand_rank}
        s_diffs = [abs(ref_map.get(k, 0.0) - cand_map.get(k, 0.0)) for k in set(ref_map) | set(cand_map)]
        max_w, max_s = (max(w_diffs) if w_diffs else 0.0), (max(s_diffs) if s_diffs else 0.0)
        return ParityTopologyResult(
            topology_name=name, weights_match=max_w <= tol,
            ranking_match=[r.formulation_id for r in ref_rank] == [r.formulation_id for r in cand_rank] and max_s <= tol,
            max_weight_diff=max_w, max_score_diff=max_s, active_count=active_count,
        )

    def run_retraction_and_rollback_probe(
        self, observations: Sequence[ParcelObservation], policy: FeedPolicy,
        optimizer_policy: OptimizerPolicy = OptimizerPolicy(),
    ) -> Tuple[bool, bool]:
        """Verify late-parcel retraction parity and rule-rollback accumulator isolation."""
        zoned = self.feed.partition_by_zone(observations, policy)
        zone_keys = sorted(zoned)
        if len(zone_keys) < 2:
            return True, True
        z1, z2 = zone_keys[0], zone_keys[1]
        d1 = self.reducer.accumulate_raw_batch(zoned[z1], z1, policy.active_rule_version, 1)
        d2 = self.reducer.accumulate_raw_batch(zoned[z2], z2, policy.active_rule_version, 1)

        wal = AgronomyWalCkptService(":memory:")
        try:
            init_w = self.optimizer.initial_weights(policy.active_rule_version, 1, optimizer_policy)
            empty_d = self.reducer.tree_reduce_shards([], policy.active_rule_version, 1)
            wal.initialize_ledger(policy.active_rule_version, init_w, empty_d, epoch_s=policy.cutoff_epoch_s)
            r1 = wal.commit_shard(d1, f"idem-{z1}", expected_lock_rev=1, optimizer_policy=optimizer_policy)
            r2 = wal.commit_shard(d2, f"idem-{z2}", expected_lock_rev=r1.lock_rev, optimizer_policy=optimizer_policy)
            ret = wal.retract_shard(z2, expected_lock_rev=r2.lock_rev, optimizer_policy=optimizer_policy)
            retract_ok = all(abs(r1.weights_after.weights[k] - ret.weights_after.weights[k]) <= 1e-12 for k in r1.weights_after.weights)

            v2_init = self.optimizer.initial_weights("rule-v2", 2, optimizer_policy)
            v2_empty = self.reducer.tree_reduce_shards([], "rule-v2", 2)
            head_v2 = wal.activate_rule_version("rule-v2", ret.lock_rev, v2_init, v2_empty)
            d1_v2 = self.reducer.accumulate_raw_batch(zoned[z1], f"{z1}-v2", "rule-v2", head_v2.generation_id)
            v2_c = wal.commit_shard(d1_v2, "idem-v2", expected_lock_rev=head_v2.lock_rev, optimizer_policy=optimizer_policy)
            rb = wal.rollback_to_version(policy.active_rule_version, expected_lock_rev=v2_c.lock_rev)
            clean_w, clean_acc = self.optimizer.reset_for_rollback(rb.restored_weights, rb.new_generation_id)
            rollback_ok = (
                rb.target_rule_version == policy.active_rule_version
                and rb.new_generation_id > head_v2.generation_id
                and all(abs(v) == 0.0 for v in clean_w.velocity.values())
                and clean_acc.active_parcel_count == 0
                and all(abs(r1.weights_after.weights[k] - clean_w.weights[k]) <= 1e-12 for k in r1.weights_after.weights)
            )
            return retract_ok, rollback_ok
        finally:
            wal.close()

    def run_topology_parity_probe(
        self, observations: Sequence[ParcelObservation], policy: FeedPolicy,
        optimizer_policy: OptimizerPolicy = OptimizerPolicy(),
    ) -> ParityAuditReport:
        """Audit exact equivalence across single, micro, full, shuffled, sharded, and padded runs."""
        _, ref_w, ref_rank = self._evaluate_via_micro_slices(observations, policy, optimizer_policy, max(len(observations), 1))
        shuffled = list(observations)
        random.Random(101).shuffle(shuffled)
        padded = self.feed.pad_to_batch_size(observations, len(observations) + 8, policy.active_rule_version, policy.cutoff_epoch_s)

        results: List[ParityTopologyResult] = []
        padded_ok = True
        for name, seq, size in (("single_item", observations, 1), ("micro_batch_3", observations, 3), ("shuffled_micro_5", shuffled, 5), ("padded_micro_4", padded, 4)):
            agg, w, rank = self._evaluate_via_micro_slices(seq, policy, optimizer_policy, size)
            res = self._compare_outcomes(name, ref_w, ref_rank, w, rank, agg.active_count)
            results.append(res)
            if name == "padded_micro_4":
                padded_ok = res.weights_match and res.ranking_match

        zone_batches = self.feed.partition_by_zone(observations, policy)
        zone_shards = [self.reducer.accumulate_raw_batch(zb, zid, policy.active_rule_version, 1) for zid, zb in zone_batches.items()]
        zone_agg, zone_w, zone_rank = self._score_from_digest(
            self.reducer.tree_reduce_shards(zone_shards, policy.active_rule_version, 1),
            policy.active_rule_version, 1, optimizer_policy,
        )
        results.append(self._compare_outcomes("multi_zone_shard_tree", ref_w, ref_rank, zone_w, zone_rank, zone_agg.active_count))
        retract_ok, rollback_ok = self.run_retraction_and_rollback_probe(observations, policy, optimizer_policy)
        all_ok = all(r.weights_match and r.ranking_match for r in results) and padded_ok and retract_ok and rollback_ok
        return ParityAuditReport(
            all_passed=all_ok, reference_weights=dict(ref_w.weights),
            reference_ranking=tuple(r.formulation_id for r in ref_rank), topology_results=tuple(results),
            padded_equivalence=padded_ok, retraction_equivalence=retract_ok, rollback_isolation_passed=rollback_ok,
        )

    def run_memory_bench(self, item_count: int = 400, chunk_size: int = 32) -> MemoryBenchReport:
        """Stream synthetic parcels through bounded sufficient-statistic accumulators under tracemalloc."""
        policy = FeedPolicy(cutoff_epoch_s=1765200000, active_rule_version="rule-v1")
        opt_policy = OptimizerPolicy()
        rng = random.Random(2026)
        running = self.reducer.tree_reduce_shards([], "rule-v1", 1)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        start_curr, _ = tracemalloc.get_traced_memory()
        t0 = time.perf_counter()

        for processed in range(0, item_count, chunk_size):
            batch_n = min(chunk_size, item_count - processed)
            chunk = [
                ParcelObservation(
                    parcel_id=f"bench-{processed + i:06d}", zone_id=f"zone-{(processed + i) % 4}",
                    formulation_id=DEFAULT_FORMULATIONS[(processed + i) % len(DEFAULT_FORMULATIONS)],
                    forecast_epoch_s=policy.cutoff_epoch_s - ((processed + i) % 1800), rule_version="rule-v1",
                    plot_status="fallow" if (processed + i) % 11 == 0 else "active",
                    canopy_lai=round(2.0 + rng.uniform(0.0, 3.0), 4),
                    leaf_wetness_pct=round(30.0 + rng.uniform(0.0, 40.0), 3),
                    relative_humidity_pct=round(50.0 + rng.uniform(0.0, 35.0), 3),
                    pest_pressure_idx=round(0.3 + rng.uniform(0.0, 0.6), 4),
                    wind_speed_mps=round(1.5 + rng.uniform(0.0, 4.0), 3),
                    efficacy_feedback=round(0.4 + rng.uniform(0.0, 0.5), 4),
                    parcel_area_ha=round(1.0 + rng.uniform(0.1, 3.0), 3), observation_seq=processed + i,
                )
                for i in range(batch_n)
            ]
            masked = self.feed.ingest_batch(chunk, policy, sort_canonical=False)
            running = self.reducer.merge_digests(
                running, self.reducer.accumulate_raw_batch(masked, f"bench-{processed}", "rule-v1", 1), "bench-agg"
            )

        self._score_from_digest(running, "rule-v1", 1, opt_policy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        end_curr, peak = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        retained = max(0, end_curr - start_curr)
        bucket_cnt = len(running.formulation_acc)
        return MemoryBenchReport(
            item_count=item_count, peak_traced_bytes=peak, retained_state_bytes=retained,
            bytes_per_item=round(retained / max(item_count, 1), 3), elapsed_ms=round(elapsed_ms, 3),
            items_per_sec=round(item_count / max(elapsed_ms / 1000.0, 1e-6), 1),
            bucket_count=bucket_cnt, linear_bounded=retained <= 512 * 1024 and bucket_cnt <= len(DEFAULT_FORMULATIONS),
        )

    def run_fault_replay(self) -> FaultReplayReport:
        """Replay stale versions, future leaks, lock conflicts, duplicates, and wind spikes."""
        cutoff = 1765200000
        guard_policy = DriftGuardPolicy("rule-v2", 2, cutoff)
        mk = lambda pid, ver, ep, fid="copper_hydroxide_wg": ParcelObservation(
            pid, "zone-north", fid, ep, ver, "active", 3.1, 42.0, 66.0, 0.72, 2.5, 0.81, 2.0
        )

        stale_blocked = future_blocked = lock_blocked = idem_dedup = idem_mismatch = False
        try:
            self.drift_guard.screen_observations([mk("p-stale", "rule-v1", cutoff - 10)], guard_policy, strict_version=True)
        except StaleRuleVersionError:
            stale_blocked = True
        try:
            self.drift_guard.screen_observations([mk("p-future", "rule-v2", cutoff + 900)], guard_policy, strict_future=True)
        except FutureWindowLeakError:
            future_blocked = True

        wal = AgronomyWalCkptService(":memory:")
        try:
            init_w = self.optimizer.initial_weights("rule-v2", 2)
            wal.initialize_ledger("rule-v2", init_w, self.reducer.tree_reduce_shards([], "rule-v2", 2), epoch_s=cutoff)
            feed_pol = FeedPolicy(cutoff_epoch_s=cutoff, active_rule_version="rule-v2")
            d1 = self.reducer.accumulate_raw_batch(self.feed.ingest_batch([mk("p-ok", "rule-v2", cutoff - 50, "spinosad_sc")], feed_pol), "shard-z1", "rule-v2", 2)
            d2 = self.reducer.accumulate_raw_batch(self.feed.ingest_batch([mk("p-2", "rule-v2", cutoff - 20, "abamectin_ec")], feed_pol), "shard-z2", "rule-v2", 2)
            try:
                wal.commit_shard(d1, "k-conflict", expected_lock_rev=99)
            except OptimisticLockConflictError:
                lock_blocked = True
            first = wal.commit_shard(d1, "k-replay-1", expected_lock_rev=1)
            second = wal.commit_shard(d1, "k-replay-1", expected_lock_rev=first.lock_rev)
            idem_dedup = second.deduplicated and second.lock_rev == first.lock_rev
            try:
                wal.commit_shard(d2, "k-replay-1", expected_lock_rev=first.lock_rev)
            except IdempotencyPayloadMismatchError:
                idem_mismatch = True
        finally:
            wal.close()

        ext_w = self.drift_guard.stabilized_trust_distribution([1500.0, -1500.0, 0.0], temperature=1.0)
        extreme_bounded = len(ext_w) == 3 and all(math.isfinite(w) and w > 0.0 for w in ext_w) and abs(math.fsum(ext_w) - 1.0) <= 1e-9
        all_ok = all((stale_blocked, future_blocked, lock_blocked, idem_dedup, idem_mismatch, extreme_bounded))
        return FaultReplayReport(
            stale_version_blocked=stale_blocked, future_window_blocked=future_blocked,
            optimistic_lock_blocked=lock_blocked, idempotency_deduplicated=idem_dedup,
            idempotency_mismatch_blocked=idem_mismatch, extreme_drift_bounded=extreme_bounded, all_passed=all_ok,
        )
