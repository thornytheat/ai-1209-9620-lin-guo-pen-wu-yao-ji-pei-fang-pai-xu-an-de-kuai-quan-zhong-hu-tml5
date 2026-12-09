"""End-to-end coordinator wiring all seven orchard spray ranking subsystems."""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from orchard_spray_rank.agronomy_wal_ckpt.contracts import LedgerHeadState
from orchard_spray_rank.agronomy_wal_ckpt.service import AgronomyWalCkptService
from orchard_spray_rank.drift_nozzle_guard.contracts import DriftGuardPolicy
from orchard_spray_rank.drift_nozzle_guard.service import DriftNozzleGuardService
from orchard_spray_rank.fallow_slot_zero.contracts import ScalingConfig
from orchard_spray_rank.fallow_slot_zero.service import FallowSlotZeroService
from orchard_spray_rank.foliar_dose_reduce.service import FoliarDoseReduceService
from orchard_spray_rank.parcel_plot_feed.contracts import FeedPolicy, ParcelObservation
from orchard_spray_rank.parcel_plot_feed.service import ParcelPlotFeedService
from orchard_spray_rank.plot_revert_probe.service import PlotRevertProbeService
from orchard_spray_rank.spray_weight_step.contracts import DEFAULT_FORMULATIONS, OptimizerPolicy, RankedFormulationScore
from orchard_spray_rank.spray_weight_step.service import SprayWeightStepService


def load_default_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load runtime configuration from config/defaults.json or explicit override."""
    env_path = os.environ.get("ORCHARD_CONFIG_PATH")
    candidate = Path(config_path or env_path or "")
    if not candidate.is_file():
        candidate = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "active_rule_version": "rule-v1", "cutoff_epoch_s": 1765200000, "micro_batch_size": 4,
        "variance_floor": 1e-9, "drift_wind_threshold_mps": 6.5, "drift_penalty_temperature": 1.25,
        "gradient_clip_l2": 2.5, "weight_decay": 0.02, "learning_rate": 0.15,
        "default_formulations": list(DEFAULT_FORMULATIONS),
    }


class OrchardSprayCoordinator:
    """Coordinates parcel masking, feature reduction, drift gating, and WAL commits."""

    def __init__(self, db_path: str = ":memory:", config_path: Optional[str] = None) -> None:
        self.config = load_default_config(config_path)
        self.feed = ParcelPlotFeedService()
        self.scaler = FallowSlotZeroService()
        self.reducer = FoliarDoseReduceService()
        self.optimizer = SprayWeightStepService()
        self.drift_guard = DriftNozzleGuardService()
        self.wal = AgronomyWalCkptService(db_path=db_path)
        self.probe = PlotRevertProbeService()

        self.scaling_config = ScalingConfig(
            variance_floor=float(self.config.get("variance_floor", 1e-9)),
            suitability_temperature=float(self.config.get("drift_penalty_temperature", 1.25)),
        )
        self.optimizer_policy = OptimizerPolicy(
            learning_rate=float(self.config.get("learning_rate", 0.15)),
            weight_decay=float(self.config.get("weight_decay", 0.02)),
            gradient_clip_l2=float(self.config.get("gradient_clip_l2", 2.5)),
            default_formulations=tuple(str(f) for f in self.config.get("default_formulations", DEFAULT_FORMULATIONS)),
        )
        self.cutoff_epoch_s = int(self.config.get("cutoff_epoch_s", 1765200000))
        self.initial_rule_version = str(self.config.get("active_rule_version", "rule-v1"))

        init_w = self.optimizer.initial_weights(self.initial_rule_version, 1, self.optimizer_policy)
        empty_d = self.reducer.tree_reduce_shards([], self.initial_rule_version, generation_id=1)
        self.wal.initialize_ledger(self.initial_rule_version, init_w, empty_d, epoch_s=self.cutoff_epoch_s)
        head = self.wal.get_head_state()
        self._in_flight_acc = self.optimizer.zero_grad_accumulator(head.active_rule_version, head.generation_id)

    def close(self) -> None:
        """Release underlying SQLite WAL handle."""
        self.wal.close()

    def head_state(self) -> LedgerHeadState:
        """Return current WAL ledger head metadata."""
        return self.wal.get_head_state()

    @staticmethod
    def _format_rankings(ranking: Sequence[RankedFormulationScore]) -> list[Dict[str, Any]]:
        return [
            {
                "rank": r.rank, "formulation_id": r.formulation_id,
                "final_score": r.final_score, "base_weight": r.base_weight,
                "dose_priority_index": r.dose_priority_index,
            }
            for r in ranking
        ]

    def _active_policies(self, cutoff_epoch_s: Optional[int] = None) -> tuple[FeedPolicy, DriftGuardPolicy]:
        head = self.wal.get_head_state()
        cutoff = self.cutoff_epoch_s if cutoff_epoch_s is None else cutoff_epoch_s
        return (
            FeedPolicy(cutoff_epoch_s=cutoff, active_rule_version=head.active_rule_version, micro_batch_size=int(self.config.get("micro_batch_size", 4))),
            DriftGuardPolicy(
                active_rule_version=head.active_rule_version, active_generation_id=head.generation_id, cutoff_epoch_s=cutoff,
                wind_threshold_mps=float(self.config.get("drift_wind_threshold_mps", 6.5)),
                penalty_temperature=float(self.config.get("drift_penalty_temperature", 1.25)),
            ),
        )

    def commit_parcels(
        self, observations: Sequence[ParcelObservation], shard_id: str,
        idempotency_key: str, expected_lock_rev: int, cutoff_epoch_s: Optional[int] = None,
        strict_version: bool = True, strict_future: bool = True,
    ) -> Dict[str, Any]:
        """Screen, mask, reduce, and commit a parcel shard into the WAL ledger."""
        head = self.wal.get_head_state()
        feed_policy, drift_policy = self._active_policies(cutoff_epoch_s)
        guard_report = self.drift_guard.screen_observations(observations, drift_policy, strict_version, strict_future)
        masked_batch = self.feed.ingest_batch(observations, feed_policy, sort_canonical=True)
        moments = self.scaler.estimate_batch_moments(masked_batch, self.scaling_config)
        scaled = self.scaler.scale_batch(masked_batch, self.scaling_config, head.generation_id, moments)
        attenuated = self.drift_guard.attenuate_scaled_batch(scaled, guard_report.normalized_trust_weights, drift_policy)
        if self._in_flight_acc.generation_id != head.generation_id:
            self._in_flight_acc = self.optimizer.zero_grad_accumulator(head.active_rule_version, head.generation_id)
        self._in_flight_acc = self.optimizer.accumulate_scaled_slot_grads(self._in_flight_acc, attenuated)

        shard_digest = self.reducer.accumulate_raw_batch(masked_batch, shard_id, head.active_rule_version, head.generation_id)
        receipt = self.wal.commit_shard(shard_digest, idempotency_key, expected_lock_rev, self.optimizer_policy, feed_policy.cutoff_epoch_s)
        reduced = self.reducer.summarize_state(receipt.aggregate_digest, self.scaling_config.variance_floor)
        ranking = self.optimizer.rank_formulations(receipt.weights_after, reduced)
        return {
            "shard_id": receipt.shard_id, "idempotency_key": receipt.idempotency_key,
            "rule_version": receipt.rule_version, "generation_id": receipt.generation_id,
            "lock_rev": receipt.lock_rev, "deduplicated": receipt.deduplicated,
            "active_count": masked_batch.active_count, "masked_count": masked_batch.masked_count,
            "attenuated_drift_count": guard_report.attenuated_drift_count,
            "weights": dict(receipt.weights_after.weights), "rankings": self._format_rankings(ranking),
        }

    def retract_parcel_shard(
        self, shard_id: str, expected_lock_rev: int, reason: str = "late_efficacy_retraction",
    ) -> Dict[str, Any]:
        """Retract a late/erroneous shard and return recomputed formulation rankings."""
        receipt = self.wal.retract_shard(shard_id, expected_lock_rev, reason, self.optimizer_policy)
        reduced = self.reducer.summarize_state(receipt.aggregate_digest, self.scaling_config.variance_floor)
        ranking = self.optimizer.rank_formulations(receipt.weights_after, reduced)
        return {
            "shard_id": receipt.shard_id, "reason": receipt.reason, "rule_version": receipt.rule_version,
            "generation_id": receipt.generation_id, "lock_rev": receipt.lock_rev,
            "weights": dict(receipt.weights_after.weights), "rankings": self._format_rankings(ranking),
        }

    def promote_rule_version(self, new_rule_version: str, expected_lock_rev: int) -> LedgerHeadState:
        """Activate a new formulation rule version while keeping prior snapshots intact."""
        next_gen = self.wal.get_head_state().generation_id + 1
        base_w = self.optimizer.initial_weights(new_rule_version, next_gen, self.optimizer_policy)
        empty_d = self.reducer.tree_reduce_shards([], new_rule_version, generation_id=next_gen)
        head = self.wal.activate_rule_version(new_rule_version, expected_lock_rev, base_w, empty_d, self.cutoff_epoch_s)
        self._in_flight_acc = self.optimizer.zero_grad_accumulator(head.active_rule_version, head.generation_id)
        return head

    def rollback_rule_version(
        self, target_rule_version: str, expected_lock_rev: int, reason: str = "rule_version_rollback",
    ) -> Dict[str, Any]:
        """Roll back to a prior rule checkpoint and purge stale in-flight accumulators."""
        receipt = self.wal.rollback_to_version(target_rule_version, expected_lock_rev, reason)
        clean_w, fresh_acc = self.optimizer.reset_for_rollback(receipt.restored_weights, receipt.new_generation_id)
        self._in_flight_acc = fresh_acc
        reduced = self.reducer.summarize_state(receipt.restored_digest, self.scaling_config.variance_floor)
        ranking = self.optimizer.rank_formulations(clean_w, reduced)
        return {
            "target_rule_version": receipt.target_rule_version, "previous_rule_version": receipt.previous_rule_version,
            "new_generation_id": receipt.new_generation_id, "lock_rev": receipt.lock_rev,
            "cleared_stale_shard_count": receipt.cleared_stale_shard_count,
            "weights": dict(clean_w.weights), "rankings": self._format_rankings(ranking),
        }

    def current_rankings(self) -> Dict[str, Any]:
        """Return active rule metadata and current formulation ranking scores."""
        head = self.wal.get_head_state()
        ckpt = self.wal.get_active_checkpoint()
        reduced = self.reducer.summarize_state(ckpt.aggregate_digest, self.scaling_config.variance_floor)
        ranking = self.optimizer.rank_formulations(ckpt.current_weights, reduced)
        return {
            "active_rule_version": head.active_rule_version, "generation_id": head.generation_id,
            "lock_rev": head.lock_rev, "journal_mode": head.journal_mode,
            "committed_shard_count": head.committed_shard_count, "retracted_shard_count": head.retracted_shard_count,
            "weights": dict(ckpt.current_weights.weights), "rankings": self._format_rankings(ranking),
        }

    def run_demo(self) -> Dict[str, Any]:
        """Execute deterministic demonstration covering parity, retraction, and rollback."""
        samples = self.probe.generate_synthetic_parcels(24, seed=7, rule_version="rule-v1")
        parity = self.probe.run_topology_parity_probe(samples, FeedPolicy(self.cutoff_epoch_s, "rule-v1"), self.optimizer_policy)
        north = [s for s in samples if s.zone_id == "zone-north"]
        south = [s for s in samples if s.zone_id == "zone-south"]

        r1 = self.commit_parcels(north, "zone-north", "demo-idem-north", expected_lock_rev=1)
        r2 = self.commit_parcels(south, "zone-south", "demo-idem-south", expected_lock_rev=r1["lock_rev"])
        retracted = self.retract_parcel_shard("zone-south", expected_lock_rev=r2["lock_rev"])
        v2_head = self.promote_rule_version("rule-v2", expected_lock_rev=retracted["lock_rev"])
        v2_obs = self.probe.generate_synthetic_parcels(8, seed=99, rule_version="rule-v2")
        v2_commit = self.commit_parcels(v2_obs, "zone-v2", "demo-idem-v2", expected_lock_rev=v2_head.lock_rev)
        rolled = self.rollback_rule_version("rule-v1", expected_lock_rev=v2_commit["lock_rev"])

        return {
            "parity_all_passed": parity.all_passed,
            "topologies_checked": [t.topology_name for t in parity.topology_results],
            "retracted_matches_north_only": all(abs(r1["weights"][k] - retracted["weights"][k]) <= 1e-12 for k in r1["weights"]),
            "rollback_restored_v1_weights": all(abs(retracted["weights"][k] - rolled["weights"][k]) <= 1e-12 for k in retracted["weights"]),
            "final_rankings": rolled["rankings"],
            "final_generation_id": rolled["new_generation_id"],
            "final_lock_rev": rolled["lock_rev"],
        }
