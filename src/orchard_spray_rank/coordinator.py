"""End-to-end coordinator wiring all seven orchard spray ranking subsystems."""

import json
import os
import time
import tracemalloc
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from orchard_spray_rank.agronomy_wal_ckpt.contracts import LedgerHeadState
from orchard_spray_rank.agronomy_wal_ckpt.service import AgronomyWalCkptService
from orchard_spray_rank.drift_nozzle_guard.contracts import (
    ZONE_DECISION_BLOCK_ZONE,
    DriftGuardPolicy,
    ZoneScreenBatchReport,
    ZoneScreenPolicy,
)
from orchard_spray_rank.drift_nozzle_guard.service import (
    DriftNozzleGuardService,
    ZoneScreenSession,
)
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
        "variance_floor": 1e-9, "drift_wind_threshold_mps": 6.5, "drift_outlier_z_limit": 3.5,
        "drift_penalty_temperature": 1.25,
        "gradient_clip_l2": 2.5, "weight_decay": 0.02, "learning_rate": 0.15,
        "zone_screen": {
            "extreme_wind_mps": 10.0, "coordinated_exceed_ratio": 0.6,
            "coordinated_min_exceed": 3, "extreme_trim_max_ratio": 0.25,
            "extreme_trim_max_count": 6,
        },
        "default_formulations": list(DEFAULT_FORMULATIONS),
    }


class OrchardSprayCoordinator:
    """Coordinates parcel masking, feature reduction, drift gating, and WAL commits."""

    def __init__(self, db_path: str = ":memory:", config_path: Optional[str] = None) -> None:
        self.config_path = config_path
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
        # Order-independent staging sessions for split / shuffled zone reports.
        self._zone_sessions: Dict[str, ZoneScreenSession] = {}

    def close(self) -> None:
        """Release underlying SQLite WAL handle."""
        self.wal.close()
        self._zone_sessions.clear()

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

    def _zone_screen_policy(self, drift_policy: DriftGuardPolicy) -> ZoneScreenPolicy:
        """Build zone decision thresholds from config, overlaying the guard policy."""
        overrides: Dict[str, Any] = {}
        nested = self.config.get("zone_screen")
        if isinstance(nested, Mapping):
            for key, target in (
                ("coordinated_exceed_ratio", "coordinated_exceed_ratio"),
                ("coordinated_min_exceed", "coordinated_min_exceed"),
                ("extreme_trim_max_ratio", "extreme_trim_max_ratio"),
                ("extreme_trim_max_count", "extreme_trim_max_count"),
                ("extreme_wind_mps", "extreme_wind_mps"),
            ):
                if nested.get(key) is not None:
                    overrides[target] = nested[key]
        for config_key, target in (
            ("zone_coordinated_exceed_ratio", "coordinated_exceed_ratio"),
            ("zone_coordinated_min_exceed", "coordinated_min_exceed"),
            ("zone_extreme_trim_max_ratio", "extreme_trim_max_ratio"),
            ("zone_extreme_trim_max_count", "extreme_trim_max_count"),
            ("zone_extreme_wind_mps", "extreme_wind_mps"),
        ):
            if config_key in self.config and self.config[config_key] is not None:
                overrides[target] = self.config[config_key]
        return ZoneScreenPolicy.from_guard_policy(drift_policy, **overrides)

    def screen_zone_report(
        self, observations: Sequence[ParcelObservation], cutoff_epoch_s: Optional[int] = None,
    ) -> ZoneScreenBatchReport:
        """Run the deterministic multi-zone screening kernel without touching the ledger."""
        _, drift_policy = self._active_policies(cutoff_epoch_s)
        zone_policy = self._zone_screen_policy(drift_policy)
        return self.drift_guard.screen_zones(observations, drift_policy, zone_policy)

    def screen_zones(
        self, observations: Sequence[ParcelObservation], cutoff_epoch_s: Optional[int] = None,
    ) -> ZoneScreenBatchReport:
        """Alias for :meth:`screen_zone_report`."""
        return self.screen_zone_report(observations, cutoff_epoch_s)

    def screen_zone(
        self,
        observations: Sequence[ParcelObservation],
        zone_id: Optional[str] = None,
        cutoff_epoch_s: Optional[int] = None,
    ):
        """Screen a single zone (片区) and return its :class:`ZoneScreenReport`."""
        _, drift_policy = self._active_policies(cutoff_epoch_s)
        zone_policy = self._zone_screen_policy(drift_policy)
        return self.drift_guard.screen_zone(
            observations, drift_policy, zone_id=zone_id, zone_policy=zone_policy,
        )

    def submit_zone_screen(
        self,
        observations: Sequence[ParcelObservation],
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        cutoff_epoch_s: Optional[int] = None,
        persist_evidence: bool = True,
    ) -> Dict[str, Any]:
        """Alias for :meth:`commit_zone_screen`."""
        return self.commit_zone_screen(
            observations, shard_id, idempotency_key, expected_lock_rev,
            cutoff_epoch_s=cutoff_epoch_s, persist_evidence=persist_evidence,
        )

    def _record_zone_evidence(self, screen: ZoneScreenBatchReport) -> List[Dict[str, Any]]:
        """Persist one auditable screening decision event per zone in the WAL ledger."""
        events: List[Dict[str, Any]] = []
        for zone in screen.zones:
            event_type = {
                "block_zone": "ZONE_SCREEN_BLOCK",
                "trim_extremes": "ZONE_SCREEN_TRIM",
                "accept_all": "ZONE_SCREEN_ACCEPT",
            }.get(zone.decision, "ZONE_SCREEN_DECISION")
            detail = {
                "batch_plan_digest": screen.plan_digest,
                "rule_version": screen.rule_version,
                "generation_id": screen.generation_id,
                "zone": zone.to_dict(include_observations=False),
            }
            events.append(self.wal.record_audit_event(event_type, zone.zone_id, detail))
        return events

    def _apply_zone_screen(
        self,
        screen: ZoneScreenBatchReport,
        commit_groups: Sequence[Tuple[str, str, Sequence[ParcelObservation], str]],
        expected_lock_rev: int,
        cutoff_epoch_s: Optional[int],
        persist_evidence: bool,
    ) -> Dict[str, Any]:
        """Commit the retained groups through the standard WAL path and assemble the report."""
        evidence_events = self._record_zone_evidence(screen) if persist_evidence else []

        commit_results: List[Dict[str, Any]] = []
        lock_rev = int(expected_lock_rev)
        for shard_id, idempotency_key, group_obs, label in commit_groups:
            if not group_obs:
                commit_results.append({
                    "label": label, "shard_id": shard_id, "idempotency_key": idempotency_key,
                    "committed": False, "reason": "no_retained_parcels", "lock_rev": lock_rev,
                })
                continue
            receipt = self.commit_parcels(
                list(group_obs), shard_id, idempotency_key, lock_rev,
                cutoff_epoch_s=cutoff_epoch_s, strict_version=False, strict_future=False,
            )
            lock_rev = int(receipt["lock_rev"])
            commit_results.append({
                "label": label, "shard_id": receipt["shard_id"], "idempotency_key": receipt["idempotency_key"],
                "committed": True, "deduplicated": receipt["deduplicated"],
                "lock_rev": receipt["lock_rev"], "active_count": receipt["active_count"],
                "masked_count": receipt["masked_count"],
                "attenuated_drift_count": receipt["attenuated_drift_count"],
            })

        current = self.current_rankings()
        head = self.wal.get_head_state()
        return {
            "entry": "zone_screen",
            "rule_version": screen.rule_version,
            "generation_id": screen.generation_id,
            "plan_digest": screen.plan_digest,
            "decision_counts": dict(screen.decision_counts),
            "total_count": screen.total_count,
            "retained_count": len(screen.retained_parcel_ids),
            "quarantined_count": len(screen.quarantined_parcel_ids),
            "retained_parcel_ids": list(screen.retained_parcel_ids),
            "quarantined_parcel_ids": list(screen.quarantined_parcel_ids),
            "blocked_zone_ids": list(screen.blocked_zone_ids),
            "trimmed_zone_ids": list(screen.trimmed_zone_ids),
            "zones": [zone.to_dict(include_observations=False) for zone in screen.zones],
            "commit_groups": commit_results,
            "evidence_events": evidence_events,
            "lock_rev": head.lock_rev,
            "expected_lock_rev": int(expected_lock_rev),
            "rankings": current["rankings"],
            "weights": current["weights"],
        }

    def commit_zone_screen(
        self,
        observations: Sequence[ParcelObservation],
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        cutoff_epoch_s: Optional[int] = None,
        persist_evidence: bool = True,
    ) -> Dict[str, Any]:
        """Screen a complete zone/multi-zone report and commit only retained parcels.

        Stale-rule, future-window, inactive, and invalid plots are rejected by
        their own disposition; a zone judged ``block_zone`` contributes no
        shard. Trimmed extremes and blocked zones never reach the ledger. The
        screening decision is order-independent, so shuffling the input does
        not change the retained set.
        """
        _, drift_policy = self._active_policies(cutoff_epoch_s)
        zone_policy = self._zone_screen_policy(drift_policy)
        screen = self.drift_guard.screen_zones(observations, drift_policy, zone_policy)

        zone_reports = list(screen.zones)
        multi_zone = len(zone_reports) > 1
        groups: List[Tuple[str, str, Sequence[ParcelObservation], str]] = []
        for zone in zone_reports:
            if zone.decision == ZONE_DECISION_BLOCK_ZONE or not zone.retained_observations:
                continue
            if multi_zone:
                group_shard = f"{shard_id}:{zone.zone_id}"
                group_key = f"{idempotency_key}:{zone.zone_id}"
            else:
                group_shard, group_key = shard_id, idempotency_key
            groups.append((group_shard, group_key, zone.retained_observations, zone.zone_id))

        return self._apply_zone_screen(
            screen, groups, expected_lock_rev, cutoff_epoch_s, persist_evidence,
        )

    def commit_zone_screen_parts(
        self,
        parts: Sequence[Sequence[ParcelObservation]],
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        cutoff_epoch_s: Optional[int] = None,
        persist_evidence: bool = True,
    ) -> Dict[str, Any]:
        """Screen the union of split batches once, then commit each part's retained rows.

        The global zone verdict is computed over the concatenation of all parts,
        so splitting a zone into arbitrary batches (or delivering them in any
        order) yields exactly the same retained parcels and final ranking as a
        single whole-batch submission.
        """
        _, drift_policy = self._active_policies(cutoff_epoch_s)
        zone_policy = self._zone_screen_policy(drift_policy)
        screen = self.drift_guard.screen_zone_parts(parts, drift_policy, zone_policy)
        retained_keys = {
            obs.canonical_key()
            for zone in screen.zones
            for obs in zone.retained_observations
        }
        groups: List[Tuple[str, str, Sequence[ParcelObservation], str]] = []
        for index, part in enumerate(parts):
            subset = [obs for obs in part if obs.canonical_key() in retained_keys]
            groups.append((
                f"{shard_id}-part-{index:03d}",
                f"{idempotency_key}:part-{index:03d}",
                subset,
                f"part-{index:03d}",
            ))
        return self._apply_zone_screen(
            screen, groups, expected_lock_rev, cutoff_epoch_s, persist_evidence,
        )

    def open_zone_screen_session(self, session_id: Optional[str] = None) -> str:
        """Open an order-independent staging session for split zone reports."""
        sid = session_id or f"zone-session-{uuid.uuid4().hex[:12]}"
        if sid in self._zone_sessions:
            raise ValueError(f"zone screen session {sid!r} already open")
        _, drift_policy = self._active_policies(None)
        zone_policy = self._zone_screen_policy(drift_policy)
        self._zone_sessions[sid] = ZoneScreenSession(
            service=self.drift_guard, policy=drift_policy, zone_policy=zone_policy,
        )
        return sid

    def stage_zone_screen(self, session_id: str, observations: Sequence[ParcelObservation]) -> Dict[str, Any]:
        """Stage one split/shuffled batch into a zone screening session."""
        session = self._zone_sessions.get(session_id)
        if session is None:
            raise KeyError(f"unknown zone screen session {session_id!r}")
        added = session.add(observations)
        return {"session_id": session_id, "staged_new": added, "total_records": len(session)}

    def finalize_zone_screen_session(
        self,
        session_id: str,
        shard_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        expected_lock_rev: Optional[int] = None,
        cutoff_epoch_s: Optional[int] = None,
        commit: bool = True,
        persist_evidence: bool = True,
    ) -> Dict[str, Any]:
        """Finalize a staged session: screen the union and optionally commit retained rows."""
        session = self._zone_sessions.get(session_id)
        if session is None:
            raise KeyError(f"unknown zone screen session {session_id!r}")
        observations = session.observations()
        if not commit:
            report = self.screen_zone_report(observations, cutoff_epoch_s)
            return report.to_dict()
        head = self.wal.get_head_state()
        result = self.commit_zone_screen(
            observations,
            shard_id=shard_id or f"zone-session-{session_id}",
            idempotency_key=idempotency_key or f"zone-session-{session_id}-key",
            expected_lock_rev=head.lock_rev if expected_lock_rev is None else expected_lock_rev,
            cutoff_epoch_s=cutoff_epoch_s,
            persist_evidence=persist_evidence,
        )
        self._zone_sessions.pop(session_id, None)
        return result

    def close_zone_screen_session(self, session_id: str) -> None:
        """Discard a staging session without committing."""
        self._zone_sessions.pop(session_id, None)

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

    @staticmethod
    def _rank_signature(rankings: Sequence[Dict[str, Any]]) -> List[Tuple[str, int, float]]:
        """Compact comparable ranking signature (order + rounded score)."""
        return [(str(r["formulation_id"]), int(r["rank"]), float(r["final_score"])) for r in rankings]

    def _zone_parity_checks(self, zone_observations: Sequence[ParcelObservation]) -> Dict[str, Any]:
        """Prove split-batch / shuffled / session submissions match the whole batch."""
        checks: List[Dict[str, Any]] = []

        def compare(name: str, ref_ids: Sequence[str], ref_rank: Sequence[Dict[str, Any]],
                    cand_ids: Sequence[str], cand_rank: Sequence[Dict[str, Any]],
                    ref_digest: str = "", cand_digest: str = "") -> None:
            rank_diff = max(
                (abs(a[2] - b[2]) for a, b in zip(self._rank_signature(ref_rank), self._rank_signature(cand_rank))),
                default=0.0,
            )
            order_match = [r["formulation_id"] for r in ref_rank] == [r["formulation_id"] for r in cand_rank]
            ids_match = list(ref_ids) == list(cand_ids)
            digest_match = (not ref_digest or not cand_digest) or ref_digest == cand_digest
            passed = ids_match and order_match and rank_diff <= 1e-12 and digest_match
            checks.append({
                "name": name, "passed": passed, "retained_count": len(cand_ids),
                "max_score_diff": rank_diff, "retained_ids_match": ids_match,
                "ranking_order_match": order_match, "plan_digest_match": digest_match,
            })

        c_full = OrchardSprayCoordinator(db_path=":memory:", config_path=self.config_path) if getattr(self, "config_path", None) else OrchardSprayCoordinator(db_path=":memory:")
        c_split = c_shuffled = c_manual = c_session = None
        try:
            ref = c_full.commit_zone_screen(zone_observations, "parity-full", "parity-full-key", 1)
            ref_ids = ref["retained_parcel_ids"]
            ref_rank = ref["rankings"]
            ref_digest = ref["plan_digest"]

            # (a) Same zone split into arbitrary contiguous batches through the
            #     union-screen + per-part commit entry.
            parts = [list(zone_observations[i:i + 5]) for i in range(0, len(zone_observations), 5)]
            c_split = OrchardSprayCoordinator(db_path=":memory:")
            split = c_split.commit_zone_screen_parts(
                parts, "parity-split", "parity-split-key", 1,
            )
            compare("split_parts_union_screen", ref_ids, ref_rank,
                    split["retained_parcel_ids"], split["rankings"], ref_digest, split["plan_digest"])

            # (b) Shuffled arrival order of the whole report.
            import random as _random
            shuffled = list(zone_observations)
            _random.Random(20261209).shuffle(shuffled)
            c_shuffled = OrchardSprayCoordinator(db_path=":memory:")
            shuf = c_shuffled.commit_zone_screen(shuffled, "parity-shuffled", "parity-shuffled-key", 1)
            compare("shuffled_whole_report", ref_ids, ref_rank,
                    shuf["retained_parcel_ids"], shuf["rankings"], ref_digest, shuf["plan_digest"])

            # (c) Whole-plan retained set committed as multiple ledger shards.
            plan = c_full.screen_zone_report(zone_observations).zone("zone-orchard-a")
            retained = list(plan.retained_observations) if plan is not None else list(zone_observations)
            c_manual = OrchardSprayCoordinator(db_path=":memory:")
            rev = 1
            for idx in range(0, len(retained), 5):
                chunk = retained[idx:idx + 5]
                receipt = c_manual.commit_parcels(
                    chunk, f"manual-shard-{idx // 5}", f"manual-key-{idx // 5}", rev,
                    strict_version=False, strict_future=False,
                )
                rev = int(receipt["lock_rev"])
            manual_rank = c_manual.current_rankings()["rankings"]
            compare("retained_split_into_ledger_shards", ref_ids, ref_rank,
                    [o.parcel_id for o in retained], manual_rank)

            # (d) Stateful session: shuffled chunks staged out of order, finalized once.
            c_session = OrchardSprayCoordinator(db_path=":memory:")
            sid = c_session.open_zone_screen_session("parity-session")
            rng = _random.Random(77123)
            session_parts = [list(part) for part in parts]
            rng.shuffle(session_parts)
            for part in session_parts:
                rng.shuffle(part)
                c_session.stage_zone_screen(sid, part)
            sess = c_session.finalize_zone_screen_session(
                sid, shard_id="parity-session", idempotency_key="parity-session-key", expected_lock_rev=1,
            )
            compare("shuffled_split_session", ref_ids, ref_rank,
                    sess["retained_parcel_ids"], sess["rankings"], ref_digest, sess["plan_digest"])
        finally:
            for coord in (c_full, c_split, c_shuffled, c_manual, c_session):
                if coord is not None:
                    coord.close()
        return {"checks": checks, "all_passed": all(c["passed"] for c in checks)}

    def _zone_screen_perf_bench(self, item_count: int = 2000) -> Dict[str, Any]:
        """Measure screening latency and traced peak memory against the streaming baseline."""
        import random as _random
        rng = _random.Random(20261209)
        cutoff = self.cutoff_epoch_s
        fids = self.optimizer_policy.default_formulations
        workload: List[ParcelObservation] = []
        for i in range(item_count):
            wind = round(1.0 + rng.uniform(0.0, 5.5), 3)
            if i % 97 == 0:
                wind = round(11.0 + rng.uniform(0.0, 6.0), 3)
            elif i % 211 == 0:
                wind = round(7.5 + rng.uniform(0.0, 5.0), 3)
            workload.append(ParcelObservation(
                parcel_id=f"perf-{i:06d}", zone_id=f"zone-perf-{i % 4}",
                formulation_id=fids[i % len(fids)], forecast_epoch_s=cutoff - (i % 1800),
                rule_version="rule-v1", plot_status="fallow" if i % 13 == 0 else "active",
                canopy_lai=round(2.0 + rng.uniform(0.0, 3.0), 4),
                leaf_wetness_pct=round(30.0 + rng.uniform(0.0, 40.0), 3),
                relative_humidity_pct=round(50.0 + rng.uniform(0.0, 35.0), 3),
                pest_pressure_idx=round(0.3 + rng.uniform(0.0, 0.6), 4),
                wind_speed_mps=wind, efficacy_feedback=round(0.4 + rng.uniform(0.0, 0.5), 4),
                parcel_area_ha=round(1.0 + rng.uniform(0.1, 3.0), 3), observation_seq=i,
            ))

        _, drift_policy = self._active_policies(None)
        zone_policy = self._zone_screen_policy(drift_policy)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        screened = self.drift_guard.screen_zones(workload, drift_policy, zone_policy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        baseline = self.probe.run_memory_bench(item_count=item_count, chunk_size=64)
        bounded = (
            elapsed_ms <= max(5000.0, baseline.elapsed_ms * 4.0)
            and peak_bytes <= 8 * 1024 * 1024
            and len(screened.zones) == 4
        )
        return {
            "item_count": item_count,
            "screen_elapsed_ms": round(elapsed_ms, 3),
            "screen_peak_traced_bytes": int(peak_bytes),
            "screen_items_per_sec": round(item_count / max(elapsed_ms / 1000.0, 1e-6), 1),
            "baseline_elapsed_ms": baseline.elapsed_ms,
            "baseline_peak_traced_bytes": baseline.peak_traced_bytes,
            "baseline_items_per_sec": baseline.items_per_sec,
            "zone_count": len(screened.zones),
            "retained_count": len(screened.retained_parcel_ids),
            "bounded": bool(bounded),
        }

    def run_zone_screen_scenario(self) -> Dict[str, Any]:
        """Deterministic acceptance scenario for area screening and split parity."""
        cutoff = self.cutoff_epoch_s
        fids = tuple(self.optimizer_policy.default_formulations)

        def make_obs(pid: str, zone: str, wind: float, *, version: str = "rule-v1",
                     status: str = "active", epoch: Optional[int] = None, seq: int = 0) -> ParcelObservation:
            return ParcelObservation(
                parcel_id=pid, zone_id=zone, formulation_id=fids[seq % len(fids)],
                forecast_epoch_s=cutoff - 1000 + (seq % 500) if epoch is None else epoch,
                rule_version=version, plot_status=status,
                canopy_lai=round(2.6 + (seq % 5) * 0.13, 4),
                leaf_wetness_pct=42.0 + (seq % 7), relative_humidity_pct=62.0 + (seq % 6),
                pest_pressure_idx=round(0.55 + (seq % 4) * 0.05, 4),
                wind_speed_mps=wind, efficacy_feedback=round(0.72 + (seq % 5) * 0.03, 4),
                parcel_area_ha=2.0, observation_seq=seq,
            )

        # Zone A: a handful of extreme gusts among a calm low-wind microclimate,
        # plus one stale-rule plot and one future window plot.
        zone_a: List[ParcelObservation] = []
        calm_winds = [0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 1.0, 1.6, 2.2, 3.1, 0.6, 1.9, 2.5, 3.4]
        for i, wind in enumerate(calm_winds):
            zone_a.append(make_obs(f"a-calm-{i:02d}", "zone-orchard-a", wind, seq=i))
        zone_a.append(make_obs("a-gust-01", "zone-orchard-a", 14.2, seq=20))
        zone_a.append(make_obs("a-gust-02", "zone-orchard-a", 18.7, seq=21))
        zone_a.append(make_obs("a-stale-old", "zone-orchard-a", 2.2, version="rule-v0", seq=30))
        zone_a.append(make_obs("a-future", "zone-orchard-a", 2.0, epoch=cutoff + 120, seq=31))
        zone_a.append(make_obs("a-fallow", "zone-orchard-a", 12.0, status="fallow", seq=32))

        # Zone B: coordinated area-wide high-wind drift (all plots elevated).
        drift_winds = [7.4, 8.1, 9.3, 10.2, 11.6, 12.8, 13.4, 12.1, 10.9, 9.8, 8.6, 7.9]
        zone_b = [make_obs(f"b-drift-{i:02d}", "zone-drift-front", wind, seq=100 + i)
                  for i, wind in enumerate(drift_winds)]
        zone_b.append(make_obs("b-stale-old", "zone-drift-front", 3.0, version="rule-v1-old", seq=120))

        # Zone C: uniformly low wind micro-climate that must be preserved.
        low_winds = [0.4, 0.9, 1.2, 1.7, 2.1, 2.6, 3.1, 4.0]
        zone_c = [make_obs(f"c-lowwind-{i:02d}", "zone-low-wind", wind, seq=200 + i)
                  for i, wind in enumerate(low_winds)]

        all_observations = zone_a + zone_b + zone_c
        screen = self.screen_zone_report(all_observations)
        zones_by_id = {zone.zone_id: zone for zone in screen.zones}
        calm_ids = [f"a-calm-{i:02d}" for i in range(16)]
        drift_ids = [f"b-drift-{i:02d}" for i in range(12)]

        verdict_checks = {
            "zone_a_decision_trim_extremes": zones_by_id["zone-orchard-a"].decision == "trim_extremes",
            "zone_a_low_wind_microclimate_retained": all(
                pid in zones_by_id["zone-orchard-a"].retained_parcel_ids for pid in calm_ids
            ),
            "zone_a_only_extremes_trimmed": set(zones_by_id["zone-orchard-a"].trimmed_parcel_ids) == {"a-gust-01", "a-gust-02"},
            "zone_a_stale_rejected_only_itself": (
                zones_by_id["zone-orchard-a"].stale_count == 1
                and "a-stale-old" not in zones_by_id["zone-orchard-a"].retained_parcel_ids
                and zones_by_id["zone-orchard-a"].retained_count == 16
            ),
            "zone_b_decision_block_whole": zones_by_id["zone-drift-front"].decision == "block_zone",
            "zone_b_all_valid_plots_blocked": set(zones_by_id["zone-drift-front"].blocked_parcel_ids) == set(drift_ids),
            "zone_b_stale_rejected_only_itself": zones_by_id["zone-drift-front"].stale_count == 1,
            "zone_c_decision_accept_all": (
                zones_by_id["zone-low-wind"].decision == "accept_all"
                and zones_by_id["zone-low-wind"].retained_count == 8
            ),
            "evidence_carries_rule_and_basis": all(
                z.rule_code and z.evidence.get("basis") and z.plan_digest for z in screen.zones
            ),
        }

        committed = self.commit_zone_screen(
            all_observations, "zone-scenario", "zone-scenario-key", 1,
        )
        shard_ids = {row["shard_id"] for row in self.wal.list_shard_journal(status="COMMITTED")}
        audit_detail = json.dumps(self.wal.list_audit_events(limit=100), sort_keys=True, ensure_ascii=False)
        commit_blob = json.dumps(committed["commit_groups"], sort_keys=True)
        ledger_checks = {
            "blocked_zone_creates_no_shard": not any("zone-drift-front" in sid for sid in shard_ids),
            "trimmed_zone_committed_remaining": "zone-scenario:zone-orchard-a" in shard_ids,
            "lowwind_zone_committed": "zone-scenario:zone-low-wind" in shard_ids,
            "rejected_ids_never_in_commit_groups": all(
                pid not in commit_blob
                for pid in ("a-stale-old", "b-stale-old", "a-future", "a-fallow",
                            "a-gust-01", "a-gust-02", *drift_ids)
            ),
            "one_evidence_event_per_zone": len(committed["evidence_events"]) == 3,
            "block_basis_persisted_in_ledger": "coordinated_widespread_exceedance" in audit_detail,
            "stale_rejection_persisted_in_ledger": "a-stale-old" in audit_detail,
        }

        parity = self._zone_parity_checks(zone_a)
        performance = self._zone_screen_perf_bench(item_count=2000)

        all_passed = (
            all(verdict_checks.values())
            and all(ledger_checks.values())
            and parity["all_passed"]
            and bool(performance["bounded"])
        )
        return {
            "all_passed": all_passed,
            "verdict_checks": verdict_checks,
            "ledger_checks": ledger_checks,
            "parity": parity,
            "performance": performance,
            "plan_digest": screen.plan_digest,
            "decisions": {zid: z.decision for zid, z in sorted(zones_by_id.items())},
            "final_rankings": committed["rankings"],
            "final_lock_rev": committed["lock_rev"],
        }

    # Workflow-friendly alias for the built-in zone screening acceptance scenario.
    run_zone_screen = run_zone_screen_scenario
