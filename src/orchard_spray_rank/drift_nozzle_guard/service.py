"""Wind-drift anomaly gate, extreme logit stabilization, and version fencing."""

import math
from typing import Dict, List, Sequence, Tuple

from orchard_spray_rank.fallow_slot_zero.contracts import NormalizedParcelSlot, ScaledParcelBatch
from orchard_spray_rank.parcel_plot_feed.contracts import DEFAULT_SENTINELS, INACTIVE_STATUSES, ParcelObservation

from .contracts import (
    DriftGuardPolicy,
    DriftVerdict,
    FutureWindowLeakError,
    GuardReport,
    StaleRuleVersionError,
)


class DriftNozzleGuardService:
    """Screens parcel observations for stale rule versions, future timestamps, and wind drift."""

    @staticmethod
    def _is_finite_non_sentinel(value: float) -> bool:
        if not math.isfinite(value):
            return False
        return all(abs(value - s) > 1e-9 for s in DEFAULT_SENTINELS)

    @staticmethod
    def stabilized_trust_distribution(
        raw_logits: Sequence[float], temperature: float = 1.25,
        max_logit_span: float = 700.0, min_trust_floor: float = 1e-4,
    ) -> Tuple[float, ...]:
        """Compute bounded exponential trust weights immune to overflow or full underflow."""
        if not raw_logits:
            return ()
        temp = max(temperature, 1e-6)
        scaled = [logit / temp if math.isfinite(logit) else -max_logit_span for logit in raw_logits]
        peak = max(scaled)
        exps = [0.0 if (v - peak) < -max_logit_span else math.exp(v - peak) for v in scaled]
        total = math.fsum(exps)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(raw_logits)
            return tuple(uniform for _ in raw_logits)
        raw_weights = [max(min_trust_floor, val / total) for val in exps]
        renorm = math.fsum(raw_weights)
        return tuple(w / renorm for w in raw_weights)

    @staticmethod
    def validate_shard_version(shard_rule_version: str, shard_generation_id: int, policy: DriftGuardPolicy) -> None:
        """Reject shards tagged with superseded rule versions or stale generations."""
        if shard_rule_version != policy.active_rule_version:
            raise StaleRuleVersionError(f"stale rule_version {shard_rule_version!r}; active is {policy.active_rule_version!r}")
        if shard_generation_id != policy.active_generation_id:
            raise StaleRuleVersionError(f"stale generation_id {shard_generation_id}; active is {policy.active_generation_id}")

    def screen_observations(
        self, observations: Sequence[ParcelObservation], policy: DriftGuardPolicy,
        strict_version: bool = False, strict_future: bool = False,
    ) -> GuardReport:
        """Gate stale/future/inactive observations and attenuate high wind-drift outliers."""
        candidate_indices: List[int] = []
        pre_verdicts: Dict[int, Tuple[bool, str]] = {}
        rejected_stale = rejected_future = rejected_inactive = 0

        for idx, obs in enumerate(observations):
            status = obs.plot_status.strip().lower()
            if status in INACTIVE_STATUSES or status != "active":
                rejected_inactive += 1
                pre_verdicts[idx] = (False, f"masked_inactive:{status}")
            elif obs.rule_version != policy.active_rule_version:
                rejected_stale += 1
                if strict_version:
                    raise StaleRuleVersionError(f"parcel {obs.parcel_id} carries stale rule_version {obs.rule_version!r}")
                pre_verdicts[idx] = (False, f"stale_rule_version:{obs.rule_version}")
            elif obs.forecast_epoch_s > policy.cutoff_epoch_s:
                rejected_future += 1
                if strict_future:
                    raise FutureWindowLeakError(f"parcel {obs.parcel_id} epoch {obs.forecast_epoch_s} exceeds {policy.cutoff_epoch_s}")
                pre_verdicts[idx] = (False, "future_forecast_blocked")
            elif not self._is_finite_non_sentinel(obs.wind_speed_mps):
                rejected_inactive += 1
                pre_verdicts[idx] = (False, "invalid_wind_sensor")
            else:
                candidate_indices.append(idx)

        raw_logits: List[float] = []
        outlier_flags: List[bool] = []
        attenuated_count = 0
        for idx in candidate_indices:
            excess = max(0.0, observations[idx].wind_speed_mps - policy.wind_threshold_mps)
            is_outlier = excess > policy.outlier_z_limit
            attenuated_count += int(is_outlier)
            outlier_flags.append(is_outlier)
            raw_logits.append(-excess * 1.5)

        trust_weights = self.stabilized_trust_distribution(
            raw_logits, policy.penalty_temperature, policy.max_logit_span, policy.min_trust_floor
        )
        trust_by_idx = {idx: (tw, out) for idx, tw, out in zip(candidate_indices, trust_weights, outlier_flags)}

        accepted_obs: List[ParcelObservation] = []
        verdicts: List[DriftVerdict] = []
        trust_map: Dict[str, float] = {}
        for idx, obs in enumerate(observations):
            if idx in pre_verdicts:
                accepted, reason = pre_verdicts[idx]
                verdicts.append(DriftVerdict(obs.parcel_id, accepted, reason, 0.0, False))
            else:
                trust_w, is_out = trust_by_idx[idx]
                accepted_obs.append(obs)
                trust_map[obs.parcel_id] = trust_w
                verdicts.append(DriftVerdict(obs.parcel_id, True, "attenuated_drift" if is_out else "accepted", trust_w, is_out))

        return GuardReport(
            policy.active_rule_version, policy.active_generation_id, tuple(accepted_obs), tuple(verdicts),
            rejected_stale, rejected_future, rejected_inactive, attenuated_count, trust_map,
        )

    def attenuate_scaled_batch(
        self, scaled_batch: ScaledParcelBatch, trust_weights: Dict[str, float], policy: DriftGuardPolicy,
    ) -> ScaledParcelBatch:
        """Apply drift trust weights to scaled parcel slots without disturbing masked zeros."""
        if scaled_batch.generation_id != policy.active_generation_id:
            raise StaleRuleVersionError(f"scaled batch generation {scaled_batch.generation_id} != active {policy.active_generation_id}")
        updated_slots: List[NormalizedParcelSlot] = []
        for slot in scaled_batch.slots:
            if not slot.is_active:
                updated_slots.append(slot)
                continue
            if slot.rule_version != policy.active_rule_version:
                raise StaleRuleVersionError(f"slot {slot.parcel_id} stale version {slot.rule_version}")
            drift_w = trust_weights.get(slot.parcel_id, 1.0)
            updated_slots.append(
                NormalizedParcelSlot(
                    slot.parcel_id, slot.zone_id, slot.formulation_id, slot.forecast_epoch_s,
                    slot.rule_version, True, slot.effective_area_weight * drift_w,
                    slot.scaled_features, slot.raw_suitability_score,
                    slot.confidence_weight * drift_w, slot.efficacy_feedback,
                )
            )
        return ScaledParcelBatch(tuple(updated_slots), scaled_batch.moments, scaled_batch.active_count, scaled_batch.masked_count, scaled_batch.generation_id)

    def summarize_zone_wind_shear(
        self,
        observations: Sequence[ParcelObservation],
        policy: DriftGuardPolicy,
    ) -> Dict[str, Dict[str, float]]:
        """Compute per-zone wind speed range and exceedance counts over valid active plots."""
        report = self.screen_observations(observations, policy, strict_version=False, strict_future=False)
        by_zone: Dict[str, List[float]] = {}
        for obs in report.accepted_observations:
            by_zone.setdefault(obs.zone_id, []).append(obs.wind_speed_mps)
        summary: Dict[str, Dict[str, float]] = {}
        for zone_id in sorted(by_zone):
            speeds = by_zone[zone_id]
            peak = max(speeds)
            floor = min(speeds)
            exceed = sum(1 for s in speeds if s > policy.wind_threshold_mps)
            summary[zone_id] = {
                "active_count": float(len(speeds)),
                "peak_wind_mps": peak,
                "shear_span_mps": peak - floor,
                "exceedance_count": float(exceed),
            }
        return summary

    @staticmethod
    def quarantine_counts(report: GuardReport) -> Dict[str, int]:
        """Return structured breakdown of accepted and quarantined parcel counts."""
        return {
            "accepted": len(report.accepted_observations),
            "rejected_stale": report.rejected_stale_count,
            "rejected_future": report.rejected_future_count,
            "rejected_inactive": report.rejected_inactive_count,
            "attenuated_drift": report.attenuated_drift_count,
        }
