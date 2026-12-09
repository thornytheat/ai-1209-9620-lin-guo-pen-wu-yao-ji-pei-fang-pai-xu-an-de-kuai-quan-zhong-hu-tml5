"""Wind-drift anomaly gate, extreme logit stabilization, and version fencing."""

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from orchard_spray_rank.fallow_slot_zero.contracts import NormalizedParcelSlot, ScaledParcelBatch
from orchard_spray_rank.parcel_plot_feed.contracts import DEFAULT_SENTINELS, INACTIVE_STATUSES, ParcelObservation

from .contracts import (
    DISPOSITION_BLOCKED_ZONE,
    DISPOSITION_REJECTED_FUTURE,
    DISPOSITION_REJECTED_INACTIVE,
    DISPOSITION_REJECTED_INVALID,
    DISPOSITION_REJECTED_STALE,
    DISPOSITION_RETAINED,
    DISPOSITION_TRIMMED_EXTREME,
    ZONE_DECISION_ACCEPT_ALL,
    ZONE_DECISION_BLOCK_ZONE,
    ZONE_DECISION_TRIM_EXTREMES,
    DriftGuardPolicy,
    DriftVerdict,
    FutureWindowLeakError,
    GuardReport,
    StaleRuleVersionError,
    ZoneScreenBatchReport,
    ZoneScreenPolicy,
    ZoneParcelVerdict,
    ZoneScreenReport,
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

    # ------------------------------------------------------------------
    # Zone (片区) screening: whole-area block vs isolated-extreme trim
    # ------------------------------------------------------------------

    @staticmethod
    def resolve_zone_policy(
        policy: Optional[Any] = None, zone_policy: Optional[ZoneScreenPolicy] = None,
    ) -> Tuple[DriftGuardPolicy, ZoneScreenPolicy]:
        """Resolve the legacy gate policy and the zone decision thresholds."""
        if isinstance(policy, DriftGuardPolicy):
            guard_policy = policy
        elif isinstance(policy, ZoneScreenPolicy):
            guard_policy = DriftGuardPolicy(
                wind_threshold_mps=policy.wind_threshold_mps,
                zone_extreme_wind_mps=policy.extreme_wind_mps,
            )
        elif policy is None:
            guard_policy = DriftGuardPolicy()
        else:
            raise TypeError(f"unsupported screening policy type: {type(policy)!r}")
        if isinstance(zone_policy, ZoneScreenPolicy):
            zone = zone_policy
        elif isinstance(policy, ZoneScreenPolicy):
            zone = policy
        else:
            zone = ZoneScreenPolicy.from_guard_policy(guard_policy)
        return guard_policy, zone

    @staticmethod
    def _valid_telemetry(obs: ParcelObservation) -> bool:
        """Finite, non-sentinel agronomic scalars and a positive area weight."""
        if not math.isfinite(obs.parcel_area_ha) or obs.parcel_area_ha <= 1e-6:
            return False
        for value in (
            obs.canopy_lai, obs.leaf_wetness_pct, obs.relative_humidity_pct,
            obs.pest_pressure_idx, obs.wind_speed_mps, obs.efficacy_feedback,
        ):
            if not math.isfinite(value):
                return False
            if any(abs(value - sentinel) <= 1e-9 for sentinel in DEFAULT_SENTINELS):
                return False
        return True

    def _classify_zone_gate(
        self, obs: ParcelObservation, guard_policy: DriftGuardPolicy,
    ) -> Optional[Tuple[str, str]]:
        """Apply the independent per-parcel hard gates.

        Returns ``None`` when the parcel is eligible for the zone wind decision,
        otherwise ``(disposition, reason)``. Expired-rule parcels only condemn
        themselves here; they never fail the whole batch.
        """
        status = obs.plot_status.strip().lower()
        if status in INACTIVE_STATUSES or status != "active":
            return DISPOSITION_REJECTED_INACTIVE, f"masked_inactive:{status}"
        if obs.rule_version != guard_policy.active_rule_version:
            return DISPOSITION_REJECTED_STALE, f"stale_rule_version:{obs.rule_version}"
        if obs.forecast_epoch_s > guard_policy.cutoff_epoch_s:
            return DISPOSITION_REJECTED_FUTURE, "future_forecast_blocked"
        if not self._is_finite_non_sentinel(obs.wind_speed_mps):
            return DISPOSITION_REJECTED_INVALID, "invalid_wind_sensor"
        if not self._valid_telemetry(obs):
            return DISPOSITION_REJECTED_INVALID, "sentinel_or_nonfinite_telemetry_or_area"
        return None

    @staticmethod
    def _wind_quantiles(speeds: Sequence[float]) -> Tuple[float, float, float, float]:
        """Return (min, median, mean, max) for a non-empty speed sequence."""
        ordered = sorted(speeds)
        n = len(ordered)
        median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) * 0.5
        return ordered[0], median, math.fsum(ordered) / n, ordered[-1]

    @staticmethod
    def _plan_digest(zone_id: str, decision: str, rule_code: str,
                     zone_policy: ZoneScreenPolicy,
                     verdicts: Sequence[ZoneParcelVerdict]) -> str:
        """Stable content digest of a zone plan (order-independent input)."""
        payload = {
            "zone_id": zone_id,
            "decision": decision,
            "rule_code": rule_code,
            "policy": zone_policy.to_dict(),
            "verdicts": [(v.parcel_id, v.disposition, v.reason) for v in verdicts],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:24]

    def screen_zone(
        self,
        observations: Sequence[ParcelObservation],
        policy: Optional[Any] = None,
        zone_id: Optional[str] = None,
        zone_policy: Optional[ZoneScreenPolicy] = None,
    ) -> ZoneScreenReport:
        """Screen one zone (片区) and decide block-whole vs trim-extremes.

        The decision is a deterministic pure function of the complete zone
        population: canonical ordering, fixed thresholds, and no dependence on
        arrival order or batch partitioning.
        """
        guard_policy, zp = self.resolve_zone_policy(policy, zone_policy)
        items = sorted(observations, key=lambda obs: obs.canonical_key())
        resolved_zone = zone_id or (items[0].zone_id if items else "zone-unknown")

        gate_verdicts: Dict[int, Tuple[str, str]] = {}
        candidates: List[ParcelObservation] = []
        counters = {"stale": 0, "future": 0, "inactive": 0, "invalid": 0}
        for idx, obs in enumerate(items):
            gate = self._classify_zone_gate(obs, guard_policy)
            if gate is None:
                candidates.append(obs)
            else:
                disposition, reason = gate
                gate_verdicts[idx] = gate
                if disposition == DISPOSITION_REJECTED_STALE:
                    counters["stale"] += 1
                elif disposition == DISPOSITION_REJECTED_FUTURE:
                    counters["future"] += 1
                elif disposition == DISPOSITION_REJECTED_INACTIVE:
                    counters["inactive"] += 1
                else:
                    counters["invalid"] += 1

        speeds = [obs.wind_speed_mps for obs in candidates]
        n = len(candidates)
        if n:
            wind_min, wind_median, wind_mean, wind_max = self._wind_quantiles(speeds)
        else:
            wind_min = wind_median = wind_mean = wind_max = 0.0

        exceed_flags = [w > zp.wind_threshold_mps for w in speeds]
        extreme_flags = [w > zp.extreme_wind_mps for w in speeds]
        exceed_count = sum(1 for flag in exceed_flags if flag)
        extreme_count = sum(1 for flag in extreme_flags if flag)
        exceed_ratio = exceed_count / n if n else 0.0
        extreme_ratio = extreme_count / n if n else 0.0

        coordinated = (
            n >= max(1, zp.min_candidate_count)
            and exceed_count >= zp.coordinated_min_exceed
            and exceed_ratio >= zp.coordinated_exceed_ratio
        )
        # "Few extreme plots" is reported as evidence against the configured
        # trim caps; the trim action itself removes exactly the extreme tail
        # and always keeps every calm/low-wind micro-climate plot.
        isolated_extremes = (
            extreme_count > 0
            and extreme_count <= zp.extreme_trim_max_count
            and extreme_ratio <= zp.extreme_trim_max_ratio
        )

        basis: List[str] = [
            f"candidate_count={n}",
            f"exceedance(wind>{zp.wind_threshold_mps:g})={exceed_count} ratio={exceed_ratio:.4f} "
            f"block_requires>={zp.coordinated_min_exceed} and ratio>={zp.coordinated_exceed_ratio:g}",
            f"extreme(wind>{zp.extreme_wind_mps:g})={extreme_count} ratio={extreme_ratio:.4f} "
            f"trim_caps_count<={zp.extreme_trim_max_count} ratio<={zp.extreme_trim_max_ratio:g} "
            f"(isolated={isolated_extremes})",
            f"wind_min={wind_min:.3f} median={wind_median:.3f} mean={wind_mean:.3f} max={wind_max:.3f}",
        ]

        if coordinated:
            decision, rule_code = ZONE_DECISION_BLOCK_ZONE, "coordinated_widespread_exceedance"
            rationale = (
                f"Zone {resolved_zone} shows coordinated area-wide wind drift "
                f"({exceed_count}/{n} plots above {zp.wind_threshold_mps:g} m/s, "
                f"ratio {exceed_ratio:.2f}); whole zone is intercepted pending re-check."
            )
        elif extreme_count > 0:
            decision, rule_code = ZONE_DECISION_TRIM_EXTREMES, "isolated_extreme_trim"
            rationale = (
                f"Zone {resolved_zone} has {extreme_count} extreme wind plot(s) "
                f"above {zp.extreme_wind_mps:g} m/s (exceedance ratio {exceed_ratio:.2f}, "
                f"below the whole-zone block threshold); those extremes are removed while "
                "the low-wind micro-climate plots are retained and ranked."
            )
        else:
            decision, rule_code = ZONE_DECISION_ACCEPT_ALL, "wind_within_limits"
            rationale = (
                f"Zone {resolved_zone} wind is within screening limits "
                f"(max {wind_max:.2f} m/s <= extreme cutoff {zp.extreme_wind_mps:g} m/s); all plots retained."
            )

        verdicts: List[ZoneParcelVerdict] = []
        retained_obs: List[ParcelObservation] = []
        trimmed_ids: List[str] = []
        blocked_ids: List[str] = []
        retained_ids: List[str] = []
        candidate_idx = 0
        for idx, obs in enumerate(items):
            wind = obs.wind_speed_mps if math.isfinite(obs.wind_speed_mps) else None
            excess = max(0.0, obs.wind_speed_mps - zp.wind_threshold_mps) if wind is not None else 0.0
            if idx in gate_verdicts:
                disposition, reason = gate_verdicts[idx]
                verdicts.append(ZoneParcelVerdict(
                    obs.parcel_id, resolved_zone, disposition, reason, wind, excess, False, False,
                ))
                continue

            is_extreme = extreme_flags[candidate_idx]
            if decision == ZONE_DECISION_BLOCK_ZONE:
                disposition = DISPOSITION_BLOCKED_ZONE
                reason = f"zone_blocked:{rule_code}"
                retained = False
                blocked_ids.append(obs.parcel_id)
            elif is_extreme:
                disposition = DISPOSITION_TRIMMED_EXTREME
                reason = f"extreme_wind>{zp.extreme_wind_mps:g}_mps"
                retained = False
                trimmed_ids.append(obs.parcel_id)
            else:
                disposition = DISPOSITION_RETAINED
                reason = "retained" if decision == ZONE_DECISION_ACCEPT_ALL else "retained_calm_microclimate"
                retained = True
                retained_obs.append(obs)
                retained_ids.append(obs.parcel_id)
            verdicts.append(ZoneParcelVerdict(
                obs.parcel_id, resolved_zone, disposition, reason, wind, excess, is_extreme, retained,
            ))
            candidate_idx += 1

        evidence: Dict[str, Any] = {
            "rule_code": rule_code,
            "decision_predicates": {
                "coordinated_exceedance": coordinated,
                "isolated_extremes": isolated_extremes,
                "any_extreme_tail": extreme_count > 0,
            },
            "basis": basis,
            "thresholds": zp.to_dict(),
            "counts": {
                "total": len(items),
                "candidates": n,
                "stale": counters["stale"],
                "future": counters["future"],
                "inactive": counters["inactive"],
                "invalid": counters["invalid"],
                "exceedance": exceed_count,
                "extreme": extreme_count,
                "retained": len(retained_obs),
                "trimmed": len(trimmed_ids),
                "blocked": len(blocked_ids),
            },
            "wind_stats_mps": {
                "min": wind_min, "median": wind_median, "mean": wind_mean, "max": wind_max,
            },
        }
        plan_digest = self._plan_digest(resolved_zone, decision, rule_code, zp, tuple(verdicts))
        return ZoneScreenReport(
            zone_id=resolved_zone, decision=decision, rationale=rationale, rule_code=rule_code,
            total_count=len(items), candidate_count=n, retained_count=len(retained_obs),
            stale_count=counters["stale"], future_count=counters["future"],
            inactive_count=counters["inactive"], invalid_count=counters["invalid"],
            exceedance_count=exceed_count, extreme_count=extreme_count,
            exceedance_ratio=exceed_ratio, extreme_ratio=extreme_ratio,
            wind_min_mps=wind_min, wind_median_mps=wind_median,
            wind_mean_mps=wind_mean, wind_max_mps=wind_max,
            coordinated_exceedance=coordinated, isolated_extremes=isolated_extremes,
            trimmed_parcel_ids=tuple(trimmed_ids), blocked_parcel_ids=tuple(blocked_ids),
            retained_parcel_ids=tuple(retained_ids), verdicts=tuple(verdicts),
            retained_observations=tuple(retained_obs), policy=zp, evidence=evidence,
            plan_digest=plan_digest,
        )

    def screen_zones(
        self,
        observations: Sequence[ParcelObservation],
        policy: Optional[Any] = None,
        zone_policy: Optional[ZoneScreenPolicy] = None,
    ) -> ZoneScreenBatchReport:
        """Screen every zone present in the payload, sorted by zone id."""
        guard_policy, zp = self.resolve_zone_policy(policy, zone_policy)
        grouped: Dict[str, List[ParcelObservation]] = {}
        for obs in observations:
            grouped.setdefault(obs.zone_id, []).append(obs)

        zone_reports: List[ZoneScreenReport] = []
        for zone_id in sorted(grouped):
            zone_reports.append(self.screen_zone(
                grouped[zone_id], guard_policy, zone_id=zone_id, zone_policy=zp,
            ))

        retained_obs: List[ParcelObservation] = []
        retained_ids: List[str] = []
        quarantined_ids: List[str] = []
        decision_counts: Dict[str, int] = {}
        for report in zone_reports:
            decision_counts[report.decision] = decision_counts.get(report.decision, 0) + 1
            retained_obs.extend(report.retained_observations)
            retained_ids.extend(report.retained_parcel_ids)
            retained_set = set(report.retained_parcel_ids)
            for verdict in report.verdicts:
                if verdict.parcel_id not in retained_set or not verdict.retained:
                    quarantined_ids.append(verdict.parcel_id)

        digest_payload = {
            "rule_version": guard_policy.active_rule_version,
            "generation_id": guard_policy.active_generation_id,
            "zones": [(z.zone_id, z.decision, z.plan_digest) for z in zone_reports],
        }
        batch_digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        return ZoneScreenBatchReport(
            rule_version=guard_policy.active_rule_version,
            generation_id=guard_policy.active_generation_id,
            zones=tuple(zone_reports), total_count=len(observations),
            retained_observations=tuple(retained_obs),
            retained_parcel_ids=tuple(retained_ids),
            quarantined_parcel_ids=tuple(quarantined_ids),
            decision_counts=dict(sorted(decision_counts.items())),
            plan_digest=batch_digest,
        )

    def screen_zone_parts(
        self,
        parts: Sequence[Sequence[ParcelObservation]],
        policy: Optional[Any] = None,
        zone_policy: Optional[ZoneScreenPolicy] = None,
    ) -> ZoneScreenBatchReport:
        """Screen the union of split batches as one zone population.

        This is the partition-consistent entry: chunks may arrive in any order
        or be shuffled; the decision and retained set equal a single whole-batch
        screening of their concatenation.
        """
        union: List[ParcelObservation] = []
        for part in parts:
            union.extend(part)
        return self.screen_zones(union, policy=policy, zone_policy=zone_policy)


class ZoneScreenSession:
    """Order-independent staging session for split / reordered zone reports.

    Parcels are deduplicated by canonical key so a shuffled re-report or a
    repeated delivery does not double-count. ``finalize`` screens the complete
    accumulated zone population exactly as if it had arrived in one batch.
    """

    def __init__(
        self,
        service: Optional[DriftNozzleGuardService] = None,
        policy: Optional[Any] = None,
        zone_policy: Optional[ZoneScreenPolicy] = None,
    ) -> None:
        self.service = service or DriftNozzleGuardService()
        self.policy = policy
        self.zone_policy = zone_policy
        self._records: Dict[Tuple[Any, ...], ParcelObservation] = {}

    def add(self, observations: Iterable[ParcelObservation]) -> int:
        """Stage one batch of parcels; return the number of new canonical keys."""
        added = 0
        for obs in observations:
            key = obs.canonical_key()
            if key not in self._records:
                self._records[key] = obs
                added += 1
        return added

    def __len__(self) -> int:
        return len(self._records)

    def observations(self) -> Tuple[ParcelObservation, ...]:
        """Return all staged parcels in canonical order."""
        return tuple(sorted(self._records.values(), key=lambda obs: obs.canonical_key()))

    def finalize(self) -> ZoneScreenBatchReport:
        """Screen the full staged population with the deterministic zone kernel."""
        return self.service.screen_zones(
            self.observations(), policy=self.policy, zone_policy=self.zone_policy,
        )
