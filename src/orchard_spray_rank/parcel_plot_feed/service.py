"""Parcel spray-candidate ingestion, fallow masking, and future-window gating."""

import hashlib
import json
import math
from typing import Dict, Iterable, List, Sequence, Tuple

from .contracts import (
    FEATURE_KEYS,
    FeedPolicy,
    MaskedParcelBatch,
    ParcelObservation,
    ParcelSlicePlan,
)


class ParcelPlotFeedService:
    """Validates parcel candidates, enforces causal weather windows, and slices batches."""

    @staticmethod
    def is_valid_scalar(value: float, sentinels: Sequence[float]) -> bool:
        """Return True only when value is finite and distinct from missing sentinels."""
        if not math.isfinite(value):
            return False
        for sentinel in sentinels:
            if abs(value - sentinel) <= 1e-9:
                return False
        return True

    def evaluate_mask(
        self, obs: ParcelObservation, policy: FeedPolicy
    ) -> Tuple[bool, str]:
        """Determine whether a parcel record contributes or is masked out."""
        status = obs.plot_status.strip().lower()
        if status == "padded":
            return False, "padded_slot"
        if status in policy.inactive_statuses or status != "active":
            return False, f"inactive_status:{status}"
        if obs.forecast_epoch_s > policy.cutoff_epoch_s:
            return False, "future_forecast_window"
        if not math.isfinite(obs.parcel_area_ha) or obs.parcel_area_ha <= policy.min_area_ha:
            return False, "nonpositive_area"

        scalars = (
            obs.canopy_lai,
            obs.leaf_wetness_pct,
            obs.relative_humidity_pct,
            obs.pest_pressure_idx,
            obs.wind_speed_mps,
            obs.efficacy_feedback,
        )
        for scalar in scalars:
            if not self.is_valid_scalar(scalar, policy.sentinel_values):
                return False, "sentinel_or_nonfinite"
        return True, "active"

    @staticmethod
    def compute_canonical_digest(
        observations: Sequence[ParcelObservation],
        active_mask: Sequence[bool],
    ) -> str:
        """Hash active observations in canonical order for parity verification."""
        hasher = hashlib.sha256()
        active_items = [
            obs.to_dict()
            for obs, is_active in zip(observations, active_mask)
            if is_active
        ]
        encoded = json.dumps(active_items, sort_keys=True, separators=(",", ":"))
        hasher.update(encoded.encode("utf-8"))
        return hasher.hexdigest()

    def ingest_batch(
        self,
        observations: Iterable[ParcelObservation],
        policy: FeedPolicy,
        sort_canonical: bool = True,
    ) -> MaskedParcelBatch:
        """Canonicalize incoming records and attach deterministic zero-contribution masks."""
        items = list(observations)
        if sort_canonical:
            items.sort(key=lambda item: item.canonical_key())

        mask_flags: List[bool] = []
        reasons: List[str] = []
        future_ids: List[str] = []
        active_count = 0
        masked_count = 0
        padded_count = 0

        for obs in items:
            is_active, reason = self.evaluate_mask(obs, policy)
            mask_flags.append(is_active)
            reasons.append(reason)
            if is_active:
                active_count += 1
            else:
                masked_count += 1
                if reason == "padded_slot":
                    padded_count += 1
                elif reason == "future_forecast_window":
                    future_ids.append(obs.parcel_id)

        obs_tuple = tuple(items)
        mask_tuple = tuple(mask_flags)
        digest = self.compute_canonical_digest(obs_tuple, mask_tuple)
        return MaskedParcelBatch(
            observations=obs_tuple,
            active_mask=mask_tuple,
            masked_reasons=tuple(reasons),
            gated_future_ids=tuple(future_ids),
            active_count=active_count,
            masked_count=masked_count,
            padded_count=padded_count,
            canonical_digest=digest,
        )

    def slice_micro_batches(
        self,
        batch: MaskedParcelBatch,
        micro_batch_size: int,
    ) -> ParcelSlicePlan:
        """Split a masked parcel batch into micro-batches without altering canonical order."""
        if micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")

        slices: List[MaskedParcelBatch] = []
        total = len(batch.observations)
        for start in range(0, total, micro_batch_size):
            end = min(start + micro_batch_size, total)
            sub_obs = batch.observations[start:end]
            sub_mask = batch.active_mask[start:end]
            sub_reasons = batch.masked_reasons[start:end]
            sub_future = tuple(
                obs.parcel_id
                for obs, reason in zip(sub_obs, sub_reasons)
                if reason == "future_forecast_window"
            )
            sub_active = sum(1 for flag in sub_mask if flag)
            sub_padded = sum(1 for reason in sub_reasons if reason == "padded_slot")
            slices.append(
                MaskedParcelBatch(
                    observations=sub_obs,
                    active_mask=sub_mask,
                    masked_reasons=sub_reasons,
                    gated_future_ids=sub_future,
                    active_count=sub_active,
                    masked_count=len(sub_obs) - sub_active,
                    padded_count=sub_padded,
                    canonical_digest=self.compute_canonical_digest(sub_obs, sub_mask),
                )
            )

        return ParcelSlicePlan(
            slices=tuple(slices),
            total_observations=total,
            active_total=batch.active_count,
        )

    def partition_by_zone(
        self,
        observations: Iterable[ParcelObservation],
        policy: FeedPolicy,
    ) -> Dict[str, MaskedParcelBatch]:
        """Group parcel observations by orchard micro-climate zone shard."""
        grouped: Dict[str, List[ParcelObservation]] = {}
        for obs in observations:
            grouped.setdefault(obs.zone_id, []).append(obs)
        return {
            zone_id: self.ingest_batch(zone_items, policy, sort_canonical=True)
            for zone_id, zone_items in sorted(grouped.items())
        }

    @staticmethod
    def pad_to_batch_size(
        observations: Sequence[ParcelObservation],
        target_size: int,
        rule_version: str = "rule-v1",
        cutoff_epoch_s: int = 1765200000,
    ) -> Tuple[ParcelObservation, ...]:
        """Append explicit padded slots with sentinel coordinates to align tensor batches."""
        result = list(observations)
        idx = 0
        while len(result) < target_size:
            result.append(
                ParcelObservation(
                    parcel_id=f"__pad_parcel_{idx}",
                    zone_id="__pad_zone",
                    formulation_id="__pad_formulation",
                    forecast_epoch_s=cutoff_epoch_s,
                    rule_version=rule_version,
                    plot_status="padded",
                    canopy_lai=-9999.0,
                    leaf_wetness_pct=-9999.0,
                    relative_humidity_pct=-9999.0,
                    pest_pressure_idx=-9999.0,
                    wind_speed_mps=-9999.0,
                    efficacy_feedback=-9999.0,
                    parcel_area_ha=0.0,
                    observation_seq=10_000_000 + idx,
                )
            )
            idx += 1
        return tuple(result)

    @staticmethod
    def active_feature_rows(batch: MaskedParcelBatch) -> List[Dict[str, float]]:
        """Extract feature dictionaries only for active non-masked parcels."""
        rows: List[Dict[str, float]] = []
        for obs, is_active in zip(batch.observations, batch.active_mask):
            if not is_active:
                continue
            rows.append({key: obs.feature_map()[key] for key in FEATURE_KEYS})
        return rows
