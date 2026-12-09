"""Shifted-baseline feature normalization, fallow zero-contribution, and variance guard."""

from decimal import Decimal, localcontext
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from orchard_spray_rank.parcel_plot_feed.contracts import (
    FEATURE_KEYS,
    MaskedParcelBatch,
    ParcelObservation,
)

from .contracts import FeatureMomentStats, NormalizedParcelSlot, ScaledParcelBatch, ScalingConfig


def _dec(value: float) -> Decimal:
    return Decimal(str(float(value)))


class FallowSlotZeroService:
    """Scales active parcel features with large-offset stability and zero-masked isolation."""

    @staticmethod
    def estimate_feature_moment(values: Sequence[float], feature_key: str, variance_floor: float = 1e-9) -> FeatureMomentStats:
        """Compute shifted-baseline mean and variance using 34-digit decimal precision."""
        n = len(values)
        if n == 0:
            return FeatureMomentStats(feature_key, 0, 0.0, 0.0, 0.0, 1.0, True, True)
        with localcontext() as ctx:
            ctx.prec = 34
            anchor, n_dec = _dec(values[0]), Decimal(n)
            shifted_sum, shifted_sq_sum = Decimal("0"), Decimal("0")
            for val in values:
                delta = _dec(val) - anchor
                shifted_sum += delta
                shifted_sq_sum += delta * delta
            mean_f = float(anchor + shifted_sum / n_dec)
            raw_var = max(Decimal("0"), (shifted_sq_sum - (shifted_sum * shifted_sum) / n_dec) / n_dec)
            var_f, anchor_f = float(raw_var), float(anchor)
        flat = var_f <= variance_floor
        return FeatureMomentStats(feature_key, n, anchor_f, mean_f, var_f, 1.0 if flat else math.sqrt(var_f), flat, False)

    def estimate_batch_moments(self, batch: MaskedParcelBatch, config: ScalingConfig) -> Dict[str, FeatureMomentStats]:
        """Estimate feature moments strictly over active non-masked parcels."""
        active_cols: Dict[str, List[float]] = {key: [] for key in FEATURE_KEYS}
        for obs, is_active in zip(batch.observations, batch.active_mask):
            if is_active:
                fmap = obs.feature_map()
                for key in FEATURE_KEYS:
                    active_cols[key].append(fmap[key])
        return {key: self.estimate_feature_moment(active_cols[key], key, config.variance_floor) for key in FEATURE_KEYS}

    @staticmethod
    def stabilized_confidence_weights(
        raw_scores: Sequence[float], active_mask: Sequence[bool],
        temperature: float = 1.25, max_logit_span: float = 700.0,
    ) -> Tuple[float, ...]:
        """Normalize exponential suitability weights using max-anchored log-domain shifts."""
        if not raw_scores:
            return ()
        temp = max(temperature, 1e-6)
        active_idx = [i for i, flag in enumerate(active_mask) if flag]
        if not active_idx:
            return tuple(0.0 for _ in raw_scores)
        logits = [raw_scores[i] / temp if math.isfinite(raw_scores[i]) else 0.0 for i in active_idx]
        peak = max(logits)
        exps = [0.0 if (lg - peak) < -max_logit_span else math.exp(lg - peak) for lg in logits]
        total_exp = math.fsum(exps)
        if total_exp <= 0.0 or not math.isfinite(total_exp):
            active_weights = [1.0 / len(active_idx) for _ in active_idx]
        else:
            active_weights = [val / total_exp for val in exps]
        result = [0.0 for _ in raw_scores]
        for pos, weight in zip(active_idx, active_weights):
            result[pos] = weight
        return tuple(result)

    @staticmethod
    def _compute_raw_suitability(obs: ParcelObservation, scaled: Mapping[str, float]) -> float:
        wind_penalty = max(0.0, obs.wind_speed_mps - 4.0) * 0.35
        return (
            0.40 * scaled["pest_pressure_idx"] + 0.30 * scaled["canopy_lai"]
            + 0.20 * scaled["leaf_wetness_pct"] + 0.10 * scaled["relative_humidity_pct"] - wind_penalty
        )

    def scale_batch(
        self, batch: MaskedParcelBatch, config: ScalingConfig, generation_id: int = 1,
        precomputed_moments: Optional[Mapping[str, FeatureMomentStats]] = None,
    ) -> ScaledParcelBatch:
        """Normalize active parcel slots and force exact zero vectors on masked slots."""
        moments = dict(precomputed_moments) if precomputed_moments is not None else self.estimate_batch_moments(batch, config)
        active_area_sum = Decimal("0")
        if config.area_normalize:
            with localcontext() as ctx:
                ctx.prec = 34
                for obs, is_active in zip(batch.observations, batch.active_mask):
                    if is_active:
                        active_area_sum += _dec(obs.parcel_area_ha)

        scaled_per_slot: List[Dict[str, float]] = []
        raw_scores: List[float] = []
        area_weights: List[float] = []
        zero_vec = {key: 0.0 for key in FEATURE_KEYS}

        for obs, is_active in zip(batch.observations, batch.active_mask):
            if not is_active:
                scaled_per_slot.append(dict(zero_vec))
                raw_scores.append(0.0)
                area_weights.append(0.0)
                continue
            fmap = obs.feature_map()
            scaled_map: Dict[str, float] = {}
            with localcontext() as ctx:
                ctx.prec = 34
                for key in FEATURE_KEYS:
                    stat = moments[key]
                    scaled_map[key] = 0.0 if (stat.empty_bucket or stat.flat_plot_guarded) else float((_dec(fmap[key]) - _dec(stat.mean)) / _dec(stat.std_dev))
                area_w = float(_dec(obs.parcel_area_ha) / active_area_sum) if (config.area_normalize and active_area_sum > Decimal("0")) else float(obs.parcel_area_ha)
            scaled_per_slot.append(scaled_map)
            raw_scores.append(self._compute_raw_suitability(obs, scaled_map))
            area_weights.append(area_w)

        conf_weights = self.stabilized_confidence_weights(raw_scores, batch.active_mask, config.suitability_temperature, config.max_logit_span)
        slots = tuple(
            NormalizedParcelSlot(
                obs.parcel_id, obs.zone_id, obs.formulation_id, obs.forecast_epoch_s, obs.rule_version,
                is_active, area_weights[i] if is_active else 0.0,
                scaled_per_slot[i] if is_active else dict(zero_vec),
                raw_scores[i] if is_active else 0.0,
                conf_weights[i] if is_active else 0.0,
                obs.efficacy_feedback if is_active else 0.0,
            )
            for i, (obs, is_active) in enumerate(zip(batch.observations, batch.active_mask))
        )
        return ScaledParcelBatch(slots, moments, batch.active_count, batch.masked_count, generation_id)

    @staticmethod
    def merge_feature_moments(
        left: FeatureMomentStats,
        right: FeatureMomentStats,
        variance_floor: float = 1e-9,
    ) -> FeatureMomentStats:
        """Merge two shifted-baseline feature moments associatively in extended precision."""
        if left.feature_key != right.feature_key:
            raise ValueError(f"feature_key mismatch: {left.feature_key} != {right.feature_key}")
        if left.empty_bucket or left.active_count == 0:
            return right
        if right.empty_bucket or right.active_count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = 34
            n_l, n_r = Decimal(left.active_count), Decimal(right.active_count)
            n_tot = n_l + n_r
            m_l, m_r = _dec(left.mean), _dec(right.mean)
            v_l, v_r = _dec(left.variance), _dec(right.variance)
            combined_mean = (n_l * m_l + n_r * m_r) / n_tot
            delta = m_r - m_l
            combined_ss = n_l * v_l + n_r * v_r + (delta * delta * n_l * n_r) / n_tot
            combined_var = max(0.0, float(combined_ss / n_tot))
        flat = combined_var <= variance_floor
        return FeatureMomentStats(
            feature_key=left.feature_key,
            active_count=left.active_count + right.active_count,
            anchor_offset=min(left.anchor_offset, right.anchor_offset),
            mean=float(combined_mean),
            variance=combined_var,
            std_dev=1.0 if flat else math.sqrt(combined_var),
            flat_plot_guarded=flat,
            empty_bucket=False,
        )

    @staticmethod
    def summarize_mask_coverage(scaled: ScaledParcelBatch) -> Dict[str, float]:
        """Compute active coverage and total active area weight over a scaled batch."""
        total = len(scaled.slots)
        if total == 0:
            return {"active_ratio": 0.0, "masked_ratio": 0.0, "active_area_weight_sum": 0.0}
        area_sum = math.fsum(slot.effective_area_weight for slot in scaled.slots if slot.is_active)
        return {
            "active_ratio": scaled.active_count / total,
            "masked_ratio": scaled.masked_count / total,
            "active_area_weight_sum": area_sum,
        }
