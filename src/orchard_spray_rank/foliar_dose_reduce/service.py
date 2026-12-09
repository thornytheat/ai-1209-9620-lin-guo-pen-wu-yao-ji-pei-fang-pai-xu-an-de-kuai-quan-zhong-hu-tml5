"""Deterministic cross-parcel sufficient-statistic accumulation and tree reduction."""

from decimal import Decimal, localcontext
import hashlib
import json
import math
from typing import Dict, List, Mapping, Sequence

from orchard_spray_rank.fallow_slot_zero.contracts import FeatureMomentStats
from orchard_spray_rank.parcel_plot_feed.contracts import FEATURE_KEYS, MaskedParcelBatch

from .contracts import (
    DecimalAccumulatorState,
    FormulationAccumBucket,
    FormulationSummary,
    ParcelShardDigest,
    ReducedOrchardState,
)


def _dec(val: float) -> Decimal:
    return Decimal(str(float(val)))


class FoliarDoseReduceService:
    """Reduces masked parcel shards into order-invariant formulation statistics."""

    PRECISION = 34

    @classmethod
    def merge_scalar_acc(cls, left: DecimalAccumulatorState, right: DecimalAccumulatorState) -> DecimalAccumulatorState:
        """Associatively and commutatively combine two shifted decimal accumulators."""
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        with localcontext() as ctx:
            ctx.prec = cls.PRECISION
            target_anchor = min(left.anchor, right.anchor)
            l_shift, r_shift = left.anchor - target_anchor, right.anchor - target_anchor
            l_n, r_n = Decimal(left.count), Decimal(right.count)
            l_s1 = left.shifted_sum + l_n * l_shift
            l_s2 = left.shifted_sq_sum + Decimal("2") * l_shift * left.shifted_sum + l_n * l_shift * l_shift
            r_s1 = right.shifted_sum + r_n * r_shift
            r_s2 = right.shifted_sq_sum + Decimal("2") * r_shift * right.shifted_sum + r_n * r_shift * r_shift
            return DecimalAccumulatorState(left.count + right.count, target_anchor, l_s1 + r_s1, l_s2 + r_s2)

    @classmethod
    def subtract_scalar_acc(cls, total: DecimalAccumulatorState, delta: DecimalAccumulatorState) -> DecimalAccumulatorState:
        """Cancel a retracted shard accumulator from the running aggregate."""
        if delta.count == 0 or total.count == 0:
            return total
        remaining = total.count - delta.count
        if remaining <= 0:
            return DecimalAccumulatorState()
        with localcontext() as ctx:
            ctx.prec = cls.PRECISION
            shift, d_n = delta.anchor - total.anchor, Decimal(delta.count)
            d_s1 = delta.shifted_sum + d_n * shift
            d_s2 = delta.shifted_sq_sum + Decimal("2") * shift * delta.shifted_sum + d_n * shift * shift
            new_s2 = max(Decimal("0"), total.shifted_sq_sum - d_s2)
            return DecimalAccumulatorState(remaining, total.anchor, total.shifted_sum - d_s1, new_s2)

    @classmethod
    def _merge_formulation_buckets(cls, left: FormulationAccumBucket, right: FormulationAccumBucket) -> FormulationAccumBucket:
        with localcontext() as ctx:
            ctx.prec = cls.PRECISION
            merged_features = {k: left.feature_sums.get(k, Decimal("0")) + right.feature_sums.get(k, Decimal("0")) for k in FEATURE_KEYS}
            return FormulationAccumBucket(
                formulation_id=left.formulation_id, active_count=left.active_count + right.active_count,
                area_sum=left.area_sum + right.area_sum,
                efficacy_area_sum=left.efficacy_area_sum + right.efficacy_area_sum,
                feature_sums=merged_features,
            )

    @staticmethod
    def _digest_checksum(
        rule_version: str, generation_id: int, active_count: int, total_area: Decimal,
        global_acc: Mapping[str, DecimalAccumulatorState], form_acc: Mapping[str, FormulationAccumBucket],
    ) -> str:
        payload = {
            "rule_version": rule_version, "generation_id": generation_id,
            "active_count": active_count, "total_area_ha": str(total_area),
            "global": {k: v.to_dict() for k, v in sorted(global_acc.items())},
            "formulations": {k: v.to_dict() for k, v in sorted(form_acc.items())},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]

    def accumulate_raw_batch(
        self, batch: MaskedParcelBatch, shard_id: str, rule_version: str, generation_id: int = 1,
    ) -> ParcelShardDigest:
        """Build a bounded-memory sufficient-statistic digest from a masked batch."""
        global_acc = {key: DecimalAccumulatorState() for key in FEATURE_KEYS}
        form_acc: Dict[str, FormulationAccumBucket] = {}
        total_area, active_count = Decimal("0"), 0

        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            for obs, is_active in zip(batch.observations, batch.active_mask):
                if not is_active:
                    continue
                active_count += 1
                area_d, eff_d = _dec(obs.parcel_area_ha), _dec(obs.efficacy_feedback)
                total_area += area_d
                fmap = obs.feature_map()
                for key in FEATURE_KEYS:
                    single = DecimalAccumulatorState(1, _dec(fmap[key]), Decimal("0"), Decimal("0"))
                    global_acc[key] = self.merge_scalar_acc(global_acc[key], single)
                bucket = form_acc.get(obs.formulation_id)
                if bucket is None:
                    form_acc[obs.formulation_id] = FormulationAccumBucket(
                        obs.formulation_id, 1, area_d, area_d * eff_d,
                        {key: _dec(fmap[key]) * area_d for key in FEATURE_KEYS},
                    )
                else:
                    form_acc[obs.formulation_id] = FormulationAccumBucket(
                        obs.formulation_id, bucket.active_count + 1, bucket.area_sum + area_d,
                        bucket.efficacy_area_sum + area_d * eff_d,
                        {key: bucket.feature_sums[key] + _dec(fmap[key]) * area_d for key in FEATURE_KEYS},
                    )

        checksum = self._digest_checksum(rule_version, generation_id, active_count, total_area, global_acc, form_acc)
        return ParcelShardDigest(shard_id, rule_version, generation_id, active_count, total_area, global_acc, form_acc, checksum)

    def merge_digests(self, left: ParcelShardDigest, right: ParcelShardDigest, merged_shard_id: str = "merged") -> ParcelShardDigest:
        """Combine two compatible shard digests associatively."""
        if left.rule_version != right.rule_version:
            raise ValueError(f"rule_version mismatch: {left.rule_version} != {right.rule_version}")
        if left.generation_id != right.generation_id:
            raise ValueError(f"generation_id mismatch: {left.generation_id} != {right.generation_id}")
        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            merged_global = {
                k: self.merge_scalar_acc(left.global_feature_acc.get(k, DecimalAccumulatorState()), right.global_feature_acc.get(k, DecimalAccumulatorState()))
                for k in FEATURE_KEYS
            }
            merged_forms: Dict[str, FormulationAccumBucket] = {}
            for fid in sorted(set(left.formulation_acc) | set(right.formulation_acc)):
                b_l, b_r = left.formulation_acc.get(fid), right.formulation_acc.get(fid)
                if b_l is not None and b_r is not None:
                    merged_forms[fid] = self._merge_formulation_buckets(b_l, b_r)
                else:
                    merged_forms[fid] = b_l if b_l is not None else b_r  # type: ignore[assignment]
            total_area, total_count = left.total_area_ha + right.total_area_ha, left.active_count + right.active_count
        checksum = self._digest_checksum(left.rule_version, left.generation_id, total_count, total_area, merged_global, merged_forms)
        return ParcelShardDigest(merged_shard_id, left.rule_version, left.generation_id, total_count, total_area, merged_global, merged_forms, checksum)

    def tree_reduce_shards(self, shards: Sequence[ParcelShardDigest], rule_version: str, generation_id: int = 1) -> ParcelShardDigest:
        """Reduce an arbitrary sequence of parcel shards via canonical binary tree."""
        if not shards:
            empty_global = {key: DecimalAccumulatorState() for key in FEATURE_KEYS}
            return ParcelShardDigest(
                "empty", rule_version, generation_id, 0, Decimal("0"), empty_global, {},
                self._digest_checksum(rule_version, generation_id, 0, Decimal("0"), empty_global, {}),
            )
        for shard in shards:
            if shard.rule_version != rule_version or shard.generation_id != generation_id:
                raise ValueError(f"shard {shard.shard_id} version/generation mismatch")
        layer = sorted(shards, key=lambda s: s.shard_id)
        step = 0
        while len(layer) > 1:
            next_layer: List[ParcelShardDigest] = []
            for idx in range(0, len(layer), 2):
                if idx + 1 < len(layer):
                    next_layer.append(self.merge_digests(layer[idx], layer[idx + 1], f"tree-L{step}-{idx // 2}"))
                else:
                    next_layer.append(layer[idx])
            layer, step = next_layer, step + 1
        return layer[0]

    def subtract_shard(self, aggregate: ParcelShardDigest, retracted: ParcelShardDigest, result_shard_id: str = "retracted-state") -> ParcelShardDigest:
        """Remove a late or retracted shard's exact contribution from an aggregate."""
        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            updated_global = {
                k: self.subtract_scalar_acc(aggregate.global_feature_acc.get(k, DecimalAccumulatorState()), retracted.global_feature_acc.get(k, DecimalAccumulatorState()))
                for k in FEATURE_KEYS
            }
            updated_forms: Dict[str, FormulationAccumBucket] = {}
            for fid, bucket in aggregate.formulation_acc.items():
                ret = retracted.formulation_acc.get(fid)
                if ret is None:
                    updated_forms[fid] = bucket
                    continue
                rem_count, rem_area = bucket.active_count - ret.active_count, bucket.area_sum - ret.area_sum
                if rem_count <= 0 or rem_area <= Decimal("0"):
                    continue
                updated_forms[fid] = FormulationAccumBucket(
                    fid, rem_count, rem_area, bucket.efficacy_area_sum - ret.efficacy_area_sum,
                    {k: bucket.feature_sums.get(k, Decimal("0")) - ret.feature_sums.get(k, Decimal("0")) for k in FEATURE_KEYS},
                )
            rem_area = max(Decimal("0"), aggregate.total_area_ha - retracted.total_area_ha)
            rem_count = max(0, aggregate.active_count - retracted.active_count)
        checksum = self._digest_checksum(aggregate.rule_version, aggregate.generation_id, rem_count, rem_area, updated_global, updated_forms)
        return ParcelShardDigest(result_shard_id, aggregate.rule_version, aggregate.generation_id, rem_count, rem_area, updated_global, updated_forms, checksum)

    @classmethod
    def to_feature_moments(cls, digest: ParcelShardDigest, variance_floor: float = 1e-9) -> Dict[str, FeatureMomentStats]:
        """Materialize FeatureMomentStats from extended-precision shard accumulators."""
        moments: Dict[str, FeatureMomentStats] = {}
        with localcontext() as ctx:
            ctx.prec = cls.PRECISION
            for key in FEATURE_KEYS:
                acc = digest.global_feature_acc.get(key, DecimalAccumulatorState())
                if acc.count <= 0:
                    moments[key] = FeatureMomentStats(key, 0, 0.0, 0.0, 0.0, 1.0, True, True)
                    continue
                n_dec = Decimal(acc.count)
                mean_dec = acc.anchor + acc.shifted_sum / n_dec
                var_dec = max(Decimal("0"), (acc.shifted_sq_sum - (acc.shifted_sum * acc.shifted_sum) / n_dec) / n_dec)
                var_f = float(var_dec)
                flat = var_f <= variance_floor
                moments[key] = FeatureMomentStats(key, acc.count, float(acc.anchor), float(mean_dec), var_f, 1.0 if flat else math.sqrt(var_f), flat, False)
        return moments

    @classmethod
    def summarize_state(cls, digest: ParcelShardDigest, variance_floor: float = 1e-9) -> ReducedOrchardState:
        """Convert shard digest into deterministic per-formulation summaries."""
        moments = cls.to_feature_moments(digest, variance_floor=variance_floor)
        summaries: List[FormulationSummary] = []
        with localcontext() as ctx:
            ctx.prec = cls.PRECISION
            for fid in sorted(digest.formulation_acc):
                bucket = digest.formulation_acc[fid]
                if bucket.active_count <= 0 or bucket.area_sum <= Decimal("0"):
                    continue
                weighted_eff = float(bucket.efficacy_area_sum / bucket.area_sum)
                feat_means: Dict[str, float] = {}
                z_sum = 0.0
                for key in FEATURE_KEYS:
                    f_mean = float(bucket.feature_sums[key] / bucket.area_sum)
                    feat_means[key] = f_mean
                    m = moments[key]
                    if not m.empty_bucket and not m.flat_plot_guarded:
                        z_sum += (f_mean - m.mean) / m.std_dev
                summaries.append(
                    FormulationSummary(fid, bucket.active_count, float(bucket.area_sum), weighted_eff, feat_means, weighted_eff + 0.12 * (z_sum / len(FEATURE_KEYS)))
                )
        return ReducedOrchardState(digest.rule_version, digest.generation_id, digest.active_count, float(digest.total_area_ha), tuple(summaries))
