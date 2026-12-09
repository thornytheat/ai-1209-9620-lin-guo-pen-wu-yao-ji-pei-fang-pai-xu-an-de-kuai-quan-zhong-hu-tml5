"""Formulation ranking weight updates, gradient clipping, and rollback buffer isolation."""

from decimal import Decimal, localcontext
import math
from typing import Dict, List, Tuple

from orchard_spray_rank.fallow_slot_zero.contracts import ScaledParcelBatch
from orchard_spray_rank.foliar_dose_reduce.contracts import ReducedOrchardState

from .contracts import (
    FormulationWeights,
    GradientAccumulator,
    OptimizerPolicy,
    RankedFormulationScore,
)


def _dec(val: float) -> Decimal:
    return Decimal(str(float(val)))


class SprayWeightStepService:
    """Applies clipped formulation weight steps and enforces generation isolation."""

    PRECISION = 34

    @staticmethod
    def initial_weights(
        rule_version: str, generation_id: int = 1, policy: OptimizerPolicy = OptimizerPolicy(),
    ) -> FormulationWeights:
        """Create neutral initial formulation weights for a rule generation."""
        fids = sorted(policy.default_formulations)
        return FormulationWeights(rule_version, generation_id, 0, {f: 1.0 for f in fids}, {f: 0.0 for f in fids})

    @staticmethod
    def zero_grad_accumulator(rule_version: str, generation_id: int = 1) -> GradientAccumulator:
        """Instantiate an empty gradient accumulator bound to a rule generation."""
        return GradientAccumulator(rule_version, generation_id, 0, {}, {})

    def accumulate_scaled_slot_grads(
        self, accumulator: GradientAccumulator, scaled_batch: ScaledParcelBatch,
    ) -> GradientAccumulator:
        """Accumulate active parcel slot gradients while skipping masked slots."""
        if scaled_batch.generation_id != accumulator.generation_id:
            raise ValueError(f"stale generation_id in scaled batch: {scaled_batch.generation_id} != {accumulator.generation_id}")
        grads, areas = dict(accumulator.grad_by_formulation), dict(accumulator.area_by_formulation)
        active_count = accumulator.active_parcel_count
        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            for slot in scaled_batch.slots:
                if not slot.is_active:
                    continue
                if slot.rule_version != accumulator.rule_version:
                    raise ValueError(f"stale rule_version slot {slot.parcel_id}: {slot.rule_version} != {accumulator.rule_version}")
                active_count += 1
                signal = (_dec(slot.efficacy_feedback) - Decimal("0.5")) + Decimal("0.15") * _dec(slot.raw_suitability_score)
                weight_term = _dec(slot.effective_area_weight) + _dec(slot.confidence_weight)
                fid = slot.formulation_id
                grads[fid] = grads.get(fid, Decimal("0")) + signal * weight_term
                areas[fid] = areas.get(fid, Decimal("0")) + _dec(slot.effective_area_weight)
        return GradientAccumulator(accumulator.rule_version, accumulator.generation_id, active_count, grads, areas)

    def accumulate_reduced_state(
        self, accumulator: GradientAccumulator, reduced_state: ReducedOrchardState,
    ) -> GradientAccumulator:
        """Compute deterministic formulation gradients from reduced orchard summaries."""
        if reduced_state.rule_version != accumulator.rule_version:
            raise ValueError(f"rule_version mismatch: {reduced_state.rule_version} != {accumulator.rule_version}")
        if reduced_state.generation_id != accumulator.generation_id:
            raise ValueError(f"generation_id mismatch: {reduced_state.generation_id} != {accumulator.generation_id}")
        grads, areas = dict(accumulator.grad_by_formulation), dict(accumulator.area_by_formulation)
        total_area_d = _dec(max(reduced_state.total_area_ha, 1e-9))
        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            for summary in reduced_state.formulation_summaries:
                area_share = _dec(summary.total_area_ha) / total_area_d
                signal = _dec(summary.weighted_efficacy) - Decimal("0.5") + Decimal("0.20") * _dec(summary.dose_priority_index)
                fid = summary.formulation_id
                grads[fid] = grads.get(fid, Decimal("0")) + signal * area_share
                areas[fid] = areas.get(fid, Decimal("0")) + _dec(summary.total_area_ha)
        return GradientAccumulator(
            accumulator.rule_version, accumulator.generation_id,
            accumulator.active_parcel_count + reduced_state.total_active_count, grads, areas,
        )

    def merge_accumulators(self, left: GradientAccumulator, right: GradientAccumulator) -> GradientAccumulator:
        """Associatively combine two gradient accumulators from the same generation."""
        if left.rule_version != right.rule_version:
            raise ValueError(f"cannot merge accumulators across versions: {left.rule_version} vs {right.rule_version}")
        if left.generation_id != right.generation_id:
            raise ValueError(f"cannot merge accumulators across generations: {left.generation_id} vs {right.generation_id}")
        all_fids = sorted(set(left.grad_by_formulation) | set(right.grad_by_formulation))
        with localcontext() as ctx:
            ctx.prec = self.PRECISION
            merged_grads = {f: left.grad_by_formulation.get(f, Decimal("0")) + right.grad_by_formulation.get(f, Decimal("0")) for f in all_fids}
            merged_areas = {f: left.area_by_formulation.get(f, Decimal("0")) + right.area_by_formulation.get(f, Decimal("0")) for f in all_fids}
        return GradientAccumulator(left.rule_version, left.generation_id, left.active_parcel_count + right.active_parcel_count, merged_grads, merged_areas)

    def apply_step(
        self, weights: FormulationWeights, accumulator: GradientAccumulator, policy: OptimizerPolicy,
    ) -> FormulationWeights:
        """Apply L2-clipped gradient step with weight decay and bounded clamping."""
        if weights.rule_version != accumulator.rule_version:
            raise ValueError(f"stale accumulator rule_version {accumulator.rule_version} for {weights.rule_version}")
        if weights.generation_id != accumulator.generation_id:
            raise ValueError(f"stale accumulator generation {accumulator.generation_id} for {weights.generation_id}")
        all_fids = sorted(set(weights.weights) | set(accumulator.grad_by_formulation))
        grad_floats = {fid: float(accumulator.grad_by_formulation.get(fid, Decimal("0"))) for fid in all_fids}
        sq_norm = math.fsum(g * g for g in grad_floats.values())
        l2_norm = math.sqrt(sq_norm) if sq_norm > 0.0 else 0.0
        clip_scale = policy.gradient_clip_l2 / l2_norm if l2_norm > policy.gradient_clip_l2 and l2_norm > 0.0 else 1.0

        new_weights: Dict[str, float] = {}
        new_velocity: Dict[str, float] = {}
        for fid in all_fids:
            clipped_g = grad_floats[fid] * clip_scale
            updated = weights.weights.get(fid, 1.0) * (1.0 - policy.weight_decay) + policy.learning_rate * clipped_g
            new_weights[fid] = round(min(policy.max_weight, max(policy.min_weight, updated)), 12)
            new_velocity[fid] = round(clipped_g, 12)
        return FormulationWeights(weights.rule_version, weights.generation_id, weights.step_index + 1, new_weights, new_velocity)

    def reset_for_rollback(
        self, restored_weights: FormulationWeights, new_generation_id: int,
    ) -> Tuple[FormulationWeights, GradientAccumulator]:
        """Rebind restored snapshot to new generation and purge residual velocity/grads."""
        clean_weights = FormulationWeights(
            restored_weights.rule_version, new_generation_id, restored_weights.step_index,
            dict(restored_weights.weights), {fid: 0.0 for fid in restored_weights.weights},
        )
        return clean_weights, self.zero_grad_accumulator(restored_weights.rule_version, new_generation_id)

    @staticmethod
    def rank_formulations(
        weights: FormulationWeights, reduced_state: ReducedOrchardState,
    ) -> Tuple[RankedFormulationScore, ...]:
        """Produce deterministic descending formulation ranking with tie-break by ID."""
        summary_map = {item.formulation_id: item for item in reduced_state.formulation_summaries}
        scored: List[Tuple[float, str, float, float]] = []
        for fid in sorted(set(weights.weights) | set(summary_map)):
            base_w = weights.weights.get(fid, 1.0)
            summary = summary_map.get(fid)
            dose_idx = summary.dose_priority_index if summary is not None else 0.0
            scored.append((round(base_w * (1.0 + 0.35 * dose_idx), 12), fid, base_w, dose_idx))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return tuple(
            RankedFormulationScore(fid, idx + 1, final_score, base_w, dose_idx)
            for idx, (final_score, fid, base_w, dose_idx) in enumerate(scored)
        )
