"""Public contracts for spray formulation weight optimization and ranking."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Mapping, Tuple

DEFAULT_FORMULATIONS: Tuple[str, ...] = (
    "copper_hydroxide_wg",
    "spinosad_sc",
    "abamectin_ec",
    "potassium_phosphite_sl",
)


@dataclass(frozen=True)
class OptimizerPolicy:
    """Hyperparameters governing ranking weight updates and norm clipping."""

    learning_rate: float = 0.15
    weight_decay: float = 0.02
    gradient_clip_l2: float = 2.5
    min_weight: float = 0.05
    max_weight: float = 5.0
    default_formulations: Tuple[str, ...] = DEFAULT_FORMULATIONS


@dataclass(frozen=True)
class FormulationWeights:
    """Versioned formulation ranking weights and residual velocity state."""

    rule_version: str
    generation_id: int
    step_index: int
    weights: Dict[str, float]
    velocity: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize weights snapshot for WAL storage."""
        return {
            "rule_version": self.rule_version,
            "generation_id": self.generation_id,
            "step_index": self.step_index,
            "weights": {k: float(v) for k, v in sorted(self.weights.items())},
            "velocity": {k: float(v) for k, v in sorted(self.velocity.items())},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FormulationWeights":
        """Rehydrate weights snapshot from WAL dictionary."""
        raw_w = dict(payload["weights"])  # type: ignore[arg-type]
        raw_v = dict(payload.get("velocity", {}))  # type: ignore[arg-type]
        return cls(
            rule_version=str(payload["rule_version"]),
            generation_id=int(payload["generation_id"]),
            step_index=int(payload["step_index"]),
            weights={str(k): float(v) for k, v in raw_w.items()},
            velocity={str(k): float(v) for k, v in raw_v.items()},
        )


@dataclass(frozen=True)
class GradientAccumulator:
    """Extended-precision gradient buffer tied to a rule version and generation."""

    rule_version: str
    generation_id: int
    active_parcel_count: int = 0
    grad_by_formulation: Dict[str, Decimal] = field(default_factory=dict)
    area_by_formulation: Dict[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedFormulationScore:
    """Final ranked recommendation entry for a spray formulation."""

    formulation_id: str
    rank: int
    final_score: float
    base_weight: float
    dose_priority_index: float
