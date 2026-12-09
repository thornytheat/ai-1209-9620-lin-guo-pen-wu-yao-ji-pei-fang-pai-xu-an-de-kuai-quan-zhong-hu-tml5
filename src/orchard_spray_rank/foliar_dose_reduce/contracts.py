"""Contracts for extended-precision cross-parcel sufficient statistics."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, Mapping, Tuple


@dataclass(frozen=True)
class DecimalAccumulatorState:
    """Shifted-baseline extended-precision accumulator for one scalar stream."""

    count: int = 0
    anchor: Decimal = Decimal("0")
    shifted_sum: Decimal = Decimal("0")
    shifted_sq_sum: Decimal = Decimal("0")

    def to_dict(self) -> Dict[str, object]:
        """Serialize exact decimal accumulator state without float truncation."""
        return {
            "count": self.count,
            "anchor": str(self.anchor),
            "shifted_sum": str(self.shifted_sum),
            "shifted_sq_sum": str(self.shifted_sq_sum),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "DecimalAccumulatorState":
        """Restore exact decimal accumulator state from serialized dictionary."""
        return cls(
            count=int(payload["count"]),
            anchor=Decimal(str(payload["anchor"])),
            shifted_sum=Decimal(str(payload["shifted_sum"])),
            shifted_sq_sum=Decimal(str(payload["shifted_sq_sum"])),
        )


@dataclass(frozen=True)
class FormulationAccumBucket:
    """Per-formulation sufficient statistics accumulated over active parcels."""

    formulation_id: str
    active_count: int = 0
    area_sum: Decimal = Decimal("0")
    efficacy_area_sum: Decimal = Decimal("0")
    feature_sums: Dict[str, Decimal] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Serialize bucket to lossless JSON-compatible representation."""
        return {
            "formulation_id": self.formulation_id,
            "active_count": self.active_count,
            "area_sum": str(self.area_sum),
            "efficacy_area_sum": str(self.efficacy_area_sum),
            "feature_sums": {k: str(v) for k, v in sorted(self.feature_sums.items())},
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "FormulationAccumBucket":
        """Reconstruct bucket from serialized representation."""
        raw_features = payload.get("feature_sums", {})
        feature_sums = {
            str(k): Decimal(str(v))
            for k, v in dict(raw_features).items()  # type: ignore[arg-type]
        }
        return cls(
            formulation_id=str(payload["formulation_id"]),
            active_count=int(payload["active_count"]),
            area_sum=Decimal(str(payload["area_sum"])),
            efficacy_area_sum=Decimal(str(payload["efficacy_area_sum"])),
            feature_sums=feature_sums,
        )


@dataclass(frozen=True)
class ParcelShardDigest:
    """Bounded-memory digest representing one parcel shard or merged shard tree."""

    shard_id: str
    rule_version: str
    generation_id: int
    active_count: int
    total_area_ha: Decimal
    global_feature_acc: Dict[str, DecimalAccumulatorState]
    formulation_acc: Dict[str, FormulationAccumBucket]
    canonical_checksum: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize shard digest for WAL persistence."""
        return {
            "shard_id": self.shard_id,
            "rule_version": self.rule_version,
            "generation_id": self.generation_id,
            "active_count": self.active_count,
            "total_area_ha": str(self.total_area_ha),
            "global_feature_acc": {
                k: v.to_dict() for k, v in sorted(self.global_feature_acc.items())
            },
            "formulation_acc": {
                k: v.to_dict() for k, v in sorted(self.formulation_acc.items())
            },
            "canonical_checksum": self.canonical_checksum,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "ParcelShardDigest":
        """Restore shard digest from WAL JSON dictionary."""
        raw_global = dict(payload["global_feature_acc"])  # type: ignore[arg-type]
        raw_form = dict(payload["formulation_acc"])  # type: ignore[arg-type]
        return cls(
            shard_id=str(payload["shard_id"]),
            rule_version=str(payload["rule_version"]),
            generation_id=int(payload["generation_id"]),
            active_count=int(payload["active_count"]),
            total_area_ha=Decimal(str(payload["total_area_ha"])),
            global_feature_acc={
                str(k): DecimalAccumulatorState.from_dict(v)
                for k, v in raw_global.items()
            },
            formulation_acc={
                str(k): FormulationAccumBucket.from_dict(v)
                for k, v in raw_form.items()
            },
            canonical_checksum=str(payload["canonical_checksum"]),
        )


@dataclass(frozen=True)
class FormulationSummary:
    """Materialized formulation ranking summary for downstream weight updates."""

    formulation_id: str
    active_count: int
    total_area_ha: float
    weighted_efficacy: float
    feature_means: Dict[str, float]
    dose_priority_index: float


@dataclass(frozen=True)
class ReducedOrchardState:
    """Reduced cross-parcel summary spanning all active formulations."""

    rule_version: str
    generation_id: int
    total_active_count: int
    total_area_ha: float
    formulation_summaries: Tuple[FormulationSummary, ...]
