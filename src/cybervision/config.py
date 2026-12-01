"""Typed configuration models (pydantic) and YAML loading with ``extends`` inheritance.

Course rules that can be checked statically are enforced here as validators, so an
invalid experiment cannot even be configured: >=3 classifier seeds, >=2 synthetic
ratios, <=64 features, checkpoints at least hourly, variant semantics for A/B/C.
Identical A/B/C budgets come from a shared ``gan_base.yaml`` (checked in tests).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cybervision.utils.io import read_yaml, repo_root

MAX_FEATURES = 64
MATRIX_SIDE = 8


class StrictModel(BaseModel):
    """Base model rejecting unknown keys (catches typos in YAML)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- data


class SplitConfig(StrictModel):
    """Temporal split *within each attack window* (class x day), never by day."""

    train_frac: float = Field(0.70, gt=0.0, lt=1.0)
    val_frac_of_train: float = Field(0.15, gt=0.0, lt=0.5)
    window_keys: tuple[str, ...] = ("label", "day")
    timestamp_column: str = "timestamp"


class ReducedRegimeConfig(StrictModel):
    """Simulated scarcity: subsample the *train* partition of minority classes only."""

    fractions: tuple[float, ...] = (0.01, 0.05, 0.10)
    minority_classes: tuple[str, ...] = ()
    auto_minority_threshold: float = Field(0.01, gt=0.0, lt=0.5)
    min_rows_per_class: int = Field(20, ge=1)
    seed: int = Field(0, ge=0)

    @field_validator("fractions")
    @classmethod
    def _fractions_in_range(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if not v or any(not 0.0 < f <= 1.0 for f in v):
            raise ValueError("fractions must be non-empty and in (0, 1]")
        return tuple(sorted(set(v)))


class ScalerConfig(StrictModel):
    kind: Literal["log_minmax", "minmax", "quantile"] = "log_minmax"
    feature_range: tuple[float, float] = (-1.0, 1.0)
    fit_on: Literal["reduced_train"] = "reduced_train"

    @field_validator("feature_range")
    @classmethod
    def _ordered_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] >= v[1]:
            raise ValueError("feature_range must be (low, high) with low < high")
        return v


class FeatureSelectionConfig(StrictModel):
    max_features: int = Field(MAX_FEATURES, ge=1, le=MAX_FEATURES)
    min_variance: float = Field(1e-8, ge=0.0)
    max_abs_correlation: float = Field(0.98, gt=0.0, le=1.0)
    always_keep: tuple[str, ...] = ()
    correlation_sample_rows: int = Field(400_000, ge=1_000)
    fit_regime: str = "reduced_1pct"  # smallest nested regime: valid for every regime


class ClockConfig(StrictModel):
    """CIC-IDS2017 timestamps use a 12-hour clock without AM/PM (ADR-012)."""

    twelve_hour_clock: bool = True
    workday_start_hour: int = Field(8, ge=1, le=12)
    workday_end_hour: int = Field(18, ge=13, le=24)


class DataConfig(StrictModel):
    source: Literal["engelen2021", "cic_generated_labelled_flows"] = "engelen2021"
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    splits_dir: Path = Path("data/splits")
    results_dir: Path = Path("results")
    raw_glob: str = "*.csv"
    raw_encoding: str = "latin-1"
    identifier_columns: tuple[str, ...]
    drop_columns: tuple[str, ...] = ()
    excluded_classes: tuple[str, ...] = ()
    class_groups: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    benign_label: str = "BENIGN"
    clock: ClockConfig = ClockConfig()
    conflicting_duplicates: Literal["drop_all", "keep_first"] = "drop_all"
    constraints_path: Path = Path("configs/constraints.yaml")
    max_real_violation_rate: float = Field(0.001, ge=0.0, lt=1.0)
    fast_dev_fraction: float = Field(0.02, gt=0.0, le=1.0)
    split: SplitConfig = SplitConfig()
    reduced: ReducedRegimeConfig = ReducedRegimeConfig()
    scaler: ScalerConfig = ScalerConfig()
    features: FeatureSelectionConfig = FeatureSelectionConfig()

    @model_validator(mode="after")
    def _excluded_not_grouped(self) -> DataConfig:
        grouped = {m for members in self.class_groups.values() for m in members}
        clash = grouped & set(self.excluded_classes)
        if clash:
            raise ValueError(f"classes both excluded and grouped: {sorted(clash)}")
        if self.benign_label in self.reduced.minority_classes:
            raise ValueError("the benign class cannot be a reduced minority class")
        if self.split.timestamp_column not in self.identifier_columns:
            raise ValueError("the timestamp must be an identifier column (never a feature)")
        if self.features.fit_regime not in self.regime_names():
            raise ValueError(f"features.fit_regime must be one of {self.regime_names()}")
        return self

    def regime_names(self) -> tuple[str, ...]:
        """``reduced_1pct``, ``reduced_5pct``, ... plus ``full`` (no reduction)."""
        return (*(regime_name(f) for f in self.reduced.fractions), "full")


def regime_name(fraction: float) -> str:
    """0.01 -> ``reduced_1pct``; 0.005 -> ``reduced_0p5pct``."""
    pct = round(fraction * 100, 6)
    text = f"{pct:g}".replace(".", "p")
    return f"reduced_{text}pct"


# ---------------------------------------------------------------------- constraints


class OrderingConstraint(StrictModel):
    """Chain ``a <= b <= c ...`` (e.g. min <= mean <= max)."""

    name: str
    chain: tuple[str, ...] = Field(min_length=2)


class TotalConsistencyConstraint(StrictModel):
    """``total ~= (count + count_offset) * mean`` within a relative tolerance."""

    name: str
    total: str
    count: str
    mean: str
    rel_tol: float = Field(0.05, gt=0.0)
    count_offset: int = 0


class ConstraintsConfig(StrictModel):
    """Declarative plausibility constraints, applied in the *denormalised* space."""

    non_negative: tuple[str, ...] = ()
    integer: tuple[str, ...] = ()
    binary_flag: tuple[str, ...] = ()
    ordering: tuple[OrderingConstraint, ...] = ()
    total_consistency: tuple[TotalConsistencyConstraint, ...] = ()

    def referenced_features(self) -> set[str]:
        """Every feature name referenced by any constraint."""
        names = set(self.non_negative) | set(self.integer) | set(self.binary_flag)
        for o in self.ordering:
            names.update(o.chain)
        for t in self.total_consistency:
            names.update((t.total, t.count, t.mean))
        return names

    @model_validator(mode="after")
    def _unique_names(self) -> ConstraintsConfig:
        names = [o.name for o in self.ordering] + [t.name for t in self.total_consistency]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate constraint names: {sorted(dupes)}")
        return self


# ------------------------------------------------------------------------------ GAN


class GeneratorConfig(StrictModel):
    arch: Literal["mlp", "conv"] = "mlp"
    latent_dim: int = Field(64, ge=1)
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    class_embedding_dim: int = Field(16, ge=1)
    multi_layer_embedding: bool = False


class CriticConfig(StrictModel):
    hidden_dims: tuple[int, ...] = (256, 256, 256)
    conditioning: Literal["concat", "projection"] = "concat"
    class_embedding_dim: int = Field(16, ge=1)
    # BatchNorm couples samples in a batch and invalidates the per-sample gradient penalty.
    normalization: Literal["none", "layernorm"] = "none"


class TrainingConfig(StrictModel):
    iterations: int = Field(20_000, ge=1)
    batch_size: int = Field(256, ge=2)
    n_critic: int = Field(5, ge=1)
    gp_lambda: float = Field(10.0, ge=0.0)
    lr_generator: float = Field(1e-4, gt=0.0)
    lr_critic: float = Field(1e-4, gt=0.0)
    betas: tuple[float, float] = (0.0, 0.9)
    amp: bool = True
    checkpoint_every_minutes: float = Field(30.0, gt=0.0, le=60.0)
    seed: int = Field(0, ge=0)
    balanced_class_sampling: bool = False


class PlausibilityConfig(StrictModel):
    enabled: bool = False
    weight: float = Field(0.0, ge=0.0)
    constraints_path: Path = Path("configs/constraints.yaml")

    @model_validator(mode="after")
    def _weight_iff_enabled(self) -> PlausibilityConfig:
        if self.enabled != (self.weight > 0):
            raise ValueError("plausibility.enabled must be True iff weight > 0")
        return self


class AuxClassLossConfig(StrictModel):
    """Optional frozen auxiliary classifier loss (variant C). Never the evaluation model."""

    enabled: bool = False
    weight: float = Field(0.0, ge=0.0)
    classifier: Literal["aux_mlp"] = "aux_mlp"

    @model_validator(mode="after")
    def _weight_iff_enabled(self) -> AuxClassLossConfig:
        if self.enabled != (self.weight > 0):
            raise ValueError("aux_class_loss.enabled must be True iff weight > 0")
        return self


class GanConfig(StrictModel):
    variant: Literal["A", "B", "C"]
    description: str = ""
    regime: str = "reduced_5pct"
    generator: GeneratorConfig = GeneratorConfig()
    critic: CriticConfig = CriticConfig()
    training: TrainingConfig = TrainingConfig()
    plausibility: PlausibilityConfig = PlausibilityConfig()
    aux_class_loss: AuxClassLossConfig = AuxClassLossConfig()

    @model_validator(mode="after")
    def _variant_semantics(self) -> GanConfig:
        if self.variant == "A" and self.plausibility.enabled:
            raise ValueError("variant A is the baseline: plausibility penalty must be off")
        if self.variant in ("B", "C") and not self.plausibility.enabled:
            raise ValueError(f"variant {self.variant} requires the plausibility penalty")
        reinforced = (
            self.training.balanced_class_sampling
            or self.critic.conditioning == "projection"
            or self.generator.multi_layer_embedding
            or self.aux_class_loss.enabled
        )
        if self.variant != "C" and reinforced:
            raise ValueError("reinforced rare-class conditioning is reserved for variant C")
        if self.variant == "C" and not reinforced:
            raise ValueError("variant C must enable at least one rare-class conditioning device")
        return self


# ------------------------------------------------------------------------- evaluation


class EvalConfig(StrictModel):
    classifiers: tuple[Literal["lightgbm", "random_forest", "mlp"], ...] = ("lightgbm", "mlp")
    seeds: tuple[int, ...] = (0, 1, 2)
    regimes: tuple[str, ...] = ("reduced_1pct", "reduced_5pct", "reduced_10pct")
    synthetic_ratios: tuple[float, ...] = (1.0, 3.0)
    conditions: tuple[str, ...] = ("real", "real+smote", "real+A", "real+B", "real+C")
    bootstrap_resamples: int = Field(1000, ge=100)
    ci_level: float = Field(0.95, gt=0.5, lt=1.0)
    primary_metric: Literal["f1_macro"] = "f1_macro"
    postprocess_variants: tuple[bool, ...] = (False, True)
    near_duplicate_quantile: float = Field(0.01, gt=0.0, lt=0.5)

    @field_validator("seeds")
    @classmethod
    def _at_least_three_seeds(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(v)) < 3:
            raise ValueError("course rule: classifiers need >= 3 distinct seeds per condition")
        return v

    @field_validator("synthetic_ratios")
    @classmethod
    def _at_least_two_ratios(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if len(set(v)) < 2 or any(r <= 0 for r in v):
            raise ValueError("course rule: study >= 2 distinct positive synthetic/real ratios")
        return v

    @field_validator("classifiers")
    @classmethod
    def _tree_and_mlp(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if "mlp" not in v or not ({"lightgbm", "random_forest"} & set(v)):
            raise ValueError("Fiche 11: use a tree ensemble (RF or boosting) AND an MLP")
        return v

    @field_validator("conditions")
    @classmethod
    def _required_conditions(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        missing = {"real", "real+smote"} - set(v)
        if missing:
            raise ValueError(f"protocol requires baseline conditions: {sorted(missing)}")
        return v


# ---------------------------------------------------------------------------- loading

M = TypeVar("M", bound=BaseModel)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_raw(path: Path) -> dict[str, Any]:
    """Load YAML, resolving a relative ``extends:`` parent recursively."""
    data = read_yaml(path)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    return _deep_merge(load_raw(path.parent / str(parent)), data)


def load_config(path: Path | str, model: type[M]) -> M:
    """Load and validate a YAML config into ``model``. Relative paths resolve from repo root."""
    p = Path(path)
    if not p.is_absolute():
        p = repo_root() / p
    return model.model_validate(load_raw(p))
