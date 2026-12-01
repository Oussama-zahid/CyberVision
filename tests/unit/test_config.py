"""Configuration tests: every shipped config is valid and course rules are enforced."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cybervision.config import (
    ConstraintsConfig,
    DataConfig,
    EvalConfig,
    GanConfig,
    load_config,
    load_raw,
)

SNAKE = re.compile(r"^[a-z][a-z0-9_]*$")


@pytest.fixture(scope="module")
def gans() -> dict[str, GanConfig]:
    return {v: load_config(f"configs/gan_{v}.yaml", GanConfig) for v in "ABC"}


def test_shipped_configs_load(gans: dict[str, GanConfig]) -> None:
    assert load_config("configs/data.yaml", DataConfig).features.max_features <= 64
    assert len(load_config("configs/eval.yaml", EvalConfig).seeds) >= 3
    assert [g.variant for g in gans.values()] == ["A", "B", "C"]


def test_abc_share_identical_budget(gans: dict[str, GanConfig]) -> None:
    """Course rule: A/B/C compared at identical training budget and architecture size."""

    def budget(g: GanConfig) -> tuple[Any, ...]:
        t = g.training
        return (
            g.regime,
            t.iterations,
            t.batch_size,
            t.n_critic,
            t.gp_lambda,
            t.lr_generator,
            t.lr_critic,
            t.betas,
            t.seed,
            g.generator.arch,
            g.generator.latent_dim,
            g.generator.hidden_dims,
            g.critic.hidden_dims,
        )

    assert budget(gans["A"]) == budget(gans["B"]) == budget(gans["C"])


def test_variant_mechanisms_are_incremental(gans: dict[str, GanConfig]) -> None:
    a, b, c = gans["A"], gans["B"], gans["C"]
    assert not a.plausibility.enabled
    assert b.plausibility.enabled
    assert c.plausibility == b.plausibility
    assert c.critic.conditioning == "projection"
    assert c.training.balanced_class_sampling


def test_constraints_reference_canonical_names() -> None:
    cons = load_config("configs/constraints.yaml", ConstraintsConfig)
    names = cons.referenced_features()
    assert names, "constraints file must not be empty"
    assert all(SNAKE.match(n) for n in names), sorted(n for n in names if not SNAKE.match(n))
    # init_win_bytes_* may be -1 in CIC-IDS2017: must never be forced non-negative.
    assert not {"init_win_bytes_forward", "init_win_bytes_backward"} & set(cons.non_negative)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"variant": "A", "plausibility": {"enabled": True, "weight": 1.0}}, "baseline"),
        ({"variant": "B"}, "requires the plausibility"),
        (
            {
                "variant": "B",
                "plausibility": {"enabled": True, "weight": 1.0},
                "critic": {"conditioning": "projection"},
            },
            "reserved for variant C",
        ),
        ({"variant": "C", "plausibility": {"enabled": True, "weight": 1.0}}, "at least one"),
        ({"variant": "A", "plausibility": {"enabled": True, "weight": 0.0}}, "iff weight"),
        ({"variant": "A", "training": {"checkpoint_every_minutes": 90}}, "less than or equal"),
        ({"variant": "A", "critic": {"normalization": "batchnorm"}}, "Input should be"),
        ({"variant": "A", "unknown_key": 1}, "Extra inputs"),
    ],
)
def test_gan_config_rejects_invalid(override: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GanConfig.model_validate(override)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"seeds": [0, 1]}, ">= 3 distinct seeds"),
        ({"seeds": [0, 0, 1]}, ">= 3 distinct seeds"),
        ({"synthetic_ratios": [1.0]}, ">= 2 distinct"),
        ({"synthetic_ratios": [1.0, -1.0]}, ">= 2 distinct"),
        ({"classifiers": ["lightgbm"]}, "AND an MLP"),
        ({"classifiers": ["mlp"]}, "AND an MLP"),
        ({"conditions": ["real", "real+A"]}, "real\\+smote"),
    ],
)
def test_eval_config_enforces_protocol(override: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EvalConfig.model_validate(override)


def test_data_config_limits() -> None:
    base = load_raw(Path(__file__).parents[2] / "configs" / "data.yaml")
    with pytest.raises(ValidationError):
        DataConfig.model_validate({**base, "features": {"max_features": 65}})
    with pytest.raises(ValidationError, match="both excluded and grouped"):
        DataConfig.model_validate(
            {**base, "excluded_classes": ["X"], "class_groups": {"G": ["X", "Y"]}}
        )
    with pytest.raises(ValidationError, match="benign"):
        DataConfig.model_validate({**base, "reduced": {"minority_classes": ["BENIGN"]}})
    with pytest.raises(ValidationError, match="in \\(0, 1\\]"):
        DataConfig.model_validate({**base, "reduced": {"fractions": [0.0]}})


def test_duplicate_constraint_names_rejected() -> None:
    rule = {"name": "dup", "chain": ["a", "b"]}
    with pytest.raises(ValidationError, match="duplicate"):
        ConstraintsConfig.model_validate({"ordering": [rule, rule]})


def test_extends_deep_merges(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("a: 1\nnested: {x: 1, y: 2}\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text(
        "extends: base.yaml\nnested: {y: 3}\nb: 2\n", encoding="utf-8"
    )
    assert load_raw(tmp_path / "child.yaml") == {"a": 1, "b": 2, "nested": {"x": 1, "y": 3}}


def test_configs_are_immutable(gans: dict[str, GanConfig]) -> None:
    with pytest.raises(ValidationError):
        gans["A"].training.iterations = 1  # type: ignore[misc]
