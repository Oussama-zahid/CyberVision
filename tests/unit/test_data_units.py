"""Unit tests for Phase 2 building blocks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cybervision.config import ConstraintsConfig, regime_name
from cybervision.data.feature_selection import RunningStats, anova_f, select_features
from cybervision.data.matrix8x8 import (
    from_matrix,
    from_matrix_torch,
    padding_mask,
    to_matrix,
    to_matrix_torch,
)
from cybervision.data.reduce import (
    find_minority_classes,
    kept_count,
    minority_ranks,
    regime_table,
)
from cybervision.data.scaler import SignLogMinMaxScaler, signed_expm1, signed_log1p
from cybervision.data.schema import canonical_name, normalize_label, parse_timestamps
from cybervision.data.split import (
    SplitError,
    assign_row_ids,
    ids_from_intervals,
    nearest_boundary,
    temporal_split,
)
from cybervision.evaluation.constraints_check import (
    restrict_constraints,
    violation_matrix,
    violation_rates,
)

# ------------------------------------------------------------------------ schema


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" Flow Bytes/s", "flow_bytes_s"),
        ("Init_Win_bytes_forward", "init_win_bytes_forward"),
        (" Fwd Header Length.1", "fwd_header_length_1"),
        ("Down/Up Ratio", "down_up_ratio"),
    ],
)
def test_canonical_name(raw: str, expected: str) -> None:
    assert canonical_name(raw) == expected


def test_normalize_label_dashes() -> None:
    assert normalize_label("Web Attack \x96 XSS") == "Web Attack - XSS"
    assert normalize_label("Web Attack \u2013  Brute Force ") == "Web Attack - Brute Force"
    assert normalize_label("BENIGN") == "BENIGN"


def test_parse_timestamps_twelve_hour_clock_and_formats() -> None:
    raw = pd.Series(["5/7/2017 8:42", "5/7/2017 2:43", "03/07/2017 08:55:58", "garbage"])
    ts = parse_timestamps(raw)
    assert ts[0] == pd.Timestamp("2017-07-05 08:42")
    assert ts[1] == pd.Timestamp("2017-07-05 14:43")  # afternoon recovered
    assert ts[2] == pd.Timestamp("2017-07-03 08:55:58")  # day-first, seconds
    assert pd.isna(ts[3])
    assert parse_timestamps(raw, twelve_hour_clock=False)[1].hour == 2


# ------------------------------------------------------------------------- split


def test_nearest_boundary_moves_to_timestamp_change() -> None:
    ts = np.array([1, 1, 2, 2, 2, 3, 4], dtype=np.int64)
    assert nearest_boundary(ts, 3) == 2  # inside the block of 2s -> nearest change
    assert nearest_boundary(ts, 5) == 5
    assert nearest_boundary(ts, 6) == 6
    with pytest.raises(SplitError):
        nearest_boundary(np.array([7, 7, 7], dtype=np.int64), 2)


def _meta(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["label", "day", "timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["source_file"] = "f.csv"
    df["file_row"] = np.arange(len(df))
    return assign_row_ids(df)


def test_temporal_split_contiguous_and_ordered() -> None:
    rows = [("A", "d1", f"2017-07-04 09:{m:02d}") for m in range(20)]
    rows += [("B", "d1", f"2017-07-04 10:{m:02d}") for m in range(10)]
    meta = _meta(rows)
    part, iv = temporal_split(meta, 0.7, 0.15)
    assert list(part[:20]) == ["train"] * 12 + ["val"] * 2 + ["test"] * 6
    assert np.array_equal(ids_from_intervals(iv, "test"), np.flatnonzero(part == "test"))
    assert iv["n_rows"].sum() == len(meta)


def test_temporal_split_rejects_single_timestamp_window() -> None:
    meta = _meta([("A", "d1", "2017-07-04 09:00")] * 5)
    with pytest.raises(SplitError, match="A"):
        temporal_split(meta, 0.7, 0.15)


def test_assign_row_ids_sorts_by_window_then_time() -> None:
    meta = _meta([("B", "d1", "2017-07-04 09:01"), ("A", "d1", "2017-07-04 09:05"),
                  ("A", "d1", "2017-07-04 09:00")])  # fmt: skip
    assert meta["label"].tolist() == ["A", "A", "B"]
    assert meta["timestamp"].is_monotonic_increasing is False  # windows first, then time
    assert meta["row_id"].tolist() == [0, 1, 2]


# ------------------------------------------------------------------------ reduce


def test_find_minority_classes() -> None:
    counts = pd.Series({"BENIGN": 9800, "X": 150, "Y": 50})
    assert find_minority_classes(counts, "BENIGN", 0.01) == ("Y",)
    assert find_minority_classes(counts, "BENIGN", 0.02) == ("X", "Y")
    assert find_minority_classes(counts, "BENIGN", 0.01, ["X"]) == ("X",)
    with pytest.raises(ValueError, match="unknown"):
        find_minority_classes(counts, "BENIGN", 0.01, ["Z"])


def test_kept_count_floor_and_cap() -> None:
    assert kept_count(1000, 0.01, 20) == 20
    assert kept_count(5000, 0.01, 20) == 50
    assert kept_count(10, 0.05, 20) == 10


def test_minority_ranks_independent_of_class_order() -> None:
    meta = pd.DataFrame({"row_id": np.arange(30), "label": ["X"] * 15 + ["Y"] * 15})
    a = minority_ranks(meta, ["X", "Y"], seed=3)
    b = minority_ranks(meta, ["Y", "X"], seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert sorted(a.loc[a["label"] == "X", "row_id"]) == list(range(15))


def test_regime_table() -> None:
    t = regime_table(pd.Series({"BENIGN": 1000, "X": 400}), ["X"], [0.01, 0.1], 5)
    kept = t.set_index(["label", "regime"])["n_kept"]
    assert kept["X", "reduced_1pct"] == 5
    assert kept["X", "reduced_10pct"] == 40
    assert kept["X", "full"] == 400
    assert kept["BENIGN", "reduced_1pct"] == 1000


def test_regime_name() -> None:
    assert regime_name(0.01) == "reduced_1pct"
    assert regime_name(0.1) == "reduced_10pct"
    assert regime_name(0.005) == "reduced_0p5pct"


# ------------------------------------------------------------------------ scaler


def _sample_x() -> np.ndarray:
    rng = np.random.default_rng(0)
    x = np.column_stack(
        [rng.exponential(1e6, 200), rng.integers(-1, 65535, 200), np.zeros(200)]
    ).astype(float)
    return x


def test_scaler_roundtrip_and_range() -> None:
    x = _sample_x()
    sc = SignLogMinMaxScaler.fit(x, ("a", "b", "const"))
    z = sc.transform(x)
    assert z[:, :2].min() >= -1 - 1e-12
    assert z[:, :2].max() <= 1 + 1e-12
    np.testing.assert_allclose(sc.inverse_transform(z), x, rtol=1e-9, atol=1e-6)


def test_scaler_torch_inverse_matches_and_is_differentiable() -> None:
    x = _sample_x()
    sc = SignLogMinMaxScaler.fit(x, ("a", "b", "const"))
    z = torch.tensor(sc.transform(x), dtype=torch.float64, requires_grad=True)
    out = sc.inverse_transform_torch(z)
    np.testing.assert_allclose(out.detach().numpy(), x, rtol=1e-9, atol=1e-6)
    out.sum().backward()
    assert z.grad is not None
    assert torch.isfinite(z.grad).all()


def test_scaler_save_load(tmp_path: Path) -> None:
    sc = SignLogMinMaxScaler.fit(_sample_x(), ("a", "b", "const"))
    sc.save(tmp_path / "s.json")
    back = SignLogMinMaxScaler.load(tmp_path / "s.json")
    np.testing.assert_array_equal(back.lo, sc.lo)
    assert back.features == sc.features


def test_scaler_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        SignLogMinMaxScaler.fit(np.array([[np.inf]]), ("a",))
    with pytest.raises(ValueError, match="matrix"):
        SignLogMinMaxScaler.fit(np.zeros((0, 1)), ("a",))


def test_signed_log_inverse() -> None:
    v = np.array([-1e9, -1.0, 0.0, 0.5, 1e9])
    np.testing.assert_allclose(signed_expm1(signed_log1p(v)), v)


# ------------------------------------------------------------------------- 8 x 8


@pytest.mark.parametrize("d", [1, 37, 54, 64])
def test_matrix_roundtrip_exact(d: int) -> None:
    x = np.random.default_rng(d).normal(size=(11, d))
    m = to_matrix(x)
    assert m.shape == (11, 8, 8)
    assert np.array_equal(from_matrix(m, d), x)
    assert padding_mask(d).sum() == d
    assert np.all(m.reshape(11, 64)[:, d:] == 0.0)


def test_matrix_roundtrip_torch() -> None:
    x = torch.randn(5, 54)
    m = to_matrix_torch(x)
    assert m.shape == (5, 1, 8, 8)
    assert torch.equal(from_matrix_torch(m, 54), x)


def test_matrix_rejects_too_many_features() -> None:
    with pytest.raises(ValueError, match="64"):
        to_matrix(np.zeros((1, 65)))


# --------------------------------------------------------------- constraint check


def test_violation_matrix_detects_each_type() -> None:
    cons = ConstraintsConfig.model_validate(
        {
            "non_negative": ["a"],
            "integer": ["n"],
            "binary_flag": ["f"],
            "ordering": [{"name": "mmm", "chain": ["lo", "mid", "hi"]}],
            "total_consistency": [
                {"name": "tot", "total": "t", "count": "n", "mean": "mid", "rel_tol": 0.05}
            ],
        }
    )
    ok = {"a": 1.0, "n": 4.0, "f": 1.0, "lo": 1.0, "mid": 2.0, "hi": 3.0, "t": 8.0}
    bad = {"a": -1.0, "n": 4.5, "f": 0.5, "lo": 3.0, "mid": 2.0, "hi": 1.0, "t": 20.0}
    vm = violation_matrix(pd.DataFrame([ok, bad]), cons)
    assert not vm.iloc[0].any()
    assert vm.iloc[1].all()
    rates = violation_rates(pd.DataFrame([ok, bad]), cons).set_index("constraint")["rate"]
    assert rates["any"] == 0.5


def test_restrict_constraints_drops_missing_features() -> None:
    cons = ConstraintsConfig.model_validate(
        {"non_negative": ["a", "z"], "ordering": [{"name": "o", "chain": ["a", "z"]}]}
    )
    r = restrict_constraints(cons, ["a"])
    assert r.non_negative == ("a",)
    assert r.ordering == ()


# ------------------------------------------------------------- feature selection


def _selection_data() -> tuple[RunningStats, pd.DataFrame]:
    rng = np.random.default_rng(1)
    n = 2000
    base = rng.exponential(100, n)
    df = pd.DataFrame(
        {
            "mean": base,
            "max": base * 1.001,  # redundant but protected (ordering constraint)
            "twin": base,  # redundant, unprotected -> dropped
            "const": np.zeros(n),
            "noise": rng.normal(size=n),
            "label": rng.choice(["A", "B"], n),
        }
    )
    feats = ("mean", "max", "twin", "const", "noise")
    stats = RunningStats(feats)
    stats.update(df[list(feats)].to_numpy())
    return stats, df


def test_select_features_protects_constraint_members() -> None:
    stats, df = _selection_data()
    selected, report = select_features(
        stats, df, priority=[], always_keep=[], protected=["mean", "max"],
        min_variance=1e-8, max_abs_correlation=0.98, max_features=64,
    )  # fmt: skip
    assert selected[:2] == ["mean", "max"]
    assert "twin" not in selected
    assert "const" not in selected
    status = report.set_index("feature")["status"]
    assert status["twin"] == "dropped_correlated"
    assert status["max"] == "selected_protected"


def test_select_features_caps_by_relevance() -> None:
    stats, df = _selection_data()
    selected, report = select_features(
        stats, df, priority=[], always_keep=[], protected=["mean"],
        min_variance=1e-8, max_abs_correlation=0.98, max_features=1,
    )  # fmt: skip
    assert selected == ["mean"]
    assert (report["status"] == "dropped_rank").sum() == 1


def test_running_stats_kinds_and_anova() -> None:
    stats = RunningStats(("flag", "count", "cont"))
    stats.update(np.array([[0, 1, 0.5], [1, 3, 2.25]], dtype=float))
    assert stats.all_binary.tolist() == [True, False, False]
    assert stats.all_integer.tolist() == [True, True, False]
    f = anova_f(np.array([[0.0], [0.1], [5.0], [5.1]]), np.array(["a", "a", "b", "b"]))
    assert f[0] > 100
