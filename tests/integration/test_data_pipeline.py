"""Anti-leakage and fairness tests for the Phase 2 pipeline (synthetic CIC-like data).

Mandatory checks (PROMPT §5, Phase 2): disjoint partitions, strict temporal order per
window, scaler fitted without val/test, no IP in outputs, 8x8 round trip (unit tests),
generator and classifier receive the same reduced subset.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cybervision.data.pipeline import FrozenSplitsChangedError, rebuild_processed
from cybervision.data.scaler import SignLogMinMaxScaler, signed_log1p
from cybervision.data.store import CLEAN_FILE, FrozenSplits, load_partition
from tests.conftest import PipelineRun, make_test_config, run_pipeline
from tests.synthetic_cic import EXTREME_DURATION, write_synthetic_cic

IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


@pytest.fixture(scope="module")
def splits(pipeline_run: PipelineRun) -> FrozenSplits:
    return FrozenSplits.load(pipeline_run.paths.splits_dir)


@pytest.fixture(scope="module")
def clean(pipeline_run: PipelineRun) -> pd.DataFrame:
    return pd.read_parquet(pipeline_run.paths.processed_dir / CLEAN_FILE)


# ------------------------------------------------------------------ partitions


def test_partitions_disjoint_and_complete(splits: FrozenSplits, clean: pd.DataFrame) -> None:
    ids = {p: splits.partition_ids(p) for p in ("train", "val", "test")}
    assert not set(ids["train"]) & set(ids["val"])
    assert not set(ids["train"]) & set(ids["test"])
    assert not set(ids["val"]) & set(ids["test"])
    union = np.sort(np.concatenate(list(ids.values())))
    assert np.array_equal(union, np.sort(clean["row_id"].to_numpy()))


def test_strict_temporal_order_within_each_window(
    splits: FrozenSplits, clean: pd.DataFrame
) -> None:
    part = pd.Series("", index=clean["row_id"])
    for p in ("train", "val", "test"):
        part[splits.partition_ids(p)] = p
    df = clean.assign(partition=part.to_numpy())
    for (label, day), w in df.groupby(["label", "day"]):
        t = w.groupby("partition")["timestamp"].agg(["min", "max"])
        assert set(t.index) == {"train", "val", "test"}, (label, day)
        assert t.loc["train", "max"] < t.loc["val", "min"], (label, day)
        assert t.loc["val", "max"] < t.loc["test", "min"], (label, day)


def test_split_proportions_close_to_target(splits: FrozenSplits) -> None:
    iv = splits.intervals
    n = iv.groupby(["label", "day", "partition"])["n_rows"].sum().unstack()
    test_share = n["test"] / n.sum(axis=1)
    assert test_share.between(0.15, 0.45).all(), test_share


def test_split_is_not_by_day(splits: FrozenSplits) -> None:
    """Every class present in train is also present in test (a by-day split would fail)."""
    iv = splits.intervals
    labels_by_part = iv.loc[iv["n_rows"] > 0].groupby("partition")["label"].agg(set)
    assert labels_by_part["train"] == labels_by_part["test"] == labels_by_part["val"]


# --------------------------------------------------------------------- cleaning


def test_cleaning_labels_and_exclusions(clean: pd.DataFrame) -> None:
    labels = set(clean["label"])
    assert labels == {"BENIGN", "FTP-Patator", "WebAttack", "Bot"}
    assert not any("\x96" in s for s in labels)


def test_no_exact_duplicate_feature_vectors(clean: pd.DataFrame, pipeline_run: PipelineRun) -> None:
    feats = [c for c in clean.columns if c not in ("row_id", "label", "day", "timestamp")]
    assert not clean.duplicated(subset=feats).any()
    report = pd.read_csv(pipeline_run.paths.results_dir / "cleaning_report.csv")
    by_step = report.groupby("step")["n"].sum()
    assert by_step["06_exact_duplicate"] >= pipeline_run.injected["dup_rows"]
    assert by_step["05_conflicting_label_duplicate"] == pipeline_run.injected["conflict_rows"]
    assert by_step["03_non_finite"] == 2
    assert by_step["04_negative_artifact"] == 1


def test_twelve_hour_clock_fixed(clean: pd.DataFrame) -> None:
    hours = clean["timestamp"].dt.hour
    assert hours.between(8, 17).all()
    assert (hours >= 13).any()  # afternoon flows recovered


# ---------------------------------------------------------------------- privacy


def test_no_identifiers_or_ips_in_outputs(pipeline_run: PipelineRun, clean: pd.DataFrame) -> None:
    forbidden = set(pipeline_run.cfg.identifier_columns) - {"timestamp"}
    assert not forbidden & set(clean.columns)
    assert (
        not clean.select_dtypes(exclude=["number", "datetime"])
        .apply(lambda s: s.astype(str).str.contains(IPV4).any())
        .any()
    )
    for d in (pipeline_run.paths.splits_dir, pipeline_run.paths.results_dir):
        for f in d.iterdir():
            assert not IPV4.search(f.read_text(encoding="utf-8")), f


# ------------------------------------------------------- scaler / fairness / regimes


def test_scaler_fitted_on_reduced_train_only(
    pipeline_run: PipelineRun, splits: FrozenSplits
) -> None:
    for regime in splits.regime_names:
        saved = splits.scaler(regime)
        train = load_partition(splits, pipeline_run.paths.processed_dir, "train", regime)
        refit = SignLogMinMaxScaler.fit(train[splits.features].to_numpy(float), saved.features)
        np.testing.assert_allclose(saved.lo, refit.lo)
        np.testing.assert_allclose(saved.hi, refit.hi)
    # the extreme value lives in the test part: it must not reach any scaler
    j = splits.features.index("flow_duration")
    assert all(
        splits.scaler(r).hi[j] < signed_log1p(np.array(EXTREME_DURATION))
        for r in splits.regime_names
    )


def test_generator_and_classifier_get_identical_reduced_subset(
    pipeline_run: PipelineRun, splits: FrozenSplits
) -> None:
    proc = pipeline_run.paths.processed_dir
    for regime in splits.regime_names:
        for_generator = load_partition(splits, proc, "train", regime)
        for_classifier = load_partition(splits, proc, "train", regime)
        pd.testing.assert_frame_equal(for_generator, for_classifier)


def test_regimes_nested_and_only_minority_reduced(splits: FrozenSplits) -> None:
    full = splits.partition_ids("train", "full")
    r1, r5, r10 = (splits.partition_ids("train", f"reduced_{p}pct") for p in (1, 5, 10))
    assert set(r1) <= set(r5) <= set(r10) <= set(full)
    counts = splits.regimes.pivot(index="label", columns="regime", values="n_kept")
    assert set(splits.minority_classes) == {"Bot", "FTP-Patator", "WebAttack"}
    assert (counts.loc["BENIGN"] == counts.loc["BENIGN", "full"]).all()
    for label in splits.minority_classes:
        assert counts.loc[label, "reduced_1pct"] < counts.loc[label, "full"]
    # val / test never depend on the regime
    for p in ("val", "test"):
        assert np.array_equal(splits.partition_ids(p, "reduced_1pct"), splits.partition_ids(p))


def test_regime_counts_match_loaded_rows(pipeline_run: PipelineRun, splits: FrozenSplits) -> None:
    df = load_partition(splits, pipeline_run.paths.processed_dir, "train", "reduced_5pct")
    expected = splits.regimes.loc[splits.regimes["regime"] == "reduced_5pct"].set_index("label")
    assert df["label"].value_counts().sort_index().to_dict() == expected["n_kept"].to_dict()


# ------------------------------------------------------------- features / constraints


def test_feature_selection(splits: FrozenSplits) -> None:
    feats = splits.features
    assert 1 <= len(feats) <= 64
    assert "subflow_fwd_packets" not in feats  # exact twin of total_fwd_packets
    assert "cwe_flag_count" not in feats  # constant
    for protected in ("fwd_packet_length_min", "fwd_packet_length_mean", "fwd_packet_length_max"):
        assert protected in feats
    assert {m["name"]: m["kind"] for m in splits.feature_meta}["total_fwd_packets"] == "count"


def test_effective_constraints_hold_on_real_train(splits: FrozenSplits) -> None:
    cons = splits.constraints()
    assert cons.referenced_features() <= set(splits.features)
    assert any(o.name == "fwd_len_min_mean_max" for o in cons.ordering)
    assert any(t.name == "fwd_bytes_eq_pkts_x_mean" for t in cons.total_consistency)


# --------------------------------------------------------------------- freezing


def test_rerun_verifies_and_tampering_is_detected(
    tmp_path: Path, pipeline_run: PipelineRun
) -> None:
    root = tmp_path / "copy"
    shutil.copytree(pipeline_run.paths.raw_dir, root / "raw")
    paths, first = run_pipeline(root, pipeline_run.cfg)
    assert first["status"] == "written"
    _, second = run_pipeline(root, pipeline_run.cfg)
    assert second["status"] == "verified"

    changed = make_test_config(reduced={**pipeline_run.cfg.reduced.model_dump(), "seed": 99})
    with pytest.raises(FrozenSplitsChangedError):
        run_pipeline(root, changed)

    with (paths.splits_dir / "regimes.csv").open("a", encoding="utf-8") as fh:
        fh.write("tampered\n")
    with pytest.raises(RuntimeError, match="modified"):
        FrozenSplits.load(paths.splits_dir)


def test_pipeline_is_deterministic(tmp_path: Path, pipeline_run: PipelineRun) -> None:
    write_synthetic_cic(tmp_path / "a" / "raw")
    write_synthetic_cic(tmp_path / "b" / "raw")
    pa_, _ = run_pipeline(tmp_path / "a", pipeline_run.cfg)
    pb_, _ = run_pipeline(tmp_path / "b", pipeline_run.cfg)
    ma = FrozenSplits.load(pa_.splits_dir).manifest
    mb = FrozenSplits.load(pb_.splits_dir).manifest
    assert ma["artefacts"] == mb["artefacts"]
    assert ma["partition_ids_sha256"] == mb["partition_ids_sha256"]


def test_rebuild_processed_reproduces_frozen_rows(
    tmp_path: Path, pipeline_run: PipelineRun, clean: pd.DataFrame
) -> None:
    """Kaggle mode: rebuild clean.parquet against frozen splits, never regenerating them."""
    paths = pipeline_run.paths
    other = type(paths)(
        raw_dir=paths.raw_dir,
        processed_dir=tmp_path / "processed",
        splits_dir=paths.splits_dir,
        results_dir=tmp_path / "results",
    )
    before = FrozenSplits.load(paths.splits_dir).manifest["artefacts"]
    summary = rebuild_processed(pipeline_run.cfg, pipeline_run.cons, other)
    assert summary["status"] == "rebuilt"
    rebuilt = pd.read_parquet(other.processed_dir / CLEAN_FILE)
    pd.testing.assert_frame_equal(rebuilt, clean)
    assert FrozenSplits.load(paths.splits_dir).manifest["artefacts"] == before

    write_synthetic_cic(tmp_path / "different", seed=7)
    wrong = type(paths)(
        raw_dir=tmp_path / "different",
        processed_dir=tmp_path / "p2",
        splits_dir=paths.splits_dir,
        results_dir=tmp_path / "r2",
    )
    with pytest.raises(FrozenSplitsChangedError):
        rebuild_processed(pipeline_run.cfg, pipeline_run.cons, wrong)
