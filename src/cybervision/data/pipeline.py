"""End-to-end Phase 2 pipeline (memory-aware: files are processed one at a time).

raw CSVs -> per-file cleaning -> global dedup -> row ids -> temporal split -> reduced
regimes -> cleaned parquet -> feature selection (on the smallest regime) -> scalers per
regime -> constraint validation on real train -> frozen artefacts + manifest.

Freezing: artefacts are first written to ``<splits_dir>.tmp``. If a manifest already
exists, the new artefacts must hash identically (verification run) unless ``force``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

import cybervision
from cybervision.config import ConstraintsConfig, DataConfig
from cybervision.data.clean import META, RemovalLog, clean_raw_frame, deduplicate, read_raw_csv
from cybervision.data.feature_selection import RunningStats, build_feature_meta, select_features
from cybervision.data.reduce import find_minority_classes, minority_ranks, regime_table
from cybervision.data.scaler import SignLogMinMaxScaler
from cybervision.data.split import PARTITIONS, assign_row_ids, temporal_split
from cybervision.data.store import (
    CLEAN_FILE,
    CONSTRAINTS,
    FEATURE_META,
    INTERVALS,
    MANIFEST,
    MINORITY_RANKS,
    REGIMES,
    FrozenSplits,
    artefact_hashes,
    ids_sha256,
    load_rows,
    scaler_file,
)
from cybervision.evaluation.constraints_check import restrict_constraints, violation_matrix
from cybervision.utils.io import ensure_dir, read_json, sha256_file, write_json
from cybervision.utils.logging import get_logger

log = get_logger("data.pipeline")
BATCH_ROWS = 250_000


class FrozenSplitsChangedError(RuntimeError):
    """Regenerated artefacts differ from the frozen ones and ``force`` was not given."""


@dataclass(frozen=True)
class DataPaths:
    raw_dir: Path
    processed_dir: Path
    splits_dir: Path
    results_dir: Path


def _iter_batches(clean_file: Path, columns: list[str]) -> Any:
    yield from pq.ParquetFile(clean_file).iter_batches(batch_size=BATCH_ROWS, columns=columns)


def _structural(cons: ConstraintsConfig) -> list[str]:
    """Features of ordering / total-consistency constraints (protected from pruning)."""
    feats = [f for o in cons.ordering for f in o.chain]
    feats += [f for t in cons.total_consistency for f in (t.total, t.count, t.mean)]
    return list(dict.fromkeys(feats))


def _priority(cons: ConstraintsConfig) -> list[str]:
    others = [*cons.binary_flag, *cons.integer, *cons.non_negative]
    return list(dict.fromkeys([*_structural(cons), *others]))


def _stage_and_clean(
    cfg: DataConfig, cons: ConstraintsConfig, paths: DataPaths, fast: bool, seed: int
) -> tuple[pd.DataFrame, list[str], RemovalLog, dict[str, str], Path]:
    raw_files = sorted(paths.raw_dir.glob(cfg.raw_glob))
    if not raw_files:
        raise FileNotFoundError(f"no raw files matching {cfg.raw_glob!r} in {paths.raw_dir}")
    stage = ensure_dir(paths.processed_dir / "_stage")
    removals = RemovalLog()
    metas: list[pd.DataFrame] = []
    features: list[str] | None = None
    raw_hashes: dict[str, str] = {}
    for i, f in enumerate(raw_files):
        log.info("cleaning %s", f.name)
        raw_hashes[f.name] = sha256_file(f)
        frac = cfg.fast_dev_fraction if fast else None
        df = read_raw_csv(f, cfg.raw_encoding, fraction=frac, seed=seed + i)
        clean = clean_raw_frame(df, f.name, cfg, cons.non_negative, removals)
        del df
        feats = [c for c in clean.columns if c not in META]
        if features is None:
            features = feats
        elif feats != features:
            raise ValueError(f"{f.name}: feature columns differ from previous files")
        clean.to_parquet(stage / f"{f.stem}.parquet", index=False)
        metas.append(clean[list(META)].copy())
    assert features is not None
    return pd.concat(metas, ignore_index=True), features, removals, raw_hashes, stage


def _write_clean_parquet(
    meta: pd.DataFrame, features: list[str], stage: Path, clean_file: Path
) -> None:
    keys = meta[["row_id", "source_file", "file_row"]]
    writer: pq.ParquetWriter | None = None
    try:
        for part in sorted(stage.glob("*.parquet")):
            df = pd.read_parquet(part)
            source = str(df["source_file"].iloc[0]) if len(df) else None
            merged = df.merge(
                keys.loc[keys["source_file"] == source], on=["source_file", "file_row"]
            )
            merged = merged.sort_values("row_id")[
                ["row_id", "label", "day", "timestamp", *features]
            ]
            table = pa.Table.from_pandas(merged, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(clean_file, table.schema)
            writer.write_table(table)
            part.unlink()
    finally:
        if writer is not None:
            writer.close()
    stage.rmdir()


def rebuild_processed(
    cfg: DataConfig, cons: ConstraintsConfig, paths: DataPaths, *, seed: int = 0
) -> dict[str, Any]:
    """Rebuild ``clean.parquet`` from raw files against EXISTING frozen splits (Kaggle).

    Only the RNG-free steps run (cleaning, dedup, row ids, temporal split). The resulting
    interval table must equal the frozen ``intervals.csv`` (same row ids, same partitions);
    regimes, selected features and scalers are taken from the repository, never refitted.
    """
    frozen = FrozenSplits.load(paths.splits_dir)
    ensure_dir(paths.processed_dir)
    meta, features, removals, raw_hashes, stage = _stage_and_clean(cfg, cons, paths, False, seed)
    keep = deduplicate(meta, cfg.conflicting_duplicates, removals)
    meta = assign_row_ids(meta.loc[keep])
    _, intervals = temporal_split(meta, cfg.split.train_frac, cfg.split.val_frac_of_train)
    expected = frozen.intervals
    same = intervals.shape == expected.shape and all(
        intervals[c].astype(str).tolist() == expected[c].astype(str).tolist()
        for c in expected.columns
    )
    if not same:
        shutil.rmtree(stage, ignore_errors=True)
        raise FrozenSplitsChangedError(
            "raw data does not reproduce the frozen row ids / partitions (intervals.csv)"
        )
    mismatched = sorted(
        k for k, v in raw_hashes.items() if frozen.manifest["raw_files_sha256"].get(k) != v
    )
    if mismatched:
        log.warning(
            "raw file hashes differ from manifest (partitions still identical): %s", mismatched
        )
    _write_clean_parquet(meta, features, stage, paths.processed_dir / CLEAN_FILE)
    log.info("clean.parquet rebuilt and verified against frozen splits")
    return {
        "status": "rebuilt",
        "n_rows": len(meta),
        "features": frozen.features,
        "minority": frozen.minority_classes,
    }


def prepare_data(
    cfg: DataConfig,
    cons: ConstraintsConfig,
    paths: DataPaths,
    *,
    fast: bool = False,
    force: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    if tuple(cfg.split.window_keys) != ("label", "day"):
        raise ValueError("only (label, day) attack windows are supported")
    for d in (paths.processed_dir, paths.results_dir):
        ensure_dir(d)
    tmp = paths.splits_dir.with_name(paths.splits_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    ensure_dir(tmp)

    # 1-2. clean every file, then global exact-duplicate removal ------------------------
    meta, features, removals, raw_hashes, stage = _stage_and_clean(cfg, cons, paths, fast, seed)
    keep = deduplicate(meta, cfg.conflicting_duplicates, removals)
    meta = assign_row_ids(meta.loc[keep])

    # 3. temporal split within (label, day) windows ------------------------------------
    partition, intervals = temporal_split(meta, cfg.split.train_frac, cfg.split.val_frac_of_train)
    meta["partition"] = partition
    train_meta = meta.loc[meta["partition"] == "train", ["row_id", "label"]]
    train_counts = train_meta["label"].value_counts().sort_index()

    # 4. reduced regimes (train only, nested) ------------------------------------------
    minority = find_minority_classes(
        train_counts,
        cfg.benign_label,
        cfg.reduced.auto_minority_threshold,
        cfg.reduced.minority_classes,
    )
    ranks = minority_ranks(train_meta, minority, cfg.reduced.seed)
    regimes = regime_table(
        train_counts, minority, cfg.reduced.fractions, cfg.reduced.min_rows_per_class
    )
    intervals.to_csv(tmp / INTERVALS, index=False, lineterminator="\n")
    ranks.to_csv(tmp / MINORITY_RANKS, index=False, lineterminator="\n")
    regimes.to_csv(tmp / REGIMES, index=False, lineterminator="\n")
    splits = FrozenSplits(tmp, intervals, ranks, regimes, [], {"minority_classes": minority})

    clean_file = paths.processed_dir / CLEAN_FILE
    _write_clean_parquet(meta, features, stage, clean_file)

    # 5. feature selection on the smallest regime ---------------------------------------
    fit_ids = splits.partition_ids("train", cfg.features.fit_regime)
    stats = RunningStats(tuple(features))
    for batch in _iter_batches(clean_file, ["row_id", *features]):
        b = batch.to_pandas()
        stats.update(b.loc[np.isin(b["row_id"], fit_ids), features].to_numpy(np.float64))
    rng = np.random.default_rng(seed)
    fit_labels = meta.set_index("row_id").loc[fit_ids, "label"]
    is_min = fit_labels.isin(minority).to_numpy()
    others = fit_ids[~is_min]
    n_other = max(0, cfg.features.correlation_sample_rows - int(is_min.sum()))
    sample_ids = np.sort(
        np.concatenate(
            [fit_ids[is_min], rng.choice(others, min(n_other, len(others)), replace=False)]
        )
    )
    sample = load_rows(clean_file, sample_ids, ["label", *features])
    selected, sel_report = select_features(
        stats,
        sample,
        priority=_priority(cons),
        always_keep=cfg.features.always_keep,
        protected=_structural(cons),
        min_variance=cfg.features.min_variance,
        max_abs_correlation=cfg.features.max_abs_correlation,
        max_features=cfg.features.max_features,
    )
    del sample
    feature_meta = build_feature_meta(selected, stats)
    write_json(feature_meta, tmp / FEATURE_META)
    log.info("selected %d/%d features", len(selected), len(features))

    # 6. scalers per regime + constraint validation on the fit regime --------------------
    regime_ids = {r: splits.partition_ids("train", r) for r in cfg.regime_names()}
    regime_stats = {r: RunningStats(tuple(selected)) for r in regime_ids}
    candidate = restrict_constraints(cons, selected)
    viol_sum: pd.Series | None = None
    n_checked = 0
    for batch in _iter_batches(clean_file, ["row_id", *selected]):
        b = batch.to_pandas()
        for r, ids in regime_ids.items():
            rows = b.loc[np.isin(b["row_id"], ids), selected]
            regime_stats[r].update(rows.to_numpy(np.float64))
        fit_rows = b.loc[np.isin(b["row_id"], fit_ids), selected]
        vm = violation_matrix(fit_rows, candidate).sum(axis=0)
        viol_sum = vm if viol_sum is None else viol_sum + vm
        n_checked += len(fit_rows)
    for r, st in regime_stats.items():
        SignLogMinMaxScaler.from_running_minmax(
            tuple(selected), st.f_min, st.f_max, cfg.scaler.feature_range
        ).save(tmp / scaler_file(r))

    rates = (viol_sum if viol_sum is not None else pd.Series(dtype=float)) / max(n_checked, 1)
    effective, cons_report = _effective_constraints(
        candidate, rates, cfg.max_real_violation_rate, n_checked
    )
    with (tmp / CONSTRAINTS).open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(effective.model_dump(mode="json"), fh, sort_keys=False)

    # 7. reports -------------------------------------------------------------------------
    stats_table = _data_stats(meta, regimes)
    cleaning = removals.frame()
    results = paths.results_dir
    stats_table.to_csv(results / "data_stats.csv", index=False, lineterminator="\n")
    cleaning.to_csv(results / "cleaning_report.csv", index=False, lineterminator="\n")
    sel_report.to_csv(results / "feature_selection_report.csv", index=False, lineterminator="\n")
    cons_report.to_csv(results / "constraints_real_train.csv", index=False, lineterminator="\n")

    # 8. manifest + freeze ----------------------------------------------------------------
    manifest = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": cybervision.__version__,
        "source": cfg.source,
        "fast_dev_run": fast,
        "raw_files_sha256": raw_hashes,
        "config": cfg.model_dump(mode="json"),
        "n_rows_clean": len(meta),
        "classes": sorted(meta["label"].unique().tolist()),
        "minority_classes": list(minority),
        "features": selected,
        "partition_ids_sha256": {
            **{p: ids_sha256(splits.partition_ids(p)) for p in PARTITIONS if p != "train"},
            **{f"train@{r}": ids_sha256(ids) for r, ids in regime_ids.items()},
        },
        "artefacts": artefact_hashes(tmp),
    }
    write_json(manifest, tmp / MANIFEST)
    status = _freeze(tmp, paths.splits_dir, force)
    return {"status": status, "n_rows": len(meta), "features": selected, "minority": minority}


def _effective_constraints(
    cand: ConstraintsConfig, rates: pd.Series, max_rate: float, n: int
) -> tuple[ConstraintsConfig, pd.DataFrame]:
    def ok(key: str) -> bool:
        return float(rates.get(key, 0.0)) <= max_rate

    rows = [
        {
            "constraint": k,
            "n_rows": n,
            "rate": float(v),
            "status": "kept" if v <= max_rate else "dropped_violated_by_real_data",
        }
        for k, v in rates.items()
    ]
    eff = ConstraintsConfig(
        non_negative=tuple(f for f in cand.non_negative if ok(f"non_negative:{f}")),
        integer=tuple(f for f in cand.integer if ok(f"integer:{f}")),
        binary_flag=tuple(f for f in cand.binary_flag if ok(f"binary_flag:{f}")),
        ordering=tuple(o for o in cand.ordering if ok(f"ordering:{o.name}")),
        total_consistency=tuple(
            t for t in cand.total_consistency if ok(f"total_consistency:{t.name}")
        ),
    )
    cols = ["constraint", "n_rows", "rate", "status"]
    return eff, pd.DataFrame(rows, columns=cols)


def _data_stats(meta: pd.DataFrame, regimes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, part), n in meta.groupby(["label", "partition"]).size().items():
        if part != "train":
            rows.append({"label": label, "partition": part, "regime": "all", "n": int(n)})
    for r in regimes.itertuples():
        rows.append({"label": r.label, "partition": "train", "regime": r.regime, "n": r.n_kept})
    return pd.DataFrame(rows).sort_values(["label", "partition", "regime"]).reset_index(drop=True)


def _freeze(tmp: Path, splits_dir: Path, force: bool) -> str:
    existing = splits_dir / MANIFEST
    if existing.is_file() and not force:
        old = read_json(existing)["artefacts"]
        new = read_json(tmp / MANIFEST)["artefacts"]
        if old != new:
            changed = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
            raise FrozenSplitsChangedError(
                f"regenerated artefacts differ from frozen ones ({changed}); new files kept in "
                f"{tmp} for inspection. Re-run with --force only if the change is intended."
            )
        shutil.rmtree(tmp)
        log.info("frozen splits verified: identical artefacts")
        return "verified"
    ensure_dir(splits_dir)
    for p in splits_dir.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            p.unlink()
    for p in tmp.iterdir():
        shutil.move(str(p), splits_dir / p.name)
    tmp.rmdir()
    log.info("splits frozen in %s", splits_dir)
    return "written"
