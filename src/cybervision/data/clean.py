"""Per-file loading/cleaning and global exact-duplicate removal (before any split).

Each removal step is counted per label so ``results/cleaning_report.csv`` documents
exactly how many rows of each class disappeared and why.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from cybervision.config import DataConfig
from cybervision.data.schema import canonical_name, normalize_label, parse_timestamps
from cybervision.utils.logging import get_logger

log = get_logger("data.clean")

META = ("label", "day", "timestamp", "source_file", "file_row", "row_hash")


@dataclass
class RemovalLog:
    """Accumulates ``(source_file, step, label, n)`` records."""

    records: list[dict[str, object]] = field(default_factory=list)

    def add(self, source_file: str, step: str, labels: pd.Series) -> None:
        for label, n in labels.value_counts().items():
            self.records.append(
                {"source_file": source_file, "step": step, "label": str(label), "n": int(n)}
            )

    def frame(self) -> pd.DataFrame:
        cols = ["source_file", "step", "label", "n"]
        return pd.DataFrame(self.records, columns=cols)


def read_raw_csv(
    path: Path, encoding: str, fraction: float | None = None, seed: int = 0
) -> pd.DataFrame:
    """Read one raw CSV; keep the original 0-based data-row number as ``file_row``."""
    df = pd.read_csv(path, encoding=encoding, low_memory=False)
    df.columns = [canonical_name(c) for c in df.columns]
    df["file_row"] = np.arange(len(df), dtype=np.int64)
    if fraction is not None and fraction < 1.0:
        rng = np.random.default_rng(seed)
        df = df.loc[rng.random(len(df)) < fraction]
    return df


def feature_columns(columns: Sequence[str], cfg: DataConfig) -> list[str]:
    """All columns except identifiers, explicitly dropped columns, label and bookkeeping."""
    excluded = {*cfg.identifier_columns, *cfg.drop_columns, "label", "file_row"}
    return [c for c in columns if c not in excluded]


def clean_raw_frame(
    df: pd.DataFrame,
    source_file: str,
    cfg: DataConfig,
    non_negative: Sequence[str],
    removals: RemovalLog,
) -> pd.DataFrame:
    """Clean one raw file. Returns meta columns (:data:`META`) + float64 features."""
    ts_col = cfg.split.timestamp_column
    df = df.dropna(how="all", subset=[c for c in df.columns if c != "file_row"])
    labels = df["label"].map(normalize_label)
    removals.add(source_file, "00_raw_nonempty", labels)

    # 1. class harmonisation -------------------------------------------------------
    excluded = labels.isin(cfg.excluded_classes)
    removals.add(source_file, "01_excluded_class", labels[excluded])
    df, labels = df.loc[~excluded], labels[~excluded]
    group_of = {m: g for g, members in cfg.class_groups.items() for m in members}
    labels = labels.map(lambda s: group_of.get(s, s))

    # 2. timestamps -----------------------------------------------------------------
    ts = parse_timestamps(
        df[ts_col],
        twelve_hour_clock=cfg.clock.twelve_hour_clock,
        workday_start_hour=cfg.clock.workday_start_hour,
    )
    bad = ts.isna() | (ts.dt.hour >= cfg.clock.workday_end_hour)
    removals.add(source_file, "02_bad_timestamp", labels[bad])
    df, labels, ts = df.loc[~bad], labels[~bad], ts[~bad]

    # 3. numeric features -------------------------------------------------------------
    feats = feature_columns(df.columns, cfg)
    x = df[feats].apply(pd.to_numeric, errors="coerce").astype(np.float64)
    nonfinite = ~np.isfinite(x.to_numpy()).all(axis=1)
    removals.add(source_file, "03_non_finite", labels[nonfinite])
    keep = ~nonfinite

    # 4. impossible negatives (CICFlowMeter artefacts) ---------------------------------
    nn = [c for c in non_negative if c in x.columns]
    negative = (x[nn].to_numpy() < 0).any(axis=1) & keep
    removals.add(source_file, "04_negative_artifact", labels[negative])
    keep &= ~negative

    x = x.loc[keep]
    out = pd.DataFrame(
        {
            "label": labels[keep].astype(str),
            "day": ts[keep].dt.strftime("%Y-%m-%d"),
            "timestamp": ts[keep],
            "source_file": source_file,
            "file_row": df.loc[keep, "file_row"].astype(np.int64),
        }
    )
    out["row_hash"] = pd.util.hash_pandas_object(x, index=False).to_numpy(np.uint64)
    return pd.concat([out, x], axis=1).reset_index(drop=True)


def deduplicate(
    meta: pd.DataFrame,
    policy: Literal["drop_all", "keep_first"],
    removals: RemovalLog,
) -> pd.Series:
    """Return a boolean keep-mask (aligned on ``meta.index``) after exact-duplicate removal.

    Duplicates are identical feature vectors (``row_hash``; identifiers are not features).
    The earliest occurrence (timestamp, file, row) is kept. With ``drop_all``, vectors seen
    under several labels are ambiguous and removed entirely (ADR-011).
    """
    order = meta.sort_values(["timestamp", "source_file", "file_row"], kind="mergesort")
    keep = pd.Series(True, index=meta.index)

    n_labels = order.groupby("row_hash", sort=False)["label"].transform("nunique")
    conflict = n_labels > 1
    if policy == "drop_all":
        removals.add("ALL", "05_conflicting_label_duplicate", order.loc[conflict, "label"])
        keep[order.index[conflict]] = False
        order = order.loc[~conflict]
        dup = order.duplicated(subset=["row_hash", "label"], keep="first")
    else:
        dup = order.duplicated(subset=["row_hash"], keep="first")
    removals.add("ALL", "06_exact_duplicate", order.loc[dup, "label"])
    keep[order.index[dup]] = False
    log.info(
        "dedup: %d conflicting-label rows, %d duplicates removed, %d kept",
        int(conflict.sum()),
        int(dup.sum()),
        int(keep.sum()),
    )
    return keep
