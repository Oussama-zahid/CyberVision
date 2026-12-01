"""Reduced (scarce) regimes: subsample the *train* partition of minority classes only.

Each minority class gets one seeded random permutation of its train row ids; regime
``f`` keeps the first ``max(min_rows, ceil(f * n))`` of them. Regimes are therefore
**nested** (1 % subset of 5 % subset of 10 %), so a statistic fitted on ``reduced_1pct``
uses only rows that every regime has. Validation and test are never reduced (ADR-003).
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from cybervision.config import regime_name


def find_minority_classes(
    train_counts: pd.Series,
    benign_label: str,
    threshold: float,
    explicit: Sequence[str] = (),
) -> tuple[str, ...]:
    """Explicit list if given, else every non-benign class below ``threshold`` of train."""
    if explicit:
        unknown = set(explicit) - set(train_counts.index)
        if unknown:
            raise ValueError(f"unknown minority classes: {sorted(unknown)}")
        return tuple(sorted(explicit))
    share = train_counts / train_counts.sum()
    return tuple(sorted(str(c) for c in share.index if c != benign_label and share[c] < threshold))


def class_seed(seed: int, label: str) -> np.random.Generator:
    """Per-class generator independent of class ordering."""
    return np.random.default_rng([seed, zlib.crc32(label.encode("utf-8"))])


def minority_ranks(train_meta: pd.DataFrame, minority: Sequence[str], seed: int) -> pd.DataFrame:
    """``row_id, label, rank`` for every train row of a minority class."""
    frames = []
    for label in sorted(minority):
        ids = np.sort(train_meta.loc[train_meta["label"] == label, "row_id"].to_numpy(np.int64))
        perm = class_seed(seed, label).permutation(len(ids))
        frames.append(
            pd.DataFrame({"row_id": ids[perm], "label": label, "rank": np.arange(len(ids))})
        )
    if not frames:
        return pd.DataFrame({"row_id": [], "label": [], "rank": []})
    return pd.concat(frames, ignore_index=True)


def kept_count(n: int, fraction: float, min_rows: int) -> int:
    return min(n, max(min_rows, math.ceil(fraction * n)))


def regime_table(
    train_counts: pd.Series, minority: Sequence[str], fractions: Sequence[float], min_rows: int
) -> pd.DataFrame:
    """``label, regime, n_train_full, n_kept`` for every class and regime (incl. ``full``)."""
    rows = []
    for label, n in train_counts.sort_index().items():
        for f in fractions:
            kept = kept_count(int(n), f, min_rows) if label in minority else int(n)
            rows.append(
                {"label": label, "regime": regime_name(f), "n_train_full": n, "n_kept": kept}
            )
        rows.append({"label": label, "regime": "full", "n_train_full": n, "n_kept": int(n)})
    return pd.DataFrame(rows)
