"""Temporal split *within each attack window* (label x day) — never a split by day.

Rows of a window are ordered by (timestamp, source_file, file_row). The first
``train_frac`` go to train+val, the rest to test; val is the temporal tail of train+val.
Timestamps have minute resolution, so a cut is moved to the nearest timestamp change:
every flow of a given minute lands on the same side, which makes the ordering strict
(``max ts(train) < min ts(val) < ... < min ts(test)``) and limits same-session leakage.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

PARTITIONS = ("train", "val", "test")
SORT_KEYS = ["label", "day", "timestamp", "source_file", "file_row"]


class SplitError(ValueError):
    """A window cannot be split with a strict temporal order."""


def assign_row_ids(meta: pd.DataFrame) -> pd.DataFrame:
    """Sort canonically and attach ``row_id`` = position (windows become contiguous)."""
    out = meta.sort_values(SORT_KEYS, kind="mergesort").reset_index(drop=True)
    out.insert(0, "row_id", np.arange(len(out), dtype=np.int64))
    return out


def nearest_boundary(ts: npt.NDArray[np.int64], k: int) -> int:
    """Closest index ``j`` to ``k`` with ``ts[j-1] != ts[j]`` (``ts`` sorted ascending)."""
    n = len(ts)
    changes = np.flatnonzero(ts[1:] != ts[:-1]) + 1  # valid cut positions in [1, n-1]
    if len(changes) == 0:
        raise SplitError("all rows share one timestamp: no strict temporal cut exists")
    pos = int(np.clip(k, 1, n - 1))
    i = int(np.searchsorted(changes, pos))
    candidates = [int(changes[j]) for j in (i - 1, i) if 0 <= j < len(changes)]
    # nearest; on ties prefer the later cut (keeps more data in the earlier part)
    return min(candidates, key=lambda c: (abs(c - pos), -c))


def temporal_split(
    meta_sorted: pd.DataFrame, train_frac: float, val_frac_of_train: float
) -> tuple[npt.NDArray[np.str_], pd.DataFrame]:
    """Return a partition label per row and an interval table (one row per window x part)."""
    if not (meta_sorted["row_id"].to_numpy() == np.arange(len(meta_sorted))).all():
        raise ValueError("meta must come from assign_row_ids (row_id == position)")
    part = np.empty(len(meta_sorted), dtype=object)
    ts_all = meta_sorted["timestamp"].to_numpy("datetime64[ns]").astype(np.int64)
    records: list[dict[str, object]] = []
    for (label, day), idx in meta_sorted.groupby(["label", "day"], sort=True).indices.items():
        start, stop = int(idx[0]), int(idx[-1]) + 1
        if stop - start != len(idx):
            raise ValueError("window rows are not contiguous; was meta sorted?")
        ts = ts_all[start:stop]
        n = stop - start
        try:
            k_test = nearest_boundary(ts, round(train_frac * n))
            k_val = nearest_boundary(ts[:k_test], round((1.0 - val_frac_of_train) * k_test))
        except SplitError as exc:
            raise SplitError(f"window ({label}, {day}) with {n} rows: {exc}") from exc
        bounds = {"train": (0, k_val), "val": (k_val, k_test), "test": (k_test, n)}
        for name, (a, b) in bounds.items():
            part[start + a : start + b] = name
            records.append(
                {
                    "label": label,
                    "day": day,
                    "partition": name,
                    "row_id_start": start + a,
                    "row_id_end": start + b,
                    "n_rows": b - a,
                    "ts_min": pd.Timestamp(ts[a]).isoformat(),
                    "ts_max": pd.Timestamp(ts[b - 1]).isoformat(),
                }
            )
    return part.astype(str), pd.DataFrame(records)


def ids_from_intervals(intervals: pd.DataFrame, partition: str) -> npt.NDArray[np.int64]:
    """Materialise sorted row ids of one partition from the interval table."""
    rows = intervals.loc[intervals["partition"] == partition]
    if rows.empty:
        return np.empty(0, dtype=np.int64)
    parts = [
        np.arange(a, b, dtype=np.int64)
        for a, b in zip(rows["row_id_start"], rows["row_id_end"], strict=True)
    ]
    return np.sort(np.concatenate(parts))
