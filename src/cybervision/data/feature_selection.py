"""Unsupervised-first selection of <= 64 features, fitted on the reduced training partition.

1. drop features constant / near-constant on train (variance of ``signed_log1p``);
2. greedy redundancy pruning: features are visited by priority (``always_keep``, then
   ``protected``, then other constraint features, then raw column order) and kept only if
   ``|corr|`` (Pearson on ``signed_log1p`` values) with every kept feature is below the
   threshold. ``protected`` features (members of min/mean/max orderings and total
   consistencies) are never pruned for redundancy: the redundancy *is* the structure the
   plausibility penalty of variant B must enforce (ADR-014);
3. if more than ``max_features`` remain, keep the highest ANOVA-F features (relevance).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from cybervision.data.scaler import signed_log1p

FloatArray = npt.NDArray[np.float64]


@dataclass
class RunningStats:
    """Streaming per-feature statistics over training batches."""

    features: tuple[str, ...]
    n: int = 0
    minimum: FloatArray = field(init=False)
    maximum: FloatArray = field(init=False)
    f_sum: FloatArray = field(init=False)
    f_sumsq: FloatArray = field(init=False)
    f_min: FloatArray = field(init=False)
    f_max: FloatArray = field(init=False)
    all_integer: npt.NDArray[np.bool_] = field(init=False)
    all_binary: npt.NDArray[np.bool_] = field(init=False)

    def __post_init__(self) -> None:
        d = len(self.features)
        self.minimum = np.full(d, np.inf)
        self.maximum = np.full(d, -np.inf)
        self.f_sum = np.zeros(d)
        self.f_sumsq = np.zeros(d)
        self.f_min = np.full(d, np.inf)
        self.f_max = np.full(d, -np.inf)
        self.all_integer = np.ones(d, dtype=bool)
        self.all_binary = np.ones(d, dtype=bool)

    def update(self, x: FloatArray) -> None:
        if x.shape[0] == 0:
            return
        f = signed_log1p(x)
        self.n += x.shape[0]
        self.minimum = np.minimum(self.minimum, x.min(axis=0))
        self.maximum = np.maximum(self.maximum, x.max(axis=0))
        self.f_sum += f.sum(axis=0)
        self.f_sumsq += (f**2).sum(axis=0)
        self.f_min = np.minimum(self.f_min, f.min(axis=0))
        self.f_max = np.maximum(self.f_max, f.max(axis=0))
        self.all_integer &= (x == np.round(x)).all(axis=0)
        self.all_binary &= ((x == 0) | (x == 1)).all(axis=0)

    @property
    def f_variance(self) -> FloatArray:
        if self.n == 0:
            return np.zeros(len(self.features))
        mean = self.f_sum / self.n
        return np.maximum(self.f_sumsq / self.n - mean**2, 0.0)


def anova_f(f: FloatArray, labels: npt.NDArray[np.str_]) -> FloatArray:
    """One-way ANOVA F statistic per column (between / within class variance)."""
    classes = np.unique(labels)
    grand = f.mean(axis=0)
    ss_between = np.zeros(f.shape[1])
    ss_within = np.zeros(f.shape[1])
    for c in classes:
        fc = f[labels == c]
        mc = fc.mean(axis=0)
        ss_between += len(fc) * (mc - grand) ** 2
        ss_within += ((fc - mc) ** 2).sum(axis=0)
    df_b, df_w = max(len(classes) - 1, 1), max(len(f) - len(classes), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = (ss_between / df_b) / (ss_within / df_w)
    return np.nan_to_num(stat, nan=0.0, posinf=np.finfo(float).max)


def select_features(
    stats: RunningStats,
    sample: pd.DataFrame,
    *,
    priority: Sequence[str],
    always_keep: Sequence[str],
    protected: Sequence[str] = (),
    min_variance: float,
    max_abs_correlation: float,
    max_features: int,
) -> tuple[list[str], pd.DataFrame]:
    """Return selected feature names (in priority order) and a per-feature report."""
    names = list(stats.features)
    var = dict(zip(names, stats.f_variance, strict=True))
    f_sample = signed_log1p(sample[names].to_numpy(np.float64))
    fstat = dict(zip(names, anova_f(f_sample, sample["label"].to_numpy(str)), strict=True))
    report = {n: {"feature": n, "f_variance": var[n], "anova_f": fstat[n]} for n in names}

    order = [n for n in dict.fromkeys([*always_keep, *protected, *priority, *names]) if n in var]
    forced = set(always_keep) | set(protected)
    candidates = []
    for n in order:
        if var[n] <= min_variance and n not in always_keep:
            report[n]["status"] = "dropped_constant"
        else:
            candidates.append(n)

    col = {n: i for i, n in enumerate(names)}
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(f_sample[:, [col[n] for n in candidates]], rowvar=False)
    corr = np.nan_to_num(np.atleast_2d(corr), nan=0.0)
    kept: list[int] = []
    for i, n in enumerate(candidates):
        if kept and n not in forced:
            j = max(kept, key=lambda k: abs(corr[i, k]))
            if abs(corr[i, j]) > max_abs_correlation:
                report[n]["status"] = "dropped_correlated"
                report[n]["correlated_with"] = candidates[j]
                report[n]["abs_corr"] = float(abs(corr[i, j]))
                continue
        kept.append(i)
    selected = [candidates[i] for i in kept]

    if len(selected) > max_features:
        must = [n for n in selected if n in forced]
        if len(must) > max_features:
            raise ValueError(f"{len(must)} forced features exceed max_features={max_features}")
        rest = sorted((n for n in selected if n not in forced), key=lambda n: -fstat[n])
        allowed = set(must + rest[: max_features - len(must)])
        for n in selected:
            if n not in allowed:
                report[n]["status"] = "dropped_rank"
        selected = [n for n in selected if n in allowed]
    for n in selected:
        report[n]["status"] = "selected_protected" if n in forced else "selected"
    return selected, pd.DataFrame(list(report.values()))


def feature_kind(is_binary: bool, is_integer: bool) -> str:
    if is_binary:
        return "binary_flag"
    return "count" if is_integer else "continuous"


def build_feature_meta(selected: Sequence[str], stats: RunningStats) -> list[dict[str, object]]:
    idx = {n: i for i, n in enumerate(stats.features)}
    meta = []
    for position, n in enumerate(selected):
        i = idx[n]
        meta.append(
            {
                "name": n,
                "index": position,
                "kind": feature_kind(bool(stats.all_binary[i]), bool(stats.all_integer[i])),
                "train_min": float(stats.minimum[i]),
                "train_max": float(stats.maximum[i]),
            }
        )
    return meta
