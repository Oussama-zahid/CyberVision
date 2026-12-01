"""Hard (non-differentiable) plausibility checks on denormalised tabular data.

Used (i) in Phase 2 to keep only constraints that real training flows satisfy, and
(ii) in Phase 4 to report violation rates for real / SMOTE / A / B / C samples, before
and after post-processing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

from cybervision.config import ConstraintsConfig

BoolArray = npt.NDArray[np.bool_]

ABS_TOL = 1e-6
REL_TOL_ORDER = 1e-9


def restrict_constraints(cons: ConstraintsConfig, available: Sequence[str]) -> ConstraintsConfig:
    """Drop every constraint that references a feature absent from ``available``."""
    avail = set(available)
    return ConstraintsConfig(
        non_negative=tuple(f for f in cons.non_negative if f in avail),
        integer=tuple(f for f in cons.integer if f in avail),
        binary_flag=tuple(f for f in cons.binary_flag if f in avail),
        ordering=tuple(o for o in cons.ordering if set(o.chain) <= avail),
        total_consistency=tuple(
            t for t in cons.total_consistency if {t.total, t.count, t.mean} <= avail
        ),
    )


def violation_matrix(df: pd.DataFrame, cons: ConstraintsConfig) -> pd.DataFrame:
    """Boolean frame (rows x constraints), True where a row violates the constraint.

    Column names: ``non_negative:<f>``, ``integer:<f>``, ``binary_flag:<f>``,
    ``ordering:<name>``, ``total_consistency:<name>``.
    """
    out: dict[str, BoolArray] = {}
    for f in cons.non_negative:
        out[f"non_negative:{f}"] = df[f].to_numpy(float) < -ABS_TOL
    for f in cons.integer:
        v = df[f].to_numpy(float)
        out[f"integer:{f}"] = np.abs(v - np.round(v)) > ABS_TOL * np.maximum(1.0, np.abs(v))
    for f in cons.binary_flag:
        v = df[f].to_numpy(float)
        out[f"binary_flag:{f}"] = ~(np.isclose(v, 0.0) | np.isclose(v, 1.0))
    for o in cons.ordering:
        bad = np.zeros(len(df), dtype=bool)
        for a, b in zip(o.chain[:-1], o.chain[1:], strict=True):
            va, vb = df[a].to_numpy(float), df[b].to_numpy(float)
            tol = ABS_TOL + REL_TOL_ORDER * np.maximum(np.abs(va), np.abs(vb))
            bad |= va > vb + tol
        out[f"ordering:{o.name}"] = bad
    for t in cons.total_consistency:
        total = df[t.total].to_numpy(float)
        expected = (df[t.count].to_numpy(float) + t.count_offset) * df[t.mean].to_numpy(float)
        scale = np.maximum(np.abs(total), np.abs(expected))
        err = np.abs(total - expected)
        out[f"total_consistency:{t.name}"] = (err > ABS_TOL) & (err > t.rel_tol * scale)
    return pd.DataFrame(out, index=df.index)


def violation_rates(df: pd.DataFrame, cons: ConstraintsConfig) -> pd.DataFrame:
    """Per-constraint violation rate plus an ``any`` row (share of rows with >= 1 violation)."""
    vm = violation_matrix(df, cons)
    if vm.shape[1] == 0:
        return pd.DataFrame({"constraint": ["any"], "n_rows": [len(df)], "rate": [0.0]})
    rates = vm.mean(axis=0)
    table = pd.DataFrame(
        {"constraint": rates.index, "n_rows": len(df), "rate": rates.to_numpy(float)}
    )
    any_row = pd.DataFrame(
        {"constraint": ["any"], "n_rows": [len(df)], "rate": [float(vm.any(axis=1).mean())]}
    )
    return pd.concat([table, any_row], ignore_index=True)
