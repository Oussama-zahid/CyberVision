"""Signed-log + min-max scaler with a differentiable PyTorch inverse (ADR-004).

Forward:  f(x) = sign(x) * log1p(|x|)  then  z = a + (f - lo) / (hi - lo) * (b - a)
Inverse:  f = lo + (z - a) / (b - a) * (hi - lo)  then  x = sign(f) * expm1(|f|)

``lo``/``hi`` are the min/max of f(x) on the **reduced training partition only**. A
feature that is constant on that partition gets a unit denominator (no division by 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from cybervision.utils.io import read_json, write_json

FloatArray = npt.NDArray[np.float64]


def signed_log1p(x: FloatArray) -> FloatArray:
    return np.sign(x) * np.log1p(np.abs(x))


def signed_expm1(f: FloatArray) -> FloatArray:
    return np.sign(f) * np.expm1(np.abs(f))


@dataclass(frozen=True)
class SignLogMinMaxScaler:
    features: tuple[str, ...]
    lo: FloatArray
    hi: FloatArray
    feature_range: tuple[float, float] = (-1.0, 1.0)

    def __post_init__(self) -> None:
        d = len(self.features)
        if self.lo.shape != (d,) or self.hi.shape != (d,):
            raise ValueError(f"lo/hi must have shape ({d},)")
        if np.any(self.hi < self.lo):
            raise ValueError("hi must be >= lo for every feature")

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        x: FloatArray,
        features: tuple[str, ...],
        feature_range: tuple[float, float] = (-1.0, 1.0),
    ) -> SignLogMinMaxScaler:
        """Fit on a training matrix ``(n, d)`` (n >= 1, finite values)."""
        if x.ndim != 2 or x.shape[1] != len(features) or x.shape[0] == 0:
            raise ValueError("x must be a non-empty (n, d) matrix matching features")
        if not np.isfinite(x).all():
            raise ValueError("x contains non-finite values")
        f = signed_log1p(x.astype(np.float64))
        return cls(features, f.min(axis=0), f.max(axis=0), feature_range)

    @classmethod
    def from_running_minmax(
        cls,
        features: tuple[str, ...],
        f_min: FloatArray,
        f_max: FloatArray,
        feature_range: tuple[float, float] = (-1.0, 1.0),
    ) -> SignLogMinMaxScaler:
        """Build from min/max of ``signed_log1p(x)`` accumulated over streamed batches."""
        return cls(features, np.asarray(f_min, float), np.asarray(f_max, float), feature_range)

    # ---------------------------------------------------------------- transform
    @property
    def _denom(self) -> FloatArray:
        span = self.hi - self.lo
        return np.where(span > 0, span, 1.0)

    def transform(self, x: FloatArray) -> FloatArray:
        a, b = self.feature_range
        return a + (signed_log1p(x) - self.lo) / self._denom * (b - a)

    def inverse_transform(self, z: FloatArray) -> FloatArray:
        a, b = self.feature_range
        return signed_expm1(self.lo + (z - a) / (b - a) * self._denom)

    def inverse_transform_torch(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable inverse (used by the plausibility penalty in denormalised space)."""
        a, b = self.feature_range
        lo = torch.as_tensor(self.lo, dtype=z.dtype, device=z.device)
        denom = torch.as_tensor(self._denom, dtype=z.dtype, device=z.device)
        f = lo + (z - a) / (b - a) * denom
        return torch.sign(f) * torch.expm1(torch.abs(f))

    # ---------------------------------------------------------------------- I/O
    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "sign_log1p_minmax",
            "features": list(self.features),
            "lo": self.lo.tolist(),
            "hi": self.hi.tolist(),
            "feature_range": list(self.feature_range),
        }

    def save(self, path: Path) -> None:
        write_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: Path) -> SignLogMinMaxScaler:
        d = read_json(path)
        lo_r, hi_r = d["feature_range"]
        return cls(
            tuple(d["features"]),
            np.asarray(d["lo"], dtype=np.float64),
            np.asarray(d["hi"], dtype=np.float64),
            (float(lo_r), float(hi_r)),
        )
