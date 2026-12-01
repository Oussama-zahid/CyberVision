"""Vector <-> 8x8 matrix encoding with a padding mask.

A feature vector of length ``d <= 64`` fills the matrix row-major; cells ``>= d`` are set
to ``pad_value`` and flagged ``False`` in the mask. This is a *visual encoding*, not a
natural image: neighbouring cells have no physical relationship.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

SIDE = 8
CELLS = SIDE * SIDE


def _check_d(d: int) -> None:
    if not 1 <= d <= CELLS:
        raise ValueError(f"feature dimension must be in [1, {CELLS}], got {d}")


def padding_mask(d: int) -> npt.NDArray[np.bool_]:
    """``(8, 8)`` boolean mask, True where a real feature is stored."""
    _check_d(d)
    return (np.arange(CELLS) < d).reshape(SIDE, SIDE)


def to_matrix(x: npt.NDArray[np.float64], pad_value: float = 0.0) -> npt.NDArray[np.float64]:
    """``(n, d)`` -> ``(n, 8, 8)``."""
    if x.ndim != 2:
        raise ValueError("x must be 2-D (n, d)")
    n, d = x.shape
    _check_d(d)
    out = np.full((n, CELLS), pad_value, dtype=x.dtype)
    out[:, :d] = x
    return out.reshape(n, SIDE, SIDE)


def from_matrix(m: npt.NDArray[np.float64], d: int) -> npt.NDArray[np.float64]:
    """``(n, 8, 8)`` -> ``(n, d)`` (exact inverse of :func:`to_matrix`)."""
    _check_d(d)
    if m.ndim != 3 or m.shape[1:] != (SIDE, SIDE):
        raise ValueError("m must have shape (n, 8, 8)")
    return m.reshape(m.shape[0], CELLS)[:, :d].copy()


def to_matrix_torch(x: torch.Tensor, pad_value: float = 0.0) -> torch.Tensor:
    """Torch version: ``(n, d)`` -> ``(n, 1, 8, 8)`` (channel dim for conv nets)."""
    n, d = x.shape
    _check_d(d)
    pad = x.new_full((n, CELLS - d), pad_value)
    return torch.cat([x, pad], dim=1).reshape(n, 1, SIDE, SIDE)


def from_matrix_torch(m: torch.Tensor, d: int) -> torch.Tensor:
    """Torch version: ``(n, 1, 8, 8)`` or ``(n, 8, 8)`` -> ``(n, d)``."""
    _check_d(d)
    return m.reshape(m.shape[0], CELLS)[:, :d]
