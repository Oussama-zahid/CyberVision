"""Global seeding for reproducible runs (Python, NumPy, PyTorch)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = False) -> np.random.Generator:
    """Seed every RNG used by the project and return a dedicated NumPy ``Generator``.

    Args:
        seed: Non-negative integer seed.
        deterministic: If True, also request deterministic PyTorch kernels (slower;
            used for CPU smoke tests, not for GPU training).

    Returns:
        A ``numpy.random.Generator`` seeded with ``seed``. Prefer passing this
        generator explicitly over relying on the legacy global NumPy state.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # legacy global state, still used by some libraries  # noqa: NPY002

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    return np.random.default_rng(seed)
