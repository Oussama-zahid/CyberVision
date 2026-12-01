"""Record the execution environment (local vs Kaggle versions may differ, ADR-010)."""

from __future__ import annotations

import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from cybervision.utils.io import write_json

PACKAGES = (
    "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "imbalanced-learn",
    "lightgbm", "torch", "pydantic", "cybervision",
)  # fmt: skip


def environment_info() -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    info: dict[str, Any] = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "cuda": None,
    }
    try:
        import torch  # noqa: PLC0415 - optional, may be blocked by OS policy (ADR-008)

        if torch.cuda.is_available():
            info["cuda"] = {"version": torch.version.cuda, "device": torch.cuda.get_device_name(0)}
    except (ImportError, OSError):  # torch missing or blocked by OS policy
        pass
    return info


def write_environment(path: Path) -> dict[str, Any]:
    info = environment_info()
    write_json(info, path)
    return info
