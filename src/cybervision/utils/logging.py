"""Project-wide logger with a single consistent format."""

from __future__ import annotations

import logging
import sys

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a named logger; configures the root handler on first call."""
    global _configured  # noqa: PLW0603
    if not _configured:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        root = logging.getLogger("cybervision")
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
        _configured = True
    if not name.startswith("cybervision"):
        name = f"cybervision.{name}"
    return logging.getLogger(name)
