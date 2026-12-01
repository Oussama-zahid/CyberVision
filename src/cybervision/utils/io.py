"""I/O helpers: repository paths, JSON/YAML, and SHA-256 hashing for frozen splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

_CHUNK = 1 << 20


def repo_root() -> Path:
    """Return the repository root (directory containing ``pyproject.toml``)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("pyproject.toml not found above " + str(here))


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_file(path: Path) -> str:
    """Hex SHA-256 digest of a file's bytes (streamed)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Hex SHA-256 digest of in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def read_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping; an empty file yields an empty dict."""
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a YAML mapping, got {type(data).__name__}")
    return data


def write_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as pretty, key-sorted UTF-8 JSON (stable diffs)."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)
