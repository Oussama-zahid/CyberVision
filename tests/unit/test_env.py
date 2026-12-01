from __future__ import annotations

from pathlib import Path

from cybervision.utils.env import write_environment
from cybervision.utils.io import read_json


def test_write_environment(tmp_path: Path) -> None:
    info = write_environment(tmp_path / "env.json")
    assert read_json(tmp_path / "env.json") == info
    assert info["packages"]["numpy"]
    assert info["python"].startswith("3.")
