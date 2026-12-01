"""Tests for seeding, logging and I/O helpers."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pytest

from cybervision.utils.io import (
    read_json,
    read_yaml,
    repo_root,
    sha256_bytes,
    sha256_file,
    write_json,
)
from cybervision.utils.logging import get_logger
from cybervision.utils.seed import set_seed

SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _draw() -> tuple[float, float, list[float]]:
    torch = pytest.importorskip("torch")
    return (
        random.random(),
        float(np.random.rand()),  # noqa: NPY002 — checks the legacy global state too
        torch.rand(3).tolist(),
    )


def test_set_seed_reproducible() -> None:
    g1 = set_seed(123)
    first = (*_draw(), g1.random())
    g2 = set_seed(123)
    second = (*_draw(), g2.random())
    assert first == second


def test_set_seed_differs_across_seeds() -> None:
    a = set_seed(1).random()
    b = set_seed(2).random()
    assert a != b


def test_set_seed_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)


def test_sha256_known_vector(tmp_path: Path) -> None:
    assert sha256_bytes(b"abc") == SHA256_ABC
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert sha256_file(f) == SHA256_ABC


def test_json_roundtrip_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "m.json"
    write_json({"b": 1, "a": [1.5, "é"]}, path)
    assert read_json(path) == {"a": [1.5, "é"], "b": 1}
    text = path.read_text(encoding="utf-8")
    assert text.index('"a"') < text.index('"b"')  # sorted keys -> stable diffs
    assert text.endswith("\n")


def test_read_yaml_mapping_and_empty(tmp_path: Path) -> None:
    empty = tmp_path / "e.yaml"
    empty.write_text("", encoding="utf-8")
    assert read_yaml(empty) == {}
    bad = tmp_path / "l.yaml"
    bad.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(TypeError, match="mapping"):
        read_yaml(bad)


def test_repo_root_has_pyproject() -> None:
    assert (repo_root() / "pyproject.toml").is_file()


def test_logger_namespaced() -> None:
    log = get_logger("data.split")
    assert log.name == "cybervision.data.split"
    assert get_logger("cybervision.x").name == "cybervision.x"
    assert logging.getLogger("cybervision").handlers
