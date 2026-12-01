"""Shared fixtures: a Phase 2 pipeline run on synthetic CIC-like data (no real data needed)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from cybervision.config import ConstraintsConfig, DataConfig, load_config, load_raw
from cybervision.data.pipeline import DataPaths, prepare_data
from cybervision.utils.io import repo_root
from tests.synthetic_cic import write_synthetic_cic


def make_test_config(**overrides: Any) -> DataConfig:
    raw = load_raw(repo_root() / "configs" / "data.yaml")
    raw["reduced"] = {**raw["reduced"], "auto_minority_threshold": 0.15, "min_rows_per_class": 5}
    raw["features"] = {**raw["features"], "correlation_sample_rows": 1000}
    raw.update(overrides)
    return DataConfig.model_validate(raw)


@dataclass(frozen=True)
class PipelineRun:
    cfg: DataConfig
    cons: ConstraintsConfig
    paths: DataPaths
    summary: dict[str, Any]
    injected: dict[str, int]


def run_pipeline(root: Path, cfg: DataConfig, **kwargs: Any) -> tuple[DataPaths, dict[str, Any]]:
    cons = load_config("configs/constraints.yaml", ConstraintsConfig)
    paths = DataPaths(
        raw_dir=root / "raw",
        processed_dir=root / "processed",
        splits_dir=root / "splits",
        results_dir=root / "results",
    )
    return paths, prepare_data(cfg, cons, paths, **kwargs)


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory: pytest.TempPathFactory) -> PipelineRun:
    root = tmp_path_factory.mktemp("cic")
    injected = write_synthetic_cic(root / "raw")
    cfg = make_test_config()
    paths, summary = run_pipeline(root, cfg)
    cons = load_config("configs/constraints.yaml", ConstraintsConfig)
    return PipelineRun(cfg, cons, paths, summary, injected)
