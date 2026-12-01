"""Frozen split artefacts (versioned in ``data/splits/``) and the single data access point.

``load_partition`` is the ONLY way the generator and the classifiers obtain real rows;
both therefore receive exactly the same reduced subset (fairness rule, tested).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import yaml

from cybervision.config import ConstraintsConfig
from cybervision.data.scaler import SignLogMinMaxScaler
from cybervision.data.split import PARTITIONS, ids_from_intervals
from cybervision.utils.io import read_json, sha256_bytes, sha256_file

INTERVALS = "intervals.csv"
MINORITY_RANKS = "minority_ranks.csv"
REGIMES = "regimes.csv"
FEATURE_META = "feature_meta.json"
CONSTRAINTS = "constraints_effective.yaml"
MANIFEST = "manifest.json"
CLEAN_FILE = "clean.parquet"

IntArray = npt.NDArray[np.int64]


def scaler_file(regime: str) -> str:
    return f"scaler_{regime}.json"


def ids_sha256(ids: IntArray) -> str:
    """Hash of a sorted id list (little-endian int64), recorded in the manifest."""
    return sha256_bytes(np.sort(ids).astype("<i8").tobytes())


def artefact_hashes(splits_dir: Path) -> dict[str, str]:
    """SHA-256 of every frozen artefact except the manifest itself."""
    return {
        p.name: sha256_file(p)
        for p in sorted(splits_dir.iterdir())
        if p.is_file() and p.name not in {MANIFEST, ".gitkeep"}
    }


@dataclass(frozen=True)
class FrozenSplits:
    splits_dir: Path
    intervals: pd.DataFrame
    ranks: pd.DataFrame
    regimes: pd.DataFrame
    feature_meta: list[dict[str, Any]]
    manifest: dict[str, Any]

    @classmethod
    def load(cls, splits_dir: Path, *, verify: bool = True) -> FrozenSplits:
        manifest = read_json(splits_dir / MANIFEST)
        if verify:
            actual = artefact_hashes(splits_dir)
            if actual != manifest["artefacts"]:
                diff = sorted(set(actual.items()) ^ set(manifest["artefacts"].items()))
                raise RuntimeError(f"frozen splits modified or incomplete: {diff}")
        return cls(
            splits_dir=splits_dir,
            intervals=pd.read_csv(splits_dir / INTERVALS),
            ranks=pd.read_csv(splits_dir / MINORITY_RANKS),
            regimes=pd.read_csv(splits_dir / REGIMES),
            feature_meta=list(read_json(splits_dir / FEATURE_META)),
            manifest=manifest,
        )

    @property
    def features(self) -> list[str]:
        return [str(m["name"]) for m in self.feature_meta]

    @property
    def minority_classes(self) -> list[str]:
        return list(self.manifest["minority_classes"])

    @property
    def regime_names(self) -> list[str]:
        return sorted(self.regimes["regime"].unique())

    def partition_ids(self, partition: str, regime: str = "full") -> IntArray:
        """Sorted row ids. ``regime`` only affects the train partition."""
        if partition not in PARTITIONS:
            raise ValueError(f"unknown partition {partition!r}")
        if regime not in self.regime_names:
            raise ValueError(f"unknown regime {regime!r}; available: {self.regime_names}")
        ids = ids_from_intervals(self.intervals, partition)
        if partition != "train" or regime == "full":
            return ids
        table = self.regimes.loc[self.regimes["regime"] == regime].set_index("label")["n_kept"]
        minority = set(self.minority_classes)
        drop = self.ranks.loc[
            self.ranks["label"].isin(minority)
            & (self.ranks["rank"] >= self.ranks["label"].map(table))
        ]["row_id"].to_numpy(np.int64)
        return np.setdiff1d(ids, drop, assume_unique=True)

    def scaler(self, regime: str) -> SignLogMinMaxScaler:
        return SignLogMinMaxScaler.load(self.splits_dir / scaler_file(regime))

    def constraints(self) -> ConstraintsConfig:
        with (self.splits_dir / CONSTRAINTS).open(encoding="utf-8") as fh:
            return ConstraintsConfig.model_validate(yaml.safe_load(fh) or {})


def load_rows(
    clean_file: Path, row_ids: IntArray, columns: list[str] | None = None
) -> pd.DataFrame:
    """Read the given rows (sorted by ``row_id``) from the cleaned parquet file."""
    dataset = ds.dataset(clean_file, format="parquet")
    cols = None if columns is None else ["row_id", *[c for c in columns if c != "row_id"]]
    table = dataset.to_table(columns=cols, filter=pc.field("row_id").isin(row_ids))
    df = table.to_pandas().sort_values("row_id", kind="mergesort").reset_index(drop=True)
    if len(df) != len(row_ids):
        raise RuntimeError(f"expected {len(row_ids)} rows, found {len(df)}: stale processed data?")
    return df


def load_partition(
    splits: FrozenSplits,
    processed_dir: Path,
    partition: str,
    regime: str = "full",
    *,
    with_meta: bool = False,
) -> pd.DataFrame:
    """``row_id, label, <selected features>`` (+ ``day, timestamp`` if ``with_meta``)."""
    extra = ["day", "timestamp"] if with_meta else []
    ids = splits.partition_ids(partition, regime)
    return load_rows(processed_dir / CLEAN_FILE, ids, ["label", *extra, *splits.features])
