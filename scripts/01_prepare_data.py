"""Phase 2: clean CIC-IDS2017, freeze temporal splits and reduced regimes, select features,
fit scalers, validate constraints on real train data.

Examples:
    uv run python scripts/01_prepare_data.py                    # full run, verifies if frozen
    uv run python scripts/01_prepare_data.py --fast-dev-run     # 2 % sample -> data/fast/
    # Kaggle:
    python scripts/01_prepare_data.py --raw-dir /kaggle/input/trafficlabelling \
        --out-root /kaggle/working/cybervision

    # Kaggle, with the frozen splits from the repository (recommended):
    python scripts/01_prepare_data.py --rebuild-processed --raw-dir /kaggle/input/...

--fast-dev-run never touches data/splits/ (frozen artefacts).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cybervision.config import ConstraintsConfig, DataConfig, load_config
from cybervision.data.pipeline import (
    DataPaths,
    FrozenSplitsChangedError,
    prepare_data,
    rebuild_processed,
)
from cybervision.utils.io import repo_root
from cybervision.utils.logging import get_logger
from cybervision.utils.seed import set_seed

log = get_logger("scripts.prepare_data")


def resolve_paths(cfg: DataConfig, raw_dir: Path | None, out_root: Path, fast: bool) -> DataPaths:
    raw = raw_dir if raw_dir is not None else out_root / cfg.raw_dir
    if fast:
        return DataPaths(
            raw_dir=raw,
            processed_dir=out_root / "data" / "fast" / "processed",
            splits_dir=out_root / "data" / "fast" / "splits",
            results_dir=out_root / "results" / "fast",
        )
    return DataPaths(
        raw_dir=raw,
        processed_dir=out_root / cfg.processed_dir,
        splits_dir=out_root / cfg.splits_dir,
        results_dir=out_root / cfg.results_dir,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-dir", type=Path, default=None, help="override cfg.raw_dir")
    parser.add_argument(
        "--out-root", type=Path, default=None, help="root for outputs (default: repo)"
    )
    parser.add_argument(
        "--fast-dev-run", action="store_true", help="2 %% sample, outputs in data/fast/"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite frozen splits if they differ"
    )
    parser.add_argument(
        "--rebuild-processed",
        action="store_true",
        help="Kaggle: rebuild data/processed from raw against the committed frozen splits",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    cfg = load_config(args.config, DataConfig)
    cons = load_config(cfg.constraints_path, ConstraintsConfig)
    out_root = args.out_root if args.out_root is not None else repo_root()
    paths = resolve_paths(cfg, args.raw_dir, out_root, args.fast_dev_run)
    log.info("paths: %s", paths)
    try:
        if args.rebuild_processed:
            summary = rebuild_processed(cfg, cons, paths, seed=args.seed)
        else:
            summary = prepare_data(
                cfg, cons, paths, fast=args.fast_dev_run, force=args.force, seed=args.seed
            )
    except FrozenSplitsChangedError as exc:
        log.error("%s", exc)
        return 2
    log.info(
        "done (%s): %d rows, %d features, minority classes: %s",
        summary["status"],
        summary["n_rows"],
        len(summary["features"]),
        ", ".join(summary["minority"]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
