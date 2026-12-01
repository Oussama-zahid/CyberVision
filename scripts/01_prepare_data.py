"""Clean CIC-IDS2017, select <=64 features, freeze temporal splits and reduced regimes, fit scaler.

Implemented in Phase 2. Until then this script exits with a non-zero status so that
`tasks.py all` can never report a pipeline success it did not achieve.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--fast-dev-run", action="store_true", help="CPU smoke test on a subsample")
    parser.parse_args()
    print("01_prepare_data.py: not implemented yet (Phase 2).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
