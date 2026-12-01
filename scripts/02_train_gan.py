"""Train a conditional WGAN-GP variant (A, B or C) with hourly checkpoints and GPU-time logging.

Implemented in Phase 3. Until then this script exits with a non-zero status so that
`tasks.py all` can never report a pipeline success it did not achieve.
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_A.yaml")
    parser.add_argument("--fast-dev-run", action="store_true", help="CPU smoke test on a subsample")
    parser.parse_args()
    print("02_train_gan.py: not implemented yet (Phase 3).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
