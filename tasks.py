"""Cross-platform task runner (Windows has no `make`). The Makefile delegates here.

Usage:
    uv run python tasks.py <task> [--model A|B|C] [--fast]
    (FAST=1 in the environment is equivalent to --fast)

Tasks: setup, lint, format, typecheck, test, data, train, eval, figures, api, web, all, clean.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(*cmd: str, cwd: Path = ROOT) -> None:
    print("$", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, cwd=cwd, check=False)
    if result.returncode != 0:
        sys.exit(result.returncode)


def script(name: str, *extra: str, fast: bool) -> None:
    run(PY, str(ROOT / "scripts" / name), *extra, *(["--fast-dev-run"] if fast else []))


def t_setup(a: argparse.Namespace) -> None:
    run("uv", "sync", "--extra", "dev", "--extra", "api")
    run(PY, "-m", "pre_commit", "install")


def t_lint(a: argparse.Namespace) -> None:
    run(PY, "-m", "ruff", "check", "src", "tests", "scripts", "tasks.py")
    run(PY, "-m", "ruff", "format", "--check", "src", "tests", "scripts", "tasks.py")
    t_typecheck(a)


def t_format(a: argparse.Namespace) -> None:
    run(PY, "-m", "ruff", "check", "--fix", "src", "tests", "scripts", "tasks.py")
    run(PY, "-m", "ruff", "format", "src", "tests", "scripts", "tasks.py")


def t_typecheck(a: argparse.Namespace) -> None:
    run(PY, "-m", "mypy")


def t_test(a: argparse.Namespace) -> None:
    marker = ["-m", "not slow"] if a.fast else []
    run(PY, "-m", "pytest", "--cov=cybervision", "--cov-report=term-missing", *marker)


def t_data(a: argparse.Namespace) -> None:
    script("01_prepare_data.py", fast=a.fast)


def t_train(a: argparse.Namespace) -> None:
    script("02_train_gan.py", "--config", f"configs/gan_{a.model}.yaml", fast=a.fast)


def t_eval(a: argparse.Namespace) -> None:
    script("03_generate.py", fast=a.fast)
    script("04_evaluate.py", fast=a.fast)
    script("05_utility.py", fast=a.fast)


def t_figures(a: argparse.Namespace) -> None:
    script("06_make_figures.py", fast=a.fast)


def t_api(a: argparse.Namespace) -> None:
    if not (ROOT / "api" / "main.py").is_file():
        sys.exit("API not implemented yet (Phase 5).")
    run(PY, "-m", "uvicorn", "api.main:app", "--reload", "--port", "8000")


def t_web(a: argparse.Namespace) -> None:
    if not (ROOT / "web" / "package.json").is_file():
        sys.exit("Frontend not implemented yet (Phase 5).")
    npm = shutil.which("npm") or "npm"
    run(npm, "install", cwd=ROOT / "web")
    run(npm, "run", "dev", cwd=ROOT / "web")


def t_all(a: argparse.Namespace) -> None:
    t_data(a)
    for model in "ABC":
        a.model = model
        t_train(a)
    t_eval(a)
    t_figures(a)


def t_clean(a: argparse.Namespace) -> None:
    for pattern in (".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov", ".coverage"):
        for p in ROOT.glob(pattern):
            shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()


TASKS: dict[str, Callable[[argparse.Namespace], None]] = {
    name.removeprefix("t_"): fn for name, fn in globals().items() if name.startswith("t_")
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("task", choices=sorted(TASKS))
    parser.add_argument("--model", choices=["A", "B", "C"], default=os.environ.get("MODEL", "A"))
    parser.add_argument("--fast", action="store_true", default=os.environ.get("FAST") == "1")
    args = parser.parse_args()
    TASKS[args.task](args)


if __name__ == "__main__":
    main()
