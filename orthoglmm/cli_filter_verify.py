"""CLI wrapper for the filter/verify stage (reuses `scripts/verify_candidates.py`)."""

from __future__ import annotations

import sys
from scripts.verify_candidates import build_parser, main as _run_verify  # type: ignore


def parse_args(argv: list[str] | None = None):
    return build_parser().parse_args(argv)


def run(args) -> int:
    return _run_verify(args) or 0


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(int(main()))
