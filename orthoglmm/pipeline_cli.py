"""CLI-only surface for the per-orthogroup pipeline.

This keeps argparse construction separate from computational logic to make
it easier to import pipeline routines without side effects and to give
Nextflow a stable entrypoint.
"""
from __future__ import annotations

import sys

from orthoglmm.pipeline import main as _main


def main(argv: list[str] | None = None):
    # Keep CLI thin: rely on pipeline.main to parse and execute.
    return _main(argv or sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
