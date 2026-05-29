"""CLI-only surface for the per-orthogroup pipeline.

This keeps argparse construction separate from computational logic to make
it easier to import pipeline routines without side effects and to give
Nextflow a stable entrypoint.
"""
from __future__ import annotations

import sys
import warnings

from orthoglmm.pipeline import main as _main


def main(argv: list[str] | None = None):
    # Keep CLI thin: rely on pipeline.main to parse and execute.
    warnings.warn(
        "orthoglmm.pipeline_cli is deprecated and wraps the legacy Bayesian SVI "
        "pipeline. Use the deterministic workflow for production genome-wide "
        "scans.",
        FutureWarning,
        stacklevel=2,
    )
    return _main(argv or sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
