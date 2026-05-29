"""Thin CLI wrapper for the OrthoGLMM pipeline.

Delegates to `orthoglmm.pipeline_cli` which owns argparse wiring.
"""
from __future__ import annotations

import sys
import warnings

from orthoglmm.pipeline_cli import main


if __name__ == "__main__":
    warnings.warn(
        "orthoglmm.cli / orthoglmm-pipeline is deprecated. Use the deterministic "
        "workflow (`pixi run pipeline` or scripts/prepare_data.py -> "
        "scripts/run_ridge_solver.py -> scripts/calibrate.py) for production scans.",
        FutureWarning,
        stacklevel=2,
    )
    sys.exit(main())
