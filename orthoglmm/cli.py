"""Thin CLI wrapper for the OrthoGLMM pipeline.

Delegates to `orthoglmm.pipeline_cli` which owns argparse wiring.
"""
from __future__ import annotations

import sys

from orthoglmm.pipeline_cli import main


if __name__ == "__main__":
    sys.exit(main())
