"""Thin CLI to build an isotonic calibrator from null-suite outputs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import json
import warnings

from orthoglmm.nulls import build_calibrator_from_null_dirs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build isotonic calibrator from null-suite JSONs")
    p.add_argument("null_dir", help="Directory containing null-suite JSON outputs")
    p.add_argument("--out", default="calibrator_zbeta.json", help="Output calibrator JSON path")
    return p


def main(argv: list[str] | None = None):
    warnings.warn(
        "orthoglmm-calibrate is a legacy NULL_*.json calibrator builder. "
        "For production genome-wide calibration, use scripts/calibrate.py with "
        "--calibration-backend solver_permutation.",
        FutureWarning,
        stacklevel=2,
    )
    args = build_parser().parse_args(argv)
    out = build_calibrator_from_null_dirs([Path(args.null_dir)])
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Wrote calibrator to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
