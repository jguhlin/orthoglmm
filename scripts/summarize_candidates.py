"""Simple summarizer to copy calibrated and rich outputs into final artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main(args: argparse.Namespace) -> None:
    gw = pd.read_csv(args.genome_wide)
    rich = pd.read_csv(args.top_rich) if Path(args.top_rich).exists() else pd.read_csv(args.top_simple)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gw.to_csv(out_dir / "genome_wide_stats.csv", index=False)
    rich.to_csv(out_dir / "top_candidates_rich.csv", index=False)
    print(f"Wrote summaries to {out_dir}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Summarize calibrated and verified outputs")
    p.add_argument("--genome-wide", required=True)
    p.add_argument("--top-simple", required=True)
    p.add_argument("--top-rich", required=False, default="top_candidates_rich.csv")
    p.add_argument("--out-dir", default="results")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
