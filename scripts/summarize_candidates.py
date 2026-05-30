"""Simple summarizer to copy calibrated and rich outputs into final artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def choose_rich_candidates_path(top_rich: str | Path, top_simple: str | Path) -> Path:
    rich = Path(top_rich)
    return rich if rich.exists() else Path(top_simple)


def load_summary_tables(
    genome_wide: str | Path, top_simple: str | Path, top_rich: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    gw = pd.read_csv(genome_wide)
    rich = pd.read_csv(choose_rich_candidates_path(top_rich, top_simple))
    return gw, rich


def write_summary_tables(
    gw: pd.DataFrame, rich: pd.DataFrame, out_dir: str | Path
) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "genome_wide": out / "genome_wide_stats.csv",
        "top_candidates_rich": out / "top_candidates_rich.csv",
    }
    gw.to_csv(outputs["genome_wide"], index=False)
    rich.to_csv(outputs["top_candidates_rich"], index=False)
    return outputs


def main(args: argparse.Namespace) -> None:
    gw, rich = load_summary_tables(args.genome_wide, args.top_simple, args.top_rich)
    write_summary_tables(gw, rich, args.out_dir)
    print(f"Wrote summaries to {Path(args.out_dir)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Summarize calibrated and verified outputs")
    p.add_argument("--genome-wide", required=True)
    p.add_argument("--top-simple", required=True)
    p.add_argument("--top-rich", required=False, default="top_candidates_rich.csv")
    p.add_argument("--out-dir", default="results")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
