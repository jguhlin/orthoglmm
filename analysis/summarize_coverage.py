#!/usr/bin/env python3
"""Summarize orthogroup and phenotype coverage.

This utility counts, for each orthogroup, how many species contain the
orthogroup and how many are missing it. It also tallies how many species
fall into each state for each phenotype. Any orthogroup or phenotype that
has fewer than a minimum number of species per state is flagged so that it
can be excluded prior to modeling.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import pandas as pd


def summarize_orthogroups(og_df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Summarize presence/absence counts for each orthogroup.

    Parameters
    ----------
    og_df: pandas.DataFrame
        Table with species in the first column and orthogroup presence/absence
        (0/1) in remaining columns.
    threshold: int
        Minimum number of species required in each state.

    Returns
    -------
    pandas.DataFrame
        Columns: ``orthogroup``, ``n_present``, ``n_absent``,
        ``insufficient_variation``.
    """

    records = []
    for og in og_df.columns[1:]:
        col = og_df[og]
        present = (col > 0).sum()
        absent = (col == 0).sum()
        insufficient = min(present, absent) < threshold
        records.append(
            {
                "orthogroup": og,
                "n_present": int(present),
                "n_absent": int(absent),
                "insufficient_variation": insufficient,
            }
        )

    return pd.DataFrame(records)


def summarize_phenotypes(ph_df: pd.DataFrame, threshold: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize counts for each phenotype state.

    Parameters
    ----------
    ph_df: pandas.DataFrame
        Table with species in first column and phenotype values in remaining
        columns.
    threshold: int
        Minimum number of species required in each state.

    Returns
    -------
    Tuple[pandas.DataFrame, pandas.DataFrame]
        ``(summary, insufficient)`` where ``summary`` contains columns
        ``phenotype``, ``state`` and ``n``, and ``insufficient`` lists
        phenotypes failing the threshold.
    """

    summary_records = []
    insufficient = []
    for ph in ph_df.columns[1:]:
        counts = ph_df[ph].value_counts(dropna=False).to_dict()
        if counts:
            min_count = min(counts.values())
            if min_count < threshold:
                insufficient.append(ph)
            for state, count in counts.items():
                summary_records.append(
                    {"phenotype": ph, "state": state, "n": int(count)}
                )

    summary = pd.DataFrame(summary_records)
    insufficient_df = pd.DataFrame({"phenotype": insufficient})
    return summary, insufficient_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize orthogroup and phenotype coverage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--orthogroups",
        required=True,
        help="CSV with species in first column and orthogroup presence/absence in remaining columns.",
    )
    parser.add_argument(
        "--phenotypes",
        required=True,
        help="CSV with species in first column and phenotype values in remaining columns.",
    )
    parser.add_argument(
        "--output_dir",
        default=".",
        help="Directory to write summary tables.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=5,
        help="Minimum number of species per state required to avoid flagging.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summarize orthogroup coverage
    og_df = pd.read_csv(args.orthogroups)
    og_summary = summarize_orthogroups(og_df, args.threshold)
    og_summary.to_csv(output_dir / "orthogroup_coverage.csv", index=False)
    og_summary[og_summary["insufficient_variation"]].to_csv(
        output_dir / "orthogroups_low_variation.csv", index=False
    )

    # Summarize phenotype coverage
    ph_df = pd.read_csv(args.phenotypes)
    ph_summary, ph_insufficient = summarize_phenotypes(ph_df, args.threshold)
    ph_summary.to_csv(output_dir / "phenotype_coverage.csv", index=False)
    ph_insufficient.to_csv(output_dir / "phenotypes_low_variation.csv", index=False)

    print(
        f"Wrote orthogroup coverage to {output_dir / 'orthogroup_coverage.csv'}\n"
        f"Wrote phenotype coverage to {output_dir / 'phenotype_coverage.csv'}"
    )


if __name__ == "__main__":
    main()
