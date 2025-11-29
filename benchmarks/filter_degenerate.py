#!/usr/bin/env python3
"""Filter degenerate replicates before running slow phylogenetic fits.

Phyloglm/phylolm frequently choke on orthogroups where either the response
(gene presence/copy) or the simulated trait has no variance for a replicate.
Rather than sending those inputs downstream (and sorting out failures later),
we trim them here and emit a short summary so the benchmark harness knows how
many replicates actually reached the R back-ends.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


def _count_increment(counter: Dict[str, int], key: str) -> None:
    counter[key] = counter.get(key, 0) + 1


def filter_replicates(
    frame: pd.DataFrame,
    *,
    mode: str,
    species_col: str,
    trait_col: str,
    response_col: str,
    replicate_col: str,
    min_species: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    stats: Dict[str, int] = {
        "total_replicates": int(frame[replicate_col].nunique()),
        "kept": 0,
    }
    keep_frames = []
    for rep_id, sub in frame.groupby(replicate_col):
        # Drop rows lacking either trait or response – they cannot contribute to the fit.
        filtered = sub.dropna(subset=[trait_col, response_col]).copy()
        n_species = filtered[species_col].nunique()
        if n_species < min_species:
            _count_increment(stats, "dropped_insufficient_species")
            continue
        trait_levels = filtered[trait_col].nunique()
        if trait_levels <= 1:
            _count_increment(stats, "dropped_trait_constant")
            continue
        response_levels = filtered[response_col].nunique()
        if response_levels <= 1:
            key = "dropped_presence_constant" if mode == "presence" else "dropped_copy_constant"
            _count_increment(stats, key)
            continue
        filtered[replicate_col] = rep_id
        keep_frames.append(filtered)
        stats["kept"] += 1

    if not keep_frames:
        return pd.DataFrame(columns=frame.columns), stats

    kept = pd.concat(keep_frames, ignore_index=True)
    return kept, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--summary-json", required=True, type=Path)
    parser.add_argument("--mode", choices=("presence", "copy"), required=True)
    parser.add_argument("--species-column", default="species")
    parser.add_argument("--trait-column", default="trait")
    parser.add_argument("--presence-column", default="gene_presence")
    parser.add_argument("--copy-column", default="copy_number")
    parser.add_argument("--replicate-column", default="replicate_id")
    parser.add_argument("--min-species", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    response_col = args.presence_column if args.mode == "presence" else args.copy_column
    filtered, stats = filter_replicates(
        df,
        mode=args.mode,
        species_col=args.species_column,
        trait_col=args.trait_column,
        response_col=response_col,
        replicate_col=args.replicate_column,
        min_species=args.min_species,
    )

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(args.output_csv, index=False)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(stats, indent=2))
    print(
        f"[filter_degenerate] mode={args.mode} kept {stats.get('kept', 0)} of {stats.get('total_replicates', 0)} replicates",
    )
    for key, value in stats.items():
        if key in {"kept", "total_replicates"}:
            continue
        print(f"  - {key}: {value}")


if __name__ == "__main__":
    main()
