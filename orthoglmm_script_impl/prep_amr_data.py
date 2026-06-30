#!/usr/bin/env python3
"""Prep AMR benchmark data for OrthoGLMM.

This converts a Roary gene_presence_absence matrix, phenotype table, and
core-genome phylogeny into the inputs our pipeline expects:

* Pruned species tree and correlation matrix
* Species list file (aligned to the matrix)
* Phenotype CSV with ``Species`` column
* Dummy gene trees (star polytomies) for accessory genes that pass MAF filters
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
import dendropy

# Ensure we can import the repo-level helper without installing the package
REPO_ROOT = Path(__file__).resolve().parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from create_phylo_relatedness_matrix import create_relatedness_matrix  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert pyseer AMR inputs into OrthoGLMM-ready artifacts."
    )
    parser.add_argument(
        "--gene-matrix",
        required=True,
        help="Path to gene_presence_absence.Rtab (Roary/Panaroo matrix).",
    )
    parser.add_argument(
        "--phenotype-file",
        required=True,
        help="Tab-delimited phenotype file (first column = sample IDs).",
    )
    parser.add_argument(
        "--species-tree",
        required=True,
        help="Core-genome phylogeny in Newick format (matching isolate IDs).",
    )
    parser.add_argument(
        "--sample-column",
        default="samples",
        help="Column in phenotype file containing sample IDs.",
    )
    parser.add_argument(
        "--phenotype-columns",
        nargs="+",
        default=["penicillin"],
        help="Phenotype columns to retain in the output CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/amr_massachusetts",
        help="Destination directory for the prepared dataset.",
    )
    parser.add_argument(
        "--min-carriers",
        type=int,
        default=6,
        help="Minimum isolates carrying a gene to keep it (absolute count).",
    )
    parser.add_argument(
        "--max-carriers",
        type=int,
        default=0,
        help="Maximum isolates carrying a gene. 0 disables the absolute cap.",
    )
    parser.add_argument(
        "--min-frequency",
        type=float,
        default=0.01,
        help="Lower bound on carrier frequency (fraction of retained isolates).",
    )
    parser.add_argument(
        "--max-frequency",
        type=float,
        default=0.99,
        help="Upper bound on carrier frequency.",
    )
    parser.add_argument(
        "--branch-length",
        type=float,
        default=1.0,
        help="Branch length to assign in dummy star gene trees.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow clearing the output directory if it already exists.",
    )
    return parser.parse_args()


def sanitize_id(name: str, seen: dict[str, int]) -> str:
    token = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip())
    token = re.sub(r"_+", "_", token).strip("_") or "OG"
    count = seen[token]
    seen[token] += 1
    return f"{token}_{count}" if count else token


def load_common_samples(
    tree_path: Path,
    phenotype_df: pd.DataFrame,
    sample_col: str,
    header_samples: list[str],
) -> tuple[dendropy.Tree, list[str]]:
    tree = dendropy.Tree.get(
        path=str(tree_path), schema="newick", preserve_underscores=True
    )
    pheno_samples = set(phenotype_df[sample_col].astype(str))
    tree_samples = {leaf.taxon.label for leaf in tree.leaf_node_iter()}
    matrix_samples = set(header_samples)
    common = tree_samples & matrix_samples & pheno_samples
    if len(common) < 10:
        raise ValueError(
            f"Only {len(common)} shared isolates across tree/matrix/phenotype."
        )
    to_prune = [
        leaf.taxon for leaf in tree.leaf_node_iter() if leaf.taxon.label not in common
    ]
    if to_prune:
        tree.prune_taxa(to_prune)
    # Recompute order after pruning
    ordered = [leaf.taxon.label for leaf in tree.leaf_node_iter()]
    return tree, ordered


def write_dummy_tree(carriers: list[str], branch_length: float, dest: Path) -> None:
    if len(carriers) < 2:
        return
    bl = branch_length
    leaves = ",".join(f"{sp}:{bl:.6f}" for sp in carriers)
    dest.write_text(f"({leaves});\n", encoding="utf-8")


def _prepare_output_dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    out_dir = Path(args.output_dir)
    trees_dir = out_dir / "gene_trees"
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trees_dir.mkdir(parents=True, exist_ok=True)
    return out_dir, trees_dir


def _load_phenotypes(args: argparse.Namespace) -> pd.DataFrame:
    phenotype_df = pd.read_csv(args.phenotype_file, sep="\t", engine="python")
    if args.sample_column not in phenotype_df.columns:
        raise ValueError(
            f"Sample column '{args.sample_column}' missing in phenotype file"
        )
    for col in args.phenotype_columns:
        if col not in phenotype_df.columns:
            raise ValueError(f"Phenotype column '{col}' missing in phenotype file")
    return phenotype_df


def _matrix_samples(gene_matrix: str) -> list[str]:
    with open(gene_matrix, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
    return header[1:]


def _write_pruned_tree_and_covariance(
    args: argparse.Namespace,
    out_dir: Path,
    phenotype_df: pd.DataFrame,
    matrix_samples: list[str],
) -> list[str]:
    tree, _shared_samples = load_common_samples(
        Path(args.species_tree), phenotype_df, args.sample_column, matrix_samples
    )
    pruned_tree_path = out_dir / "core_genome_aln_pruned.tree"
    tree.write(path=str(pruned_tree_path), schema="newick", suppress_rooting=True)

    cov_path = out_dir / "covariance_matrix_new_regularized.txt"
    species_list_path = out_dir / "species_names.txt"
    create_relatedness_matrix(
        str(pruned_tree_path), str(cov_path), str(species_list_path)
    )
    return Path(species_list_path).read_text().strip().splitlines()


def _write_phenotypes(
    args: argparse.Namespace,
    out_dir: Path,
    phenotype_df: pd.DataFrame,
    species_order: list[str],
) -> Path:
    pheno_out = phenotype_df[
        phenotype_df[args.sample_column].isin(species_order)
    ].copy()
    pheno_out = pheno_out.rename(columns={args.sample_column: "Species"})
    pheno_out = pheno_out.set_index("Species").reindex(species_order).reset_index()
    pheno_csv = out_dir / "phenotypes.csv"
    pheno_out.to_csv(pheno_csv, index=False)
    return pheno_csv


def _frequency_bounds(args: argparse.Namespace) -> tuple[int, float, float, float]:
    min_car = args.min_carriers
    max_car = args.max_carriers if args.max_carriers > 0 else math.inf
    min_freq = max(0.0, min(args.min_frequency, 1.0))
    max_freq = min(1.0, max(args.max_frequency, 0.0))
    return min_car, max_car, min_freq, max_freq


def _carrier_species(
    values: list[str], order_indices: list[int], species_order: list[str]
) -> list[str]:
    carriers = []
    for idx, species in zip(order_indices, species_order):
        try:
            val = int(float(values[idx]))
        except (ValueError, IndexError):
            val = 0
        if val > 0:
            carriers.append(species)
    return carriers


def _passes_gene_filters(
    carrier_count: int,
    n_species: int,
    *,
    min_car: int,
    max_car: float,
    min_freq: float,
    max_freq: float,
) -> tuple[bool, float]:
    freq = carrier_count / n_species
    keep = min_car <= carrier_count <= max_car and min_freq <= freq <= max_freq
    return keep, freq


def _write_gene_manifest(
    args: argparse.Namespace,
    out_dir: Path,
    trees_dir: Path,
    matrix_samples: list[str],
    species_order: list[str],
) -> tuple[int, int, float, float, float]:
    header_index = {name: idx for idx, name in enumerate(matrix_samples)}
    order_indices = [header_index[name] for name in species_order]
    min_car, max_car, min_freq, max_freq = _frequency_bounds(args)
    manifest_rows: list[dict[str, float | str | int]] = []
    seen_ids: defaultdict[str, int] = defaultdict(int)
    kept = 0

    with open(args.gene_matrix, "r", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)  # header consumed earlier
        for row in reader:
            if not row:
                continue
            gene_name = row[0]
            carriers = _carrier_species(row[1:], order_indices, species_order)
            carrier_count = len(carriers)
            keep, freq = _passes_gene_filters(
                carrier_count,
                len(species_order),
                min_car=min_car,
                max_car=max_car,
                min_freq=min_freq,
                max_freq=max_freq,
            )
            if not keep:
                continue
            og_id = sanitize_id(gene_name, seen_ids)
            tree_path = trees_dir / f"{og_id}_tree.txt"
            write_dummy_tree(carriers, args.branch_length, tree_path)
            manifest_rows.append(
                {
                    "orthogroup_id": og_id,
                    "original_gene": gene_name,
                    "carriers": carrier_count,
                    "frequency": freq,
                }
            )
            kept += 1

    manifest_path = out_dir / "gene_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
    return kept, min_car, max_car, min_freq, max_freq


def _relative_to_repo(path: Path) -> Path:
    try:
        return path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return path


def _write_prep_meta(
    args: argparse.Namespace,
    out_dir: Path,
    pheno_csv: Path,
    species_order: list[str],
    kept: int,
    min_car: int,
    max_car: float,
    min_freq: float,
    max_freq: float,
) -> None:
    meta = {
        "n_species": len(species_order),
        "n_gene_trees": kept,
        "min_carriers": min_car,
        "max_carriers": None if math.isinf(max_car) else max_car,
        "min_frequency": min_freq,
        "max_frequency": max_freq,
        "phenotype_columns": args.phenotype_columns,
        "phenotype_file": str(_relative_to_repo(pheno_csv)),
    }
    (out_dir / "prep_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    out_dir, trees_dir = _prepare_output_dirs(args)
    phenotype_df = _load_phenotypes(args)
    matrix_samples = _matrix_samples(args.gene_matrix)
    species_order = _write_pruned_tree_and_covariance(
        args, out_dir, phenotype_df, matrix_samples
    )
    pheno_csv = _write_phenotypes(args, out_dir, phenotype_df, species_order)
    kept, min_car, max_car, min_freq, max_freq = _write_gene_manifest(
        args, out_dir, trees_dir, matrix_samples, species_order
    )
    _write_prep_meta(
        args,
        out_dir,
        pheno_csv,
        species_order,
        kept,
        min_car,
        max_car,
        min_freq,
        max_freq,
    )
    print("--- AMR prep complete ---")
    print(f"Species retained: {len(species_order)}")
    print(f"Gene trees written: {kept}")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
