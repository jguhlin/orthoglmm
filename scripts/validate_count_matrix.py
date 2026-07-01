"""Validate a gene-family-by-species count matrix against species_list and phenotype files.

This is a lightweight sanity checker for matrix mode. It verifies that:
- the matrix has at least one family and one species column;
- species columns align (or can be aligned) to the species list;
- counts are finite and non-negative;
- optional phenotype tables cover the same species IDs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


_COUNT_CHUNK_INVALID = "invalid"
_COUNT_CHUNK_NEGATIVE = "negative"
_COUNT_CHUNK_OK = "ok"


@dataclass(frozen=True)
class _CountMatrixHeader:
    id_col: str
    species_cols: list[str]


@dataclass(frozen=True)
class CountMatrixValidationRequest:
    count_matrix: str
    species_list_file: str
    phenotype_file: str | None = None
    phenotype_species_col: str = "Species"
    sep: str | None = None


def _load_species_list(path: str) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_count_matrix_header(count_matrix: str, sep: str | None) -> _CountMatrixHeader | None:
    header = pd.read_csv(count_matrix, sep=sep, engine="python", nrows=0)
    if header.shape[1] < 2:
        print("ERROR: count matrix must have at least 2 columns (ID + one species)")
        return None
    return _CountMatrixHeader(
        id_col=str(header.columns[0]),
        species_cols=[str(column) for column in header.columns[1:]],
    )


def _print_species_alignment(species_list: list[str], species_cols: list[str]) -> None:
    present = set(species_cols)
    missing = [sp for sp in species_list if sp not in present]
    extra = [column for column in species_cols if column not in species_list]

    print(f"Species in species_list: {len(species_list)}")
    print(f"Species missing from matrix: {len(missing)}")
    if missing:
        print("  Missing (first 10):", ", ".join(missing[:10]))
    print(f"Extra species columns not in species_list: {len(extra)}")
    if extra:
        print("  Extra (first 10):", ", ".join(extra[:10]))


def _validate_count_values(
    count_matrix: str, sep: str | None, species_cols: list[str]
) -> bool | None:
    saw_negative = False
    for chunk in pd.read_csv(count_matrix, sep=sep, engine="python", chunksize=20000):
        status = _count_chunk_status(chunk, species_cols)
        if status == _COUNT_CHUNK_INVALID:
            return None
        if status == _COUNT_CHUNK_NEGATIVE:
            saw_negative = True
    return saw_negative


def _count_chunk_status(chunk: pd.DataFrame, species_cols: list[str]) -> str:
    try:
        counts = chunk[species_cols].to_numpy(dtype=float)
    except ValueError:
        print("ERROR: count matrix contains non-numeric count values")
        return _COUNT_CHUNK_INVALID
    if not np.isfinite(counts).all():
        print("ERROR: count matrix contains NaN or infinite values")
        return _COUNT_CHUNK_INVALID
    if (counts < 0).any():
        return _COUNT_CHUNK_NEGATIVE
    return _COUNT_CHUNK_OK


def _print_phenotype_species_check(
    phenotype_file: str, phenotype_species_col: str, species_list: list[str]
) -> None:
    ph = pd.read_csv(phenotype_file, sep=None, engine="python")
    if phenotype_species_col not in ph.columns:
        print(
            f"WARNING: phenotype file missing '{phenotype_species_col}' column; skipping phenotype cross-check"
        )
        return

    ph_species = set(ph[phenotype_species_col].astype(str))
    missing_in_pheno = [sp for sp in species_list if sp not in ph_species]
    print(f"Species missing from phenotype table: {len(missing_in_pheno)}")
    if missing_in_pheno:
        print("  Missing (first 10):", ", ".join(missing_in_pheno[:10]))


def validate_count_matrix(request: CountMatrixValidationRequest) -> int:
    species_list = _load_species_list(request.species_list_file)
    if not species_list:
        print("ERROR: species_list is empty")
        return 1

    header = _read_count_matrix_header(request.count_matrix, request.sep)
    if header is None:
        return 1

    print(f"ID column: {header.id_col}")
    print(f"Species columns in matrix: {len(header.species_cols)}")
    _print_species_alignment(species_list, header.species_cols)

    saw_negative = _validate_count_values(
        request.count_matrix, request.sep, header.species_cols
    )
    if saw_negative is None:
        return 1
    if saw_negative:
        print("WARNING: count matrix contains negative values")

    if request.phenotype_file:
        _print_phenotype_species_check(
            request.phenotype_file, request.phenotype_species_col, species_list
        )

    print("Validation complete.")
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Validate a count matrix against species_list and phenotype tables"
    )
    p.add_argument(
        "--count-matrix",
        required=True,
        help="Gene-family-by-species count table (first column IDs, others species)",
    )
    p.add_argument("--species-list", required=True, help="Species list text file")
    p.add_argument(
        "--phenotype-file",
        default=None,
        help="Optional phenotype CSV/TSV with a species column",
    )
    p.add_argument(
        "--phenotype-species-col",
        default="Species",
        help="Species column name in phenotype file",
    )
    p.add_argument(
        "--sep",
        default=None,
        help="Field separator for the count matrix (default: auto-detect)",
    )
    args = p.parse_args(argv)

    rc = validate_count_matrix(
        CountMatrixValidationRequest(
            count_matrix=args.count_matrix,
            species_list_file=args.species_list,
            phenotype_file=args.phenotype_file,
            phenotype_species_col=args.phenotype_species_col,
            sep=args.sep,
        )
    )
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
