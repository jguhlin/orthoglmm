"""Count-matrix alignment and predictor conversion helpers."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def ensure_finite(name, array) -> None:
    """Raise a ``ValueError`` if ``array`` contains NaN or infinite values."""

    arr = np.asarray(array)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains NaN or infinite values")


def count_matrix_missing_species(
    species_columns: list[str], species_list: list[str]
) -> list[str]:
    """Return species requested by species_list but absent from count-matrix columns."""

    present = set(species_columns)
    return [sp for sp in species_list if sp not in present]


def warn_if_many_missing_species(missing_species: list[str], n_species: int) -> None:
    """Warn when count-matrix alignment must fill a large fraction of species."""

    if not missing_species:
        return
    frac_missing = len(missing_species) / max(int(n_species), 1)
    msg = (
        f"{len(missing_species)} / {n_species} species from species_list "
        f"are missing in count matrix columns; filling their counts with 0."
    )
    if frac_missing > 0.3:
        warnings.warn(msg, UserWarning)


def align_count_matrix_dataframe(
    df: pd.DataFrame, species_list: list[str]
) -> tuple[list[str], np.ndarray]:
    """Align count-matrix dataframe columns to species_list, filling absent species with 0."""

    if df.shape[1] < 2:
        raise ValueError(
            "Count matrix must have at least one ID column and one species column."
        )

    id_col = df.columns[0]
    family_ids = df[id_col].astype(str).tolist()
    species_cols = list(df.columns[1:])
    missing_species = count_matrix_missing_species(species_cols, species_list)
    warn_if_many_missing_species(missing_species, len(species_list))

    counts_per_species = []
    for sp in species_list:
        if sp in df.columns:
            col = df[sp].astype(float).to_numpy()
        else:
            col = np.zeros(len(df), dtype=float)
        counts_per_species.append(col)

    counts = (
        np.column_stack(counts_per_species)
        if counts_per_species
        else np.empty((len(df), 0))
    )
    return family_ids, counts


def load_count_matrix(path: str, species_list: list[str], sep: str | None = None):
    """Load a gene-family-by-species count table and align to species_list.

    Assumptions:
    - The first column contains family/orthogroup IDs.
    - Remaining columns are species, named to match entries in species_list.
    - Counts are non-negative and finite; missing species columns are filled with 0.
    """

    df = pd.read_csv(path, sep=sep, engine="python")
    family_ids, counts = align_count_matrix_dataframe(df, species_list)
    ensure_finite("count matrix", counts)
    if np.any(counts < 0):
        warnings.warn(
            "Count matrix contains negative values; these will be passed to models as-is.",
            UserWarning,
        )

    return family_ids, counts


def matrix_to_predictors(counts_row: np.ndarray):
    """Convert a single matrix row of counts into presence and copy-number predictors."""

    row = np.asarray(counts_row, dtype=float)
    ensure_finite("count row", row)
    presence = (row > 0).astype(np.int32)
    copynumber = row.astype(np.int32)
    return presence, copynumber
