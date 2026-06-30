"""IO and data-prep helpers for the OrthoGLMM pipeline.

Separated from the monolithic pipeline.py to make testing and reuse easier.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

POSITIVE_PHENOTYPE_VALUES = {"yes", "eusocial", "1", "1.0", "true"}
NEGATIVE_PHENOTYPE_VALUES = {"no", "solitary", "0", "0.0", "false"}
MISSING_PHENOTYPE_VALUES = {"", "na", "nan", "none", "unknown"}


def _ensure_finite(name, array):
    """Raise a ``ValueError`` if ``array`` contains NaN or infinite values."""
    arr = np.asarray(array)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains NaN or infinite values")


def read_species_list(species_list_file: str) -> list[str]:
    """Load species names while preserving singleton lists as one-element lists."""

    values = np.loadtxt(species_list_file, dtype=str, comments=None)
    return [str(x) for x in np.atleast_1d(values).tolist()]


def phenotype_to_binary_or_nan(value):
    """Map common binary phenotype labels to 0/1, otherwise NaN."""

    val = str(value).strip().lower()
    if val in POSITIVE_PHENOTYPE_VALUES:
        return 1
    if val in NEGATIVE_PHENOTYPE_VALUES:
        return 0
    if val in MISSING_PHENOTYPE_VALUES:
        return np.nan
    return np.nan


def normalize_completeness_vector(values) -> np.ndarray:
    """Normalize BUSCO/completeness values to the 0-1 range when given as percents."""

    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if finite.any() and np.nanmax(arr[finite]) > 1.5:
        arr = arr / 100.0
    return arr


def standardize_optional_vector(values) -> tuple[np.ndarray | None, np.ndarray]:
    """Clip and z-score a vector, returning finite rows to keep."""

    arr = np.asarray(values, dtype=float)
    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return None, np.ones(arr.shape[0], dtype=bool)
    arr = normalize_completeness_vector(arr)
    arr = np.clip(arr, 0.0, 1.0)
    mean = float(np.nanmean(arr[finite_mask]))
    std = float(np.nanstd(arr[finite_mask]))
    if std <= 1e-8:
        std = 1.0
    return (arr - mean) / std, finite_mask


def align_numeric_column(
    df: pd.DataFrame, species_list: list[str], column: str
) -> np.ndarray:
    """Return a numeric phenotype/covariate column aligned to species_list."""

    return df.set_index("Species").reindex(species_list)[column].to_numpy(dtype=float)


def load_busco_vector(
    busco_file: str,
    species_list: list[str],
    species_col: str = "Species",
    value_col: str = "Complete",
    normalize: bool = True,
):
    """Load BUSCO completeness vector aligned to a species list."""

    if not busco_file:
        return None
    df = pd.read_csv(busco_file, sep=None, engine="python")
    if species_col not in df.columns or value_col not in df.columns:
        raise ValueError(
            f"BUSCO file missing required columns: {species_col}, {value_col}"
        )
    mapping = dict(zip(df[species_col].astype(str), df[value_col].astype(float)))
    values = []
    for sp in species_list:
        values.append(mapping.get(sp, np.nan))
    arr = np.array(values, dtype=float)
    if normalize:
        arr = normalize_completeness_vector(arr)
    return arr


def _optional_empty_array_to_none(value):
    if value is not None and getattr(value, "size", None) == 0:
        return None
    return value


def _coerce_optional_float(value) -> float:
    if isinstance(value, np.ndarray):
        arr = np.asarray(value).reshape(-1)
        if not arr.size:
            return float("nan")
        value = arr[0]
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def load_prep_bundle(prep_npz_path: str | Path) -> dict:
    """Load and normalize a prepare_data NPZ bundle for downstream tools."""

    prep_npz = np.load(prep_npz_path, allow_pickle=True)
    prep = {k: prep_npz[k] for k in prep_npz.files}
    if "species_list" in prep:
        prep["species_list"] = [
            str(x) for x in np.atleast_1d(prep["species_list"]).tolist()
        ]
    for key in ("covariates", "busco", "pc_covariates", "bridge_weights"):
        if key in prep:
            prep[key] = _optional_empty_array_to_none(prep[key])
    prep["n_eff"] = _coerce_optional_float(prep.get("n_eff", np.nan))
    return prep


def validate_prep_bundle(prep: dict) -> None:
    """Validate species, phenotype, and covariance alignment in a prep bundle."""

    if "species_list" not in prep:
        raise ValueError("prep_npz is missing required key 'species_list'.")
    n_species = len(prep["species_list"])
    phy = prep.get("phylo_cov")
    pheno = prep.get("phenotype")
    if phy is None or pheno is None:
        raise ValueError(
            "prep_npz is missing required keys 'phylo_cov' or 'phenotype'."
        )
    if phy.shape[0] != n_species or phy.shape[1] != n_species:
        raise ValueError(
            f"Mismatch between phylo_cov shape {phy.shape} and species_list length {n_species}."
        )
    if len(pheno) != n_species:
        raise ValueError(
            f"Mismatch between phenotype length {len(pheno)} and species_list length {n_species}."
        )


def _load_covariance_matrix(cov_matrix_file, n_species: int) -> np.ndarray:
    P_reg = np.array(np.loadtxt(cov_matrix_file), dtype=float)
    P_reg = 0.5 * (P_reg + P_reg.T)
    _ensure_finite("covariance matrix", P_reg)
    if P_reg.shape[0] != n_species:
        raise ValueError(
            "Mismatch between species list and covariance matrix dimensions."
        )

    try:
        eigvals = np.linalg.eigvalsh(P_reg)
        if np.any(eigvals <= 0):
            warnings.warn(
                f"Covariance matrix from {cov_matrix_file} is not positive definite. "
                f"Smallest eigenvalue: {np.min(eigvals)}",
                UserWarning,
            )
    except np.linalg.LinAlgError:
        warnings.warn(
            f"Could not compute eigenvalues for covariance matrix from {cov_matrix_file}. "
            "It may be ill-conditioned.",
            UserWarning,
        )
    return P_reg


def _load_phenotype_dataframe(phenotype_file, phenotype_column) -> pd.DataFrame:
    pheno_df = pd.read_csv(phenotype_file, sep=None, engine="python")
    pheno_df.columns = pheno_df.columns.str.strip()
    if phenotype_column not in pheno_df.columns:
        raise ValueError(
            f"Phenotype column '{phenotype_column}' not found in {phenotype_file}"
        )
    pheno_df["pheno_binary"] = pheno_df[phenotype_column].apply(
        phenotype_to_binary_or_nan
    )
    return pheno_df


def _filter_missing_phenotypes(
    species_list: list[str],
    P_reg: np.ndarray,
    pheno_df: pd.DataFrame,
    *,
    drop_missing_phenotypes: bool,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    pheno_df_aligned = pheno_df.set_index("Species").reindex(species_list)
    mask = ~pheno_df_aligned["pheno_binary"].isna()
    if drop_missing_phenotypes:
        kept_idx = np.where(mask.values)[0]
        if kept_idx.size == 0:
            raise ValueError("No species with non-missing phenotype after filtering.")
        species_list = [species_list[i] for i in kept_idx]
        P_reg = P_reg[np.ix_(kept_idx, kept_idx)]
        pheno_vals = pheno_df_aligned["pheno_binary"].values[kept_idx]
    else:
        pheno_vals = pheno_df_aligned["pheno_binary"].values
    y_phenotype = np.asarray(pheno_vals, dtype=np.int32)
    _ensure_finite("phenotype vector", y_phenotype)
    return species_list, P_reg, y_phenotype


def _load_aligned_busco(
    *,
    pheno_df: pd.DataFrame,
    species_list: list[str],
    busco_file: str | None,
    busco_column: str | None,
    drop_missing_phenotypes: bool,
) -> np.ndarray | None:
    if busco_column:
        col_norm = {c.lower().strip(): c for c in pheno_df.columns}
        key = busco_column.lower().strip()
        if key not in col_norm:
            raise ValueError(
                f"BUSCO column '{busco_column}' not found in phenotype file"
            )
        return align_numeric_column(pheno_df, species_list, col_norm[key])
    if busco_file:
        busco_vec = load_busco_vector(busco_file, species_list)
        if drop_missing_phenotypes and busco_vec is not None:
            busco_vec = busco_vec[: len(species_list)]
        return busco_vec
    return None


def _standardize_busco_and_keep_mask(
    busco_vec: np.ndarray | None, species_list: list[str]
) -> tuple[np.ndarray | None, np.ndarray]:
    keep_mask = np.ones(len(species_list), dtype=bool)
    if busco_vec is None:
        return None, keep_mask

    busco_missing_mask = ~np.isfinite(np.asarray(busco_vec, dtype=float))
    busco_vec, finite_mask = standardize_optional_vector(busco_vec)
    if busco_vec is None:
        warnings.warn(
            "BUSCO column was requested, but all aligned BUSCO values are "
            "missing or non-finite; BUSCO adjustment will be disabled.",
            UserWarning,
        )
        return None, keep_mask

    if busco_missing_mask.any():
        missing_species = [
            species_list[i]
            for i, missing in enumerate(busco_missing_mask.tolist())
            if missing
        ]
        preview = ", ".join(missing_species[:10])
        suffix = "" if len(missing_species) <= 10 else ", ..."
        warnings.warn(
            f"BUSCO column has missing/non-finite values for "
            f"{len(missing_species)} / {len(species_list)} aligned species; "
            f"these species will be removed from the prepared analysis: "
            f"{preview}{suffix}",
            UserWarning,
        )
    keep_mask &= finite_mask
    return busco_vec, keep_mask


def _load_covariate_matrix(
    pheno_df: pd.DataFrame,
    species_list: list[str],
    covariate_columns: list[str] | None,
) -> tuple[np.ndarray | None, list[str]]:
    cov_mat = None
    cov_names: list[str] = []
    if not covariate_columns:
        return cov_mat, cov_names

    cov_cols_clean = [c.strip() for c in covariate_columns]
    pheno_lower = {c.lower().strip(): c for c in pheno_df.columns}
    mats = []
    for col in cov_cols_clean:
        if col.lower() not in pheno_lower:
            raise ValueError(f"Covariate column '{col}' not found in phenotype file")
        cname = pheno_lower[col.lower()]
        cov_names.append(cname)
        mats.append(align_numeric_column(pheno_df, species_list, cname))
    cov_mat = np.column_stack(mats) if mats else None
    return cov_mat, cov_names


def _apply_keep_mask(
    species_list: list[str],
    P_reg: np.ndarray,
    y_phenotype: np.ndarray,
    busco_vec: np.ndarray | None,
    cov_mat: np.ndarray | None,
    keep_mask: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    if busco_vec is None or keep_mask.all():
        return species_list, P_reg, y_phenotype, busco_vec, cov_mat
    idx = np.where(keep_mask)[0]
    species_list = [species_list[i] for i in idx]
    P_reg = P_reg[np.ix_(idx, idx)]
    y_phenotype = y_phenotype[idx]
    busco_vec = busco_vec[idx]
    if cov_mat is not None:
        cov_mat = cov_mat[idx]
    return species_list, P_reg, y_phenotype, busco_vec, cov_mat


def load_data(
    species_list_file,
    cov_matrix_file,
    phenotype_file,
    phenotype_column,
    drop_missing_phenotypes: bool = True,
    busco_file: str | None = None,
    return_busco: bool = False,
    busco_column: str | None = None,
    covariate_columns: list[str] | None = None,
):
    """Loads all the necessary data for the analysis."""

    species_list = read_species_list(species_list_file)
    n_species = len(species_list)
    P_reg = _load_covariance_matrix(cov_matrix_file, n_species)
    pheno_df = _load_phenotype_dataframe(phenotype_file, phenotype_column)
    species_list, P_reg, y_phenotype = _filter_missing_phenotypes(
        species_list,
        P_reg,
        pheno_df,
        drop_missing_phenotypes=drop_missing_phenotypes,
    )
    busco_vec = _load_aligned_busco(
        pheno_df=pheno_df,
        species_list=species_list,
        busco_file=busco_file,
        busco_column=busco_column,
        drop_missing_phenotypes=drop_missing_phenotypes,
    )
    busco_vec, keep_mask = _standardize_busco_and_keep_mask(busco_vec, species_list)
    cov_mat, cov_names = _load_covariate_matrix(
        pheno_df, species_list, covariate_columns
    )
    species_list, P_reg, y_phenotype, busco_vec, cov_mat = _apply_keep_mask(
        species_list, P_reg, y_phenotype, busco_vec, cov_mat, keep_mask
    )

    if return_busco:
        return species_list, P_reg, y_phenotype, busco_vec, cov_mat, cov_names
    return species_list, P_reg, y_phenotype


def compute_bridge_weights(
    y_trait, phylo_cov, scale: float = 5.0, r2_disable: float = 0.95
):
    """Light wrapper around solver_utils.get_bridge_weights with safe fallback."""
    try:
        from orthoglmm.solver_utils import get_bridge_weights as _gbw

        return np.asarray(
            _gbw(
                np.asarray(y_trait, float),
                np.asarray(phylo_cov, float),
                scale=scale,
                r2_disable=r2_disable,
            )
        )
    except Exception:
        return np.ones_like(np.asarray(y_trait, float))


def prepare_trait_inputs(
    species_list_file: str,
    cov_matrix_file: str,
    phenotype_file: str,
    phenotype_column: str,
    *,
    drop_missing_phenotypes: bool = True,
    busco_column: str | None = None,
    covariate_columns: list[str] | None = None,
    bridge_scale: float = 5.0,
    bridge_r2_disable: float = 0.95,
    bridge_mode: str = "dense",
):
    """Convenience wrapper to load trait data, covariates, and bridge weights."""

    species_list, P_reg, y_phenotype, busco_vec, cov_mat, cov_names = load_data(
        species_list_file,
        cov_matrix_file,
        phenotype_file,
        phenotype_column,
        drop_missing_phenotypes=drop_missing_phenotypes,
        busco_column=busco_column,
        covariate_columns=covariate_columns,
        return_busco=True,
    )

    if bridge_mode == "off":
        bridge_weights = np.ones_like(np.asarray(y_phenotype, float))
    else:
        bridge_weights = compute_bridge_weights(
            np.asarray(y_phenotype, float),
            np.asarray(P_reg, float),
            scale=bridge_scale,
            r2_disable=bridge_r2_disable,
        )

    return {
        "species_list": species_list,
        "phylo_cov": np.asarray(P_reg, float),
        "phenotype": np.asarray(y_phenotype, float),
        "busco": None if busco_vec is None else np.asarray(busco_vec, float),
        "covariates": cov_mat,
        "covariate_names": cov_names,
        "bridge_weights": bridge_weights,
    }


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
    _ensure_finite("count matrix", counts)
    if np.any(counts < 0):
        warnings.warn(
            "Count matrix contains negative values; these will be passed to models as-is.",
            UserWarning,
        )

    return family_ids, counts


def matrix_to_predictors(counts_row: np.ndarray):
    """Convert a single matrix row of counts into presence and copy-number predictors."""
    row = np.asarray(counts_row, dtype=float)
    _ensure_finite("count row", row)
    presence = (row > 0).astype(np.int32)
    copynumber = row.astype(np.int32)
    return presence, copynumber
