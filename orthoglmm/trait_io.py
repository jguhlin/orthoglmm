"""Trait, phenotype, and prep-bundle IO helpers for the OrthoGLMM pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from orthoglmm.count_matrix_io import ensure_finite as _ensure_finite

POSITIVE_PHENOTYPE_VALUES = {"yes", "eusocial", "1", "1.0", "true"}
NEGATIVE_PHENOTYPE_VALUES = {"no", "solitary", "0", "0.0", "false"}
MISSING_PHENOTYPE_VALUES = {"", "na", "nan", "none", "unknown"}


@dataclass(frozen=True)
class _LoadedTraitData:
    species_list: list[str]
    phylo_cov: np.ndarray
    phenotype: np.ndarray
    busco: np.ndarray | None
    covariates: np.ndarray | None
    covariate_names: list[str]

    def as_load_data_result(self, *, include_optional: bool):
        if include_optional:
            return (
                self.species_list,
                self.phylo_cov,
                self.phenotype,
                self.busco,
                self.covariates,
                self.covariate_names,
            )
        return self.species_list, self.phylo_cov, self.phenotype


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
    _validate_busco_columns(df, species_col, value_col)
    mapping = dict(zip(df[species_col].astype(str), df[value_col].astype(float)))
    arr = _aligned_busco_array(species_list, mapping)
    if normalize:
        arr = normalize_completeness_vector(arr)
    return arr


def _validate_busco_columns(df: pd.DataFrame, species_col: str, value_col: str) -> None:
    if species_col in df.columns and value_col in df.columns:
        return
    raise ValueError(f"BUSCO file missing required columns: {species_col}, {value_col}")


def _aligned_busco_array(
    species_list: list[str], mapping: dict[str, float]
) -> np.ndarray:
    return np.array([mapping.get(sp, np.nan) for sp in species_list], dtype=float)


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


def _require_prep_key(prep: dict, key: str):
    if key not in prep:
        raise ValueError(f"prep_npz is missing required key '{key}'.")
    return prep[key]


def _require_prep_values(prep: dict, keys: tuple[str, ...]) -> tuple:
    values = tuple(prep.get(key) for key in keys)
    if any(value is None for value in values):
        joined = "' or '".join(keys)
        raise ValueError(f"prep_npz is missing required keys '{joined}'.")
    return values


def _validate_phylo_cov_shape(phy: np.ndarray, n_species: int) -> None:
    if getattr(phy, "shape", None) != (n_species, n_species):
        raise ValueError(
            f"Mismatch between phylo_cov shape {phy.shape} and species_list length {n_species}."
        )


def _validate_aligned_length(
    name: str, values: np.ndarray, n_species: int, source_name: str
) -> None:
    if len(values) != n_species:
        raise ValueError(
            f"Mismatch between {name} length {len(values)} and {source_name} length {n_species}."
        )


def validate_prep_bundle(prep: dict) -> None:
    """Validate species, phenotype, and covariance alignment in a prep bundle."""

    species_list = _require_prep_key(prep, "species_list")
    phy, pheno = _require_prep_values(prep, ("phylo_cov", "phenotype"))
    n_species = len(species_list)
    _validate_phylo_cov_shape(phy, n_species)
    _validate_aligned_length("phenotype", pheno, n_species, "species_list")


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


def _resolve_case_insensitive_column(
    df: pd.DataFrame, requested: str, label: str
) -> str:
    normalized = {c.lower().strip(): c for c in df.columns}
    key = requested.lower().strip()
    if key not in normalized:
        raise ValueError(f"{label} column '{requested}' not found in phenotype file")
    return normalized[key]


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
        column = _resolve_case_insensitive_column(pheno_df, busco_column, "BUSCO")
        return align_numeric_column(pheno_df, species_list, column)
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

    _warn_if_busco_values_missing(busco_missing_mask, species_list)
    keep_mask &= finite_mask
    return busco_vec, keep_mask


def _missing_busco_species(
    busco_missing_mask: np.ndarray, species_list: list[str]
) -> list[str]:
    return [
        species_list[i]
        for i, missing in enumerate(busco_missing_mask.tolist())
        if missing
    ]


def _warn_if_busco_values_missing(
    busco_missing_mask: np.ndarray, species_list: list[str]
) -> None:
    if not busco_missing_mask.any():
        return
    missing_species = _missing_busco_species(busco_missing_mask, species_list)
    preview = ", ".join(missing_species[:10])
    suffix = "" if len(missing_species) <= 10 else ", ..."
    warnings.warn(
        f"BUSCO column has missing/non-finite values for "
        f"{len(missing_species)} / {len(species_list)} aligned species; "
        f"these species will be removed from the prepared analysis: "
        f"{preview}{suffix}",
        UserWarning,
    )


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
    mats = []
    for col in cov_cols_clean:
        cname = _resolve_case_insensitive_column(pheno_df, col, "Covariate")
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


def _load_trait_data(
    species_list_file,
    cov_matrix_file,
    phenotype_file,
    phenotype_column,
    drop_missing_phenotypes: bool = True,
    busco_file: str | None = None,
    busco_column: str | None = None,
    covariate_columns: list[str] | None = None,
) -> _LoadedTraitData:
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

    return _LoadedTraitData(
        species_list=species_list,
        phylo_cov=P_reg,
        phenotype=y_phenotype,
        busco=busco_vec,
        covariates=cov_mat,
        covariate_names=cov_names,
    )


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

    loaded = _load_trait_data(
        species_list_file,
        cov_matrix_file,
        phenotype_file,
        phenotype_column,
        drop_missing_phenotypes=drop_missing_phenotypes,
        busco_file=busco_file,
        busco_column=busco_column,
        covariate_columns=covariate_columns,
    )
    return loaded.as_load_data_result(include_optional=return_busco)


def compute_bridge_weights(
    y_trait, phylo_cov, scale: float = 5.0, r2_disable: float = 0.95
):
    """Light wrapper around solver_utils.get_bridge_weights with safe fallback."""
    y_arr = np.asarray(y_trait, float)
    try:
        from orthoglmm.solver_utils import get_bridge_weights as _gbw

        return np.asarray(
            _gbw(
                y_arr,
                np.asarray(phylo_cov, float),
                scale=scale,
                r2_disable=r2_disable,
            )
        )
    except Exception as exc:
        warnings.warn(
            "Bridge-weight computation failed; using uniform weights. "
            f"error_type={type(exc).__name__}; error={exc}",
            UserWarning,
        )
        return np.ones_like(y_arr)


def _bridge_weights_for_mode(
    loaded: _LoadedTraitData,
    *,
    bridge_mode: str,
    bridge_scale: float,
    bridge_r2_disable: float,
) -> np.ndarray:
    y = np.asarray(loaded.phenotype, float)
    if bridge_mode == "off":
        return np.ones_like(y)
    return compute_bridge_weights(
        y,
        np.asarray(loaded.phylo_cov, float),
        scale=bridge_scale,
        r2_disable=bridge_r2_disable,
    )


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

    loaded = _load_trait_data(
        species_list_file,
        cov_matrix_file,
        phenotype_file,
        phenotype_column,
        drop_missing_phenotypes=drop_missing_phenotypes,
        busco_column=busco_column,
        covariate_columns=covariate_columns,
    )
    bridge_weights = _bridge_weights_for_mode(
        loaded,
        bridge_mode=bridge_mode,
        bridge_scale=bridge_scale,
        bridge_r2_disable=bridge_r2_disable,
    )

    return {
        "species_list": loaded.species_list,
        "phylo_cov": np.asarray(loaded.phylo_cov, float),
        "phenotype": np.asarray(loaded.phenotype, float),
        "busco": None if loaded.busco is None else np.asarray(loaded.busco, float),
        "covariates": loaded.covariates,
        "covariate_names": loaded.covariate_names,
        "bridge_weights": bridge_weights,
    }
