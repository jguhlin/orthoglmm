"""Backward-compatible IO facade for pipeline data helpers."""

from __future__ import annotations

from orthoglmm.count_matrix_io import (
    align_count_matrix_dataframe,
    count_matrix_missing_species,
    ensure_finite,
    load_count_matrix,
    matrix_to_predictors,
    warn_if_many_missing_species,
)
from orthoglmm.trait_io import (
    MISSING_PHENOTYPE_VALUES,
    NEGATIVE_PHENOTYPE_VALUES,
    POSITIVE_PHENOTYPE_VALUES,
    align_numeric_column,
    compute_bridge_weights,
    load_busco_vector,
    load_data,
    load_prep_bundle,
    normalize_completeness_vector,
    phenotype_to_binary_or_nan,
    prepare_trait_inputs,
    read_species_list,
    standardize_optional_vector,
    validate_prep_bundle,
)

_ensure_finite = ensure_finite

__all__ = [
    "NEGATIVE_PHENOTYPE_VALUES",
    "POSITIVE_PHENOTYPE_VALUES",
    "MISSING_PHENOTYPE_VALUES",
    "align_count_matrix_dataframe",
    "align_numeric_column",
    "compute_bridge_weights",
    "count_matrix_missing_species",
    "ensure_finite",
    "_ensure_finite",
    "load_busco_vector",
    "load_count_matrix",
    "load_data",
    "load_prep_bundle",
    "matrix_to_predictors",
    "normalize_completeness_vector",
    "phenotype_to_binary_or_nan",
    "prepare_trait_inputs",
    "read_species_list",
    "standardize_optional_vector",
    "validate_prep_bundle",
    "warn_if_many_missing_species",
]
