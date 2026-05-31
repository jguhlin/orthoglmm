"""Retired legacy Bayesian/SVI pipeline compatibility module.

The runnable candidate-level pipeline was retired in favor of the deterministic
filter/verify workflow. Reusable helpers live in smaller modules and are
re-exported here only for old imports.
"""

from __future__ import annotations

from orthoglmm.pipeline_io import (
    _ensure_finite,
    compute_bridge_weights,
    load_busco_vector,
    load_count_matrix,
    load_data,
    load_prep_bundle,
    matrix_to_predictors,
    prepare_trait_inputs,
    validate_prep_bundle,
)
from orthoglmm.predictors import (
    generate_predictors_from_tree,
    generate_reconciliation_predictors,
    get_species_for_node,
)

_RETIREMENT_MESSAGE = (
    "The legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired. "
    "Use `pixi run pipeline` or the deterministic sequence "
    "`scripts/prepare_data.py -> scripts/run_ridge_solver.py -> "
    "scripts/calibrate.py -> orthoglmm-filter-verify` for production scans."
)

__all__ = [
    "_ensure_finite",
    "build_parser",
    "compute_bridge_weights",
    "generate_predictors_from_tree",
    "generate_reconciliation_predictors",
    "get_species_for_node",
    "load_busco_vector",
    "load_count_matrix",
    "load_data",
    "load_prep_bundle",
    "main",
    "matrix_to_predictors",
    "prepare_trait_inputs",
    "run_pipeline",
    "validate_prep_bundle",
]


def retirement_message() -> str:
    """Return the migration guidance for removed pipeline entry points."""

    return _RETIREMENT_MESSAGE


def _raise_retired_runtime() -> None:
    raise RuntimeError(retirement_message())


def build_parser():
    """Raise because the legacy command-line parser has been removed."""

    _raise_retired_runtime()


def run_pipeline(args):
    """Raise because the legacy candidate-level workflow has been removed."""

    _raise_retired_runtime()


def main(argv=None):
    """Entry point retained only to emit a clear migration message."""

    raise SystemExit(retirement_message())


if __name__ == "__main__":
    main()
