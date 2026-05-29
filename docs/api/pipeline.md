# Pipeline API

`orthoglmm.pipeline` is a retired compatibility module. It is no longer a runnable API for Bayesian/SVI candidate analyses.

Calling `run_pipeline()` or `python -m orthoglmm.pipeline` raises a migration error. Use `pixi run pipeline` for the supported production DAG, or call the focused modules directly.

## Submodules
- `pipeline_io.py`: parsing CSVs, scaling covariates/BUSCO, packaging arrays.
- `predictors.py`: gene-tree predictor generation and reconciliation-derived duplication/loss vectors.
- `pipeline_models.py`: NumPyro models and the `run_svi` helper.
- `pipeline_nodes.py`: node-test utilities, permutation logic.
- `pipeline.py`: retired shim that re-exports selected helpers for old imports.

!!! note
    Full API docs (function-by-function reference) will be added after we stabilize type hints and public interfaces.
