# Deprecations

This page tracks legacy surfaces that remain importable for compatibility but are no longer recommended for production analyses.

## Removed CLI Surfaces

| Surface | Status | Replacement |
| --- | --- | --- |
| `orthoglmm-pipeline` console script and `python -m orthoglmm.pipeline` | Removed as runnable workflows. The module now emits a retirement message when executed. | `pixi run pipeline`, or explicitly run `scripts/prepare_data.py -> scripts/run_ridge_solver.py -> scripts/calibrate.py -> pixi run orthoglmm-filter-verify`. |
| `orthoglmm.cli` | Removed compatibility shim. | Deterministic workflow through `pixi run pipeline` or `pixi run orthoglmm pipeline`. |
| `orthoglmm-calibrate` / `orthoglmm.cli_calibrate` | Removed legacy `NULL_*.json` calibrator builder. | `scripts/calibrate.py --calibration-backend solver_permutation`. |

## Low-Coverage Legacy Modules

These modules are not deletion candidates yet, but should not gain new feature work:

- `orthoglmm/pipeline.py`: retired compatibility shim; do not add new behavior here.
- `orthoglmm/pipeline_models.py` and `orthoglmm/pipeline_nodes.py`: removed with the retired NumPyro/SVI workflow. Use `orthoglmm/node_scan.py` for supported internal-node scans.
- `orthoglmm/tools.py`: broad multi-tool CLI; prefer focused modules or scripts for new commands.
- Standalone runner scripts under `scripts/` that are not part of the deterministic DAG.

When touching these areas, either add focused tests around the behavior being preserved or migrate the behavior into a smaller, covered module.
