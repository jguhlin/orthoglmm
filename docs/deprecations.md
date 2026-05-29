# Deprecations

This page tracks legacy surfaces that remain importable for compatibility but are no longer recommended for production analyses.

## Removed CLI Surfaces

| Surface | Status | Replacement |
| --- | --- | --- |
| `orthoglmm-pipeline` console script | Removed from package entry points. The underlying `python -m orthoglmm.pipeline` path remains available for legacy Bayesian/SVI runs. | `pixi run pipeline`, or explicitly run `scripts/prepare_data.py -> scripts/run_ridge_solver.py -> scripts/calibrate.py -> orthoglmm-filter-verify`. |
| `orthoglmm.pipeline_cli` / `orthoglmm.cli` | Removed compatibility shims. | Deterministic workflow, or `python -m orthoglmm.pipeline` for legacy candidate-level SVI runs. |
| `orthoglmm-calibrate` / `orthoglmm.cli_calibrate` | Removed legacy `NULL_*.json` calibrator builder. | `scripts/calibrate.py --calibration-backend solver_permutation`. |

## Low-Coverage Legacy Modules

These modules are not deletion candidates yet, but should not gain new feature work:

- `orthoglmm/pipeline.py`: monolithic Bayesian/SVI candidate workflow.
- `orthoglmm/tools.py`: broad multi-tool CLI; prefer focused modules or scripts for new commands.
- Standalone runner scripts under `scripts/` that are not part of the deterministic DAG.

When touching these areas, either add focused tests around the behavior being preserved or migrate the behavior into a smaller, covered module.
