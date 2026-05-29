# Deprecations

This page tracks legacy surfaces that remain importable for compatibility but are no longer recommended for production analyses.

## Deprecated CLI Surfaces

| Surface | Status | Replacement |
| --- | --- | --- |
| `orthoglmm-pipeline` console script | Removed from package entry points. The underlying `python -m orthoglmm.pipeline` path remains available for legacy Bayesian/SVI runs. | `pixi run pipeline`, or explicitly run `scripts/prepare_data.py -> scripts/run_ridge_solver.py -> scripts/calibrate.py -> orthoglmm-filter-verify`. |
| `orthoglmm.pipeline_cli` / `orthoglmm.cli` | Deprecated compatibility shims; direct calls emit `FutureWarning`. | Deterministic workflow. |
| `orthoglmm-calibrate` | Deprecated for production genome-wide calibration; still useful only for old `NULL_*.json` null-suite outputs. | `scripts/calibrate.py --calibration-backend solver_permutation`. |

## Low-Coverage Legacy Modules

These modules are not deletion candidates yet, but should not gain new feature work:

- `orthoglmm/pipeline.py`: monolithic Bayesian/SVI candidate workflow.
- `orthoglmm/tools.py`: broad multi-tool CLI; prefer focused modules or scripts for new commands.
- Standalone runner scripts under `scripts/` that are not part of the deterministic DAG.

When touching these areas, either add focused tests around the behavior being preserved or migrate the behavior into a smaller, covered module.
