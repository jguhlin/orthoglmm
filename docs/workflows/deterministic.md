# Deterministic Workflow (OrthoGLMM-Laplace)

The deterministic path processes one phenotype at a time via four steps:

1. **Prepare (`scripts/prepare_data.py`)** – aligns phenotypes, BUSCO, covariates, bridge weights, and phylogenetic covariance into `prep.npz` + `prep_meta.json`.
2. **Solve (`scripts/run_ridge_solver.py` or `orthoglmm-laplace`)** – iterates over OG trees **or** rows of a gene-by-species count matrix and solves the ridge GLMM per test mode (presence vs. copy-number) producing `genome_wide_stats.*`.
3. **Calibrate (`scripts/calibrate.py`)** – preferred current path: rerun the deterministic solver under matched null inputs with `--calibration-backend solver_permutation`, then fit per-mode calibrators against pooled null solver statistics.
4. **Verify (`orthoglmm-filter-verify`)** – computes specificity/dosage metrics plus QC scores, then optional summaries via `scripts/summarize_candidates.py`.

## Prepare data (`scripts/prepare_data.py`)
- `--busco-column` ingests BUSCO percentages, scales & z-scores them (see [Inputs](../inputs.md)).
- `--bridge-scale` / `--bridge-r2-disable` derive `bridge_weights` for the solver when \(n_{\text{eff}}\) is low.
- `--covariate-columns` accepts comma-separated names; each is standardized and stored under `covariates`.
- `--pc-covariates` (if provided) tuck into `prep.npz` and are auto-used when \(n_{\text{eff}} < \text{threshold}\).

## Solve (`scripts/run_ridge_solver.py` / `orthoglmm-laplace`)
Important knobs:
- `--ridge-lambda` tunes the L2 penalty (default 0.25) inside the Newton-CG solver.
- `--rho-blend` blends the phylogenetic covariance: \(\Sigma' = (1-\rho)\Sigma + \rho I\).
- `--auto-rho` finds the minimum ρ achieving target n_eff via binary search (recommended; overrides `--rho-blend`). The chosen ρ is stored in `solver_meta.json`.
- `--neff-threshold` triggers PCA fallback when the fitted \(n_{\text{eff}}\) dips below the threshold.
- `--out-format parquet|csv|both` writes Parquet shards for direct Polars loading. Merge shards later with `orthoglmm-merge-parquet --source-column shard`.
- Metadata JSON logs `ridge_lambda`, `rho_blend`, and tree counts for reproducibility.

Two input modes:
- **Tree mode (default):** use `--gene-tree-glob` or `--gene-tree-list` and supply per-orthogroup gene trees. Presence/copy-number predictors are derived from tip labels; reconciliation-based duplication/loss and node-level tests remain available downstream.
- **Matrix mode (no trees):** use `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`. Presence is `count>0`, copy number is the raw count per family. This is compatible with calibration and verification, but does not support node tests or reconciliation-based duplication/loss models.

## Calibrate (`scripts/calibrate.py`)
- Preferred current backend: explicitly pass `--calibration-backend solver_permutation`.
- Always pass the backend explicitly because the CLI default remains legacy `parametric` for compatibility.
- Target draws: `--solver-null-ogs` / `--solver-null-perms` control the number of null solver reruns rather than raw phenotype-value draws.
- Highly structured binary traits should use `--solver-null-scheme fixed_trait_clade --solver-null-binning matched`. This keeps the phenotype fixed and clade-shuffles orthogroup predictors, which is the validated scheme for singular phylogenetic transitions.
- Final high-structure production runs should target 10,000 nulls per populated bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`. Smaller smoke tests are acceptable, but `lambda90` can saturate at the empirical p-value floor.
- Chunking: for large jobs, run `--solver-null-task fit` across a SLURM array with `--solver-null-n-chunks` / `--solver-null-chunk-index`, then run `--solver-null-task apply --solver-null-input 'null_*.parquet'` (or `.csv`) to emit the calibrated CSV/JSON outputs.
- Current status: `--calibration-backend parametric` is still available for diagnostics, but it should not be treated as final calibrated inference. `solver_permutation` with matched per-mode bins is the production backend.
- Output JSON stores `modes.presence_absence` and `modes.copy_number` plus legacy `presence` / `copynumber` aliases. After reviewing QQ plots, copy the JSON to the repo root as `calibrator_zbeta.json` so `run_orthogroups.sh`, Nextflow, and `orthoglmm/concat_results.py` automatically pass `--calibration-file calibrator_zbeta.json`.
- Use `--null-mode mix --null-mix pagel,iid` for diagnostic experiments only; production calibration should target null solver statistics.
- `orthoglmm-calibrate` is currently the legacy null-suite builder. Use it only when you already have `NULL_*.json` files and want to build a standalone isotonic calibrator JSON.

All three deterministic production scripts write `*_provenance.json`. If the source tree is dirty, they warn and snapshot the diff next to the provenance file rather than failing the run.

## Verify & summarize
- `orthoglmm-filter-verify` consumes the calibrated CSV, species tree, and optional branch whitelist.
- `scripts/summarize_candidates.py` formats reports/plots per orthogroup.

Nextflow’s `filter_verify` mode orchestrates the same commands via `pixi run`. See [Nextflow integration](nextflow.md) for queue/cluster hints.
