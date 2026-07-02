# Deterministic Workflow

The deterministic path processes one phenotype at a time via four steps:

1. **Prepare (`scripts/prepare_data.py`)** – aligns phenotypes, BUSCO, covariates, bridge weights, and phylogenetic covariance into `prep.npz` + `prep_meta.json`.
2. **Solve (`scripts/run_ridge_solver.py` or `pixi run solver`)** – iterates over OG trees **or** rows of a gene-by-species count matrix and solves the deterministic GLMM/score model per test mode (presence vs. copy-number) producing `genome_wide_stats.*`.
3. **Calibrate (`scripts/calibrate.py`)** - preferred current path: rerun the deterministic solver under empirical null inputs with `--calibration-backend solver_permutation`, then fit mode-aware calibrators against null solver statistics.
4. **Verify (`pixi run orthoglmm-filter-verify`)** – computes specificity/dosage metrics plus QC scores, then optional summaries via `scripts/summarize_candidates.py`.

## Prepare data (`scripts/prepare_data.py`)
- `--busco-column` ingests BUSCO percentages, scales & z-scores them (see [Inputs](../inputs.md)).
- `--bridge-scale` / `--bridge-r2-disable` derive `bridge_weights` for the solver when \(n_{\text{eff}}\) is low.
- `--covariate-columns` accepts comma-separated names; each is standardized and stored under `covariates`.
- `--pc-covariates` (if provided) tuck into `prep.npz` and are auto-used when \(n_{\text{eff}} < \text{threshold}\).

## Solve (`scripts/run_ridge_solver.py` / `pixi run solver`)
Important knobs:
- `--output-dir` writes the standard result bundle for a run or chunk:
  `genome_wide_stats.*`, `solver_meta.json`, `solver_summary.json`, and
  provenance.
- `--ridge-lambda` tunes the L2 penalty (default 0.25) inside the Newton-CG solver.
- `--rho-blend` blends the phylogenetic covariance: \(\Sigma' = (1-\rho)\Sigma + \rho I\).
- `--auto-rho` finds the minimum ρ achieving target n_eff via binary search (recommended; overrides `--rho-blend`). The chosen ρ is stored in `solver_meta.json`.
- `--neff-threshold` triggers PCA fallback when the fitted \(n_{\text{eff}}\) dips below the threshold.
- `--out-format parquet|csv|both` writes Parquet shards for direct Polars loading. Merge shards later with `pixi run orthoglmm-merge-parquet --source-column shard`.
- Metadata JSON logs `ridge_lambda`, `rho_blend`, and tree counts for reproducibility.

Two input modes:
- **Tree mode (default):** use `--gene-tree-glob` or `--gene-tree-list` and supply per-orthogroup gene trees. Presence/copy-number predictors are derived from tip labels; reconciliation-based duplication/loss and node-level tests remain available downstream.
- **Matrix mode (no trees):** use `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`. Presence is `count>0`, copy number is the raw count per family. This is compatible with calibration and verification, but does not support node tests or reconciliation-based duplication/loss models.

Observed scan chunking is scheduler-native: run the same solver command with
unique `--output-dir` values plus `--chunk-index` and `--n-chunks`. SLURM can
use `--chunk-index "$SLURM_ARRAY_TASK_ID"`; Nextflow can set `--output-dir` to
the process work/publish directory. Each shard writes `solver_summary.json`
with total, assigned, tested, result row counts, wall time, and process
max-RSS. See [Run On SLURM](../tutorials/slurm.md) and
[Run With Nextflow](../tutorials/nextflow.md) for complete scheduler examples.

## Calibrate (`scripts/calibrate.py`)
- Preferred current backend: explicitly pass `--calibration-backend solver_permutation`.
- Always pass the backend explicitly because the CLI default remains legacy `parametric` for compatibility.
- Target draws: `--solver-null-ogs` / `--solver-null-perms` control the number of null solver reruns rather than raw phenotype-value draws.
- Highly structured binary traits should include `--species-tree` and normally leave `--solver-null-scheme auto --solver-null-binning auto`. With the tree present, auto resolves to `fixed_trait_clade` plus `hybrid`: it keeps the phenotype fixed, clade-shuffles orthogroup response vectors, calibrates presence/absence with matched representative bins, and calibrates copy-number with a global null pool.
- Final high-structure production runs should target 10,000 nulls per populated presence bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`. Smaller smoke tests are acceptable, but `lambda90` can saturate at the empirical p-value floor.
- Chunking: for large jobs, first write null shards with `--solver-null-task fit`. The scheduler-agnostic primitive is packed local execution, for example `--solver-null-n-chunks 64 --solver-null-chunk-indices 0-63 --solver-null-workers 8 --solver-null-output-dir null_chunks --resume`, which writes deterministic `chunk{index}.parquet` shards plus metadata. Then run `--solver-null-task apply --solver-null-input 'null_chunks/chunk*.parquet'` to emit the calibrated CSV/JSON outputs.
- SLURM arrays, Nextflow, and Snakemake should wrap the same chunked CLI calls. They are orchestration layers, not separate calibration engines.
- Current status: `--calibration-backend parametric` is still available for diagnostics, but it should not be treated as final calibrated inference. `solver_permutation` with hybrid mode-aware pooling is the production backend.
- Output JSON stores `modes.presence_absence` and `modes.copy_number` plus legacy `presence` / `copynumber` aliases. Production calibration is consumed directly by `scripts/calibrate.py`, the one-command pipeline, and Nextflow filter/verify runs.
- Use `--null-mode mix --null-mix pagel,iid` for diagnostic experiments only; production calibration should target null solver statistics.
- The old `orthoglmm-calibrate` null-suite builder has been removed. Use `scripts/calibrate.py --calibration-backend solver_permutation` for production calibration.

All three deterministic production scripts write `*_provenance.json`. If the source tree is dirty, they warn and snapshot the diff next to the provenance file rather than failing the run.

## Verify & summarize
- `pixi run orthoglmm-filter-verify` consumes the calibrated CSV, species tree, and optional branch whitelist.
- `scripts/summarize_candidates.py` formats reports/plots per orthogroup.

The repository `main.nf` still provides a compatibility `filter_verify` mode.
For current production chunking, use the CLI process pattern in
[Run With Nextflow](../tutorials/nextflow.md).
