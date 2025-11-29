# Deterministic Workflow (OrthoGLMM-Laplace)

The deterministic path processes one phenotype at a time via four steps:

1. **Prepare (`scripts/prepare_data.py`)** – aligns phenotypes, BUSCO, covariates, bridge weights, and phylogenetic covariance into `prep.npz` + `prep_meta.json`.
2. **Solve (`scripts/run_ridge_solver.py` or `orthoglmm-laplace`)** – iterates over OG trees **or** rows of a gene-by-species count matrix and solves the ridge GLMM per test mode (presence vs. copy-number) producing `genome_wide_stats.*`.
3. **Calibrate (`orthoglmm-calibrate`)** – generates Pagel-λ null phenotypes, fits per-mode isotonic calibrators, and outputs calibrated genome-wide CSV + metadata JSON.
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
- `--neff-threshold` triggers PCA fallback when the fitted \(n_{\text{eff}}\) dips below the threshold.
- `--out-format parquet|csv|both` writes Parquet shards for direct Polars loading. Merge shards later with `orthoglmm-merge-parquet --source-column shard`.
- Metadata JSON logs `ridge_lambda`, `rho_blend`, and tree counts for reproducibility.

Two input modes:
- **Tree mode (default):** use `--gene-tree-glob` or `--gene-tree-list` and supply per-orthogroup gene trees. Presence/copy-number predictors are derived from tip labels; reconciliation-based duplication/loss and node-level tests remain available downstream.
- **Matrix mode (no trees):** use `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`. Presence is `count>0`, copy number is the raw count per family. This is compatible with calibration and verification, but does not support node tests or reconciliation-based duplication/loss models.

## Calibrate (`orthoglmm-calibrate`)
- Default draws: `--n-null 200000` using Pagel clade shuffles only (see [Nulls](../nulls-and-calibration.md)).
- Batches: `--null-batch-size 10000` keeps RAM bounded (~few hundred MB). Null z-scores stream to `_null_chunks.parquet` for auditing.
- Per-mode guard: if `n_eff < 25` or observed \(\mathrm{sd}(z) > 2\), calibration falls back to empirical mid-p counts (guard metadata + scale factor recorded per mode).
- Output JSON stores `modes.presence_absence` and `modes.copy_number` plus legacy `presence` / `copynumber` aliases. After reviewing QQ plots, copy the JSON to the repo root as `calibrator_zbeta.json` so `run_orthogroups.sh`, Nextflow, and `orthoglmm/concat_results.py` automatically pass `--calibration-file calibrator_zbeta.json`.
- Use `--null-mode mix --null-mix pagel,iid` for diagnostic runs; defaults stay with Pagel-only draws.

## Verify & summarize
- `orthoglmm-filter-verify` consumes the calibrated CSV, species tree, and optional branch whitelist.
- `scripts/summarize_candidates.py` formats reports/plots per orthogroup.

Nextflow’s `filter_verify` mode orchestrates the same commands via `pixi run`. See [Nextflow integration](nextflow.md) for queue/cluster hints.
