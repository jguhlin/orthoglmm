# CLI Reference

All commands are installed once you run `pixi install`. Use `--help` for the authoritative flag list; this page summarizes the most common switches.
For full command examples, see [Examples](examples.md).

Preferred deterministic discovery path:
`scripts/prepare_data.py -> scripts/run_ridge_solver.py -> scripts/calibrate.py --calibration-backend solver_permutation -> orthoglmm-filter-verify`

## `pixi run pipeline` / `scripts/run_pipeline.py` (one-command pipeline)

Runs all steps (prepare → solve → calibrate → QQ) for one or more phenotypes with recommended defaults.

| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic covariance matrix. |
| `--phenotype-file` | Trait CSV/TSV. |
| `--phenotype-columns` | One or more phenotype column names (space-separated). |
| `--gene-tree-glob` / `--gene-tree-list` / `--count-matrix` | Gene data source (pick one). |
| `--outdir` | Output directory (default: `runs/`). |
| `--covariate-columns` | Extra covariates from phenotype file. |
| `--busco-column` | BUSCO completeness column. |
| `--species-tree` | Species tree (Newick) for clade-block calibration. |
| `--ridge-lambda` | L2 penalty (default: 0.05). |
| `--solver-null-ogs` | OGs for null pool (default: 400). |
| `--solver-null-perms` | Permutations per OG (default: 200). |
| `--solver-null-scheme` | Null scheme. For highly structured binary traits, use `fixed_trait_clade`; other options include `phylo_matched`, `iid`, `clade`, `liability`, and `rank_match`. |
| `--solver-null-binning` | `matched` by default in the one-command pipeline. |
| `--top-n` | Top candidates to report (default: 2000). |
| `--seed` | Random seed (default: 42). |

Auto-rho and solver-permutation calibration are enabled by default.

## `scripts/prepare_data.py`
| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic covariance matrix. |
| `--phenotype-file` / `--phenotype-column` | Trait CSV + column name. |
| `--covariate-columns` | Comma-separated covariates (standardized). |
| `--busco-column` | BUSCO completeness in percent (0–100). |
| `--bridge-scale`, `--bridge-r2-disable` | Tuning for bridge weighting fallback. |
| `--pc-covariates` | Optional PCA covariates for low-\(n_{eff}\) fallback. |

## `orthoglmm-laplace` / `scripts/run_ridge_solver.py`
Key options:
- Shared: `--prep-npz`, `--ridge-lambda`, `--rho-blend`, `--auto-rho`, `--neff-threshold`, `--out-format`.
- `--auto-rho`: auto-tune rho_blend to achieve target n_eff (recommended; ignores `--rho-blend`).
- Tree mode: `--gene-tree-glob` or `--gene-tree-list`.
- Matrix mode (no trees): `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`.
- Checkpointing: `--checkpoint-every` writes to `checkpoints/<out_stem>.checkpoint.csv` by default; use `--checkpoint-path` to override. `--resume` can still read the older sibling `<out>.checkpoint.csv` path with a warning.

## `scripts/calibrate.py`
| Flag | Purpose |
| --- | --- |
| `--genome-wide` | Solver CSV/Parquet. |
| `--prep-npz` | Same prep bundle used by the solver. |
| `--calibration-backend` | Calibration backend. Preferred current value is `solver_permutation`; always pass it explicitly because the CLI default remains legacy `parametric`. |
| `--n-null` | Number of Pagel-null phenotypes (default 200k). |
| `--null-batch-size` | Chunk size for streaming draws (default 10k). |
| `--null-mode` | `pagel` (default), `iid`, `clade`, or `mix`. |
| `--species-tree` | Required for `clade` nulls. |
| `--solver-null-ogs`, `--solver-null-perms`, `--solver-null-scheme` | Controls solver-statistic calibration via null reruns. Use `fixed_trait_clade` for highly structured binary traits; `phylo_matched` remains available for liability-threshold or rank-matched diagnostic runs. |
| `--solver-null-task` | `full` runs end-to-end; `fit` writes null z shards; `apply` loads precomputed null z shards and emits calibrated outputs. |
| `--solver-null-chunk-index`, `--solver-null-n-chunks` | Deterministically split null solver tasks for SLURM arrays when using `--solver-null-task fit`. |
| `--solver-null-output`, `--solver-null-input` | Null z shard output/input. Use `.parquet` when PyArrow is available or `.csv` for a dependency-light path. |
| `--solver-null-binning` | `auto`, `global`, or `matched`; matched bins calibrate OGs against representative null OGs with similar prevalence/count structure. |
| `--solver-presence-bins`, `--solver-copy-bins`, `--solver-reps-per-bin` | Controls representative OG bins for matched solver calibration. |
| `--solver-null-min-pool` | Minimum null z count required for bin-specific empirical calibration or legacy global isotonic fitting. |
| `--auto-rho` | Auto-tune rho to match solver (reads from `--solver-meta` or recomputes from prep). |
| `--solver-meta` | Path to `solver_meta.json` written by `run_ridge_solver.py` (default: `solver_meta.json`). |
| `--out-prefix` | Prefix for genome-wide/top/calibrator outputs. |
| `--skip-null-parquet` | Disable writing `_null_chunks.parquet`. |

This is the calibration entry point used by the deterministic DAG and Nextflow. The preferred current operational path is explicit `--calibration-backend solver_permutation` plus mode-matched null reruns. For large datasets, run `fit` as an array job, then run one `apply` job over the generated shards. The legacy `parametric` backend remains available for diagnostics only.

For whole-genome transitions, target about 10,000 nulls per populated matched bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`. This keeps the empirical p-value floor near \(10^{-4}\) and prevents `lambda90` from saturating at shallow null depth.

## `orthoglmm-calibrate`
Deprecated legacy helper that builds a calibrator JSON from precomputed `NULL_*.json` files. It emits a `FutureWarning` when called and should not be used for production genome-wide calibration.

| Flag | Purpose |
| --- | --- |
| `null_dir` | Directory containing null-suite JSON outputs. |
| `--out` | Output calibrator JSON path. |

## `orthoglmm-filter-verify`
Consumes calibrated stats and emits verification metrics (`specificity`, `dosage_z`, `temporal_concordance`, etc.). Accepts `--species-tree`, `--target-branches`, `--top-n`, `--output`.

## Legacy Bayesian pipeline
The `orthoglmm-pipeline` console script has been removed from package entry points. The underlying compatibility path remains available as `python -m orthoglmm.pipeline` for old candidate-level SVI workflows. Options mirror the argparse definitions in `orthoglmm/pipeline.py`: `--vi-guide-presence`, `--vi-guide-counts`, `--svi-steps`, `--run-node-tests`, `--run-canary-null`, etc. See [Bayesian workflow](workflows/bayesian.md) and [Deprecations](deprecations.md).

## `orthoglmm-merge-parquet`
Merge Parquet shards: `orthoglmm-merge-parquet runs/*/*.parquet --output merged.parquet --source-column shard`.

## Utility commands
- `orthoglmm-tools evaluate-null ...` – summarize null suite uniformity.
- `orthoglmm-tools summarize-og ...` – pretty-print per-OG JSON.
- `orthoglmm-tools build-node-calibrator ...` – pool node-level null z-scores and build isotonic calibrators.
- `orthoglmm-tools prep-tree ...` – alias/prune/graft species trees to match a species list.
- `orthoglmm-tools tree-batch-rename ...` – batch rename/prune tips across gene/species trees.
- `orthoglmm-tools tree-sweep-run ...` – run deterministic sweeps across alternative species trees.
- `orthoglmm-tools tree-sweep-summary ...` – summarize concordance across tree/covariance runs.
- `orthoglmm-tools trait-evolution ...` – fit continuous trait evolution models (BM/OU/EB/etc) via R.
- `orthoglmm-tools residualize-trait ...` – regress or SMA-residualize phenotypes against covariates.
- `orthoglmm-tools flag-sequence-targets ...` – route single-copy, alignment-safe OGs to sequence-model follow-up using terminal/path RER tests and optional stem-clade RER scans. Use the opt-in relaxed flags for near-single-copy genes with a small number of duplicated annotation artifacts.
- `pixi run bench-laplace` – micro-benchmark deterministic solver speed.
- `python -m orthoglmm.qq_plots --input ...` – generate QQ plots and λGC tables.
- `python scripts/summarize_candidates.py` – render PDF/Markdown summaries per candidate list.
