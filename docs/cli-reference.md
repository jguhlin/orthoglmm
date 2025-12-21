# CLI Reference

All commands are installed once you run `pixi install`. Use `--help` for the authoritative flag list; this page summarizes the most common switches.
For full command examples, see [Examples](examples.md).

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
- Shared: `--prep-npz`, `--ridge-lambda`, `--rho-blend`, `--neff-threshold`, `--out-format`.
- Tree mode: `--gene-tree-glob` or `--gene-tree-list`.
- Matrix mode (no trees): `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`.

## `orthoglmm-calibrate`
| Flag | Purpose |
| --- | --- |
| `--genome-wide` | Solver CSV/Parquet. |
| `--prep-npz` | Same prep bundle used by the solver. |
| `--n-null` | Number of Pagel-null phenotypes (default 200k). |
| `--null-batch-size` | Chunk size for streaming draws (default 10k). |
| `--null-mode` | `pagel` (default), `iid`, `clade`, or `mix`. |
| `--species-tree` | Required for `clade` nulls. |
| `--out-prefix` | Prefix for genome-wide/top/calibrator outputs. |
| `--skip-null-parquet` | Disable writing `_null_chunks.parquet`. |

## `orthoglmm-filter-verify`
Consumes calibrated stats and emits verification metrics (`specificity`, `dosage_z`, `temporal_concordance`, etc.). Accepts `--species-tree`, `--target-branches`, `--top-n`, `--output`.

## `orthoglmm-pipeline`
Options mirror the argparse definitions in `orthoglmm/pipeline.py`: `--vi-guide-presence`, `--vi-guide-counts`, `--svi-steps`, `--run-node-tests`, `--run-canary-null`, etc. See [Bayesian workflow](workflows/bayesian.md).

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
- `pixi run bench-laplace` – micro-benchmark deterministic solver speed.
- `python -m orthoglmm.qq_plots --input ...` – generate QQ plots and λGC tables.
- `python scripts/summarize_candidates.py` – render PDF/Markdown summaries per candidate list.
