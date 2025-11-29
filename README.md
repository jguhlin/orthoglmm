# OrthoGLMM

Phylogenetic genome-wide association toolkit for orthogroup-level traits. OrthoGLMM combines a deterministic Laplace/PQL GLMM ("OrthoGLMM-Laplace"), Bayesian/variational GLMMs with phylogenetic covariance, node-level tests, λ-matched null simulations, and verification heuristics so you can screen thousands of orthogroups or deep-dive into single candidates. Nextflow workflows are optional shells around the Python CLIs.

## Documentation
- Full manual: run `pixi run docs-serve` and open http://127.0.0.1:8000/ or host the MkDocs site built from `mkdocs.yml`.
- Key sections: Getting Started, deterministic + Bayesian workflows, CLI reference, null calibration details, and developer guidelines.
- `HOW_TO_RUN.md` now points to the MkDocs pages; keep using it only for legacy HPC notes.

## Overview
- **Deterministic ridge/Laplace solver** for fast, repeatable screening with phylogenetic covariance blending and calibrated Wald z/p values.
- **Bayesian/Numpyro pipeline** that runs per-orthogroup inference, posterior predictive checks, and node-level tests (callable directly or via Nextflow).
- **Filter → Calibrate → Verify DAG** for production discovery runs: data prep, deterministic solver batches, λ-null isotonic calibration, candidate verification, and summaries.
- **Calibration + QC utilities** (null suite simulator, QQ plotting, temporal concordance scoring, bridge-weight diagnostics) to keep hits interpretable.
- **Pixi-first environment** so `pixi install` + console scripts are the only prerequisites on any workstation or HPC login node.

## Environment & Installation
```bash
# create the environment (installs jax/jaxlib/numpyro pinned for the project)
pixi install

# run the unit tests and integration checks
pixi run pytest

# optional: Laplace solver micro-benchmark
pixi run bench-laplace
```

Pixi is the source of truth for dependencies. The repo no longer carries `uv.lock`; if you need additional tools, add them to `pixi.toml` and regenerate `pixi.lock`.

## CLI Entry Points
| Command | Purpose |
| --- | --- |
| `orthoglmm-pipeline` | Full Bayesian/variational GLMM per orthogroup with node tests (used by `main.nf` legacy mode). |
| `orthoglmm-laplace` | Deterministic ridge/Laplace solver over gene trees; can act like an LMM with phylogenetic covariance. |
| `orthoglmm-filter-verify` | Runs candidate verification heuristics (specificity, dosage, LOCO, temporal concordance). |
| `orthoglmm-calibrate` | Builds/applies λ-matched null + isotonic calibrators from deterministic solver outputs. |
| `orthoglmm-tools` | Misc utilities (concatenate results, inspect nodes, build QQ plots, etc.). |

Pixi also exposes helper scripts via `pixi run python scripts/<name>.py` (`prepare_data.py`, `run_ridge_solver.py`, `summarize_candidates.py`, `verify_candidates.py`).

## Quick Start
### 1. Deterministic Laplace / ridge solver (single orthogroup)
```bash
pixi run orthoglmm-laplace \
  --tree data/OG0000123_tree.txt \
  --species-list species_names_new.txt \
  --covariance covariance_matrix_new_regularized.txt \
  --phenotypes GC_master.csv \
  --phenotype-column Eusocial \
  --ridge 0.05 \
  --rho 0.9 \
  --output results/OG0000123.csv
```

Outputs a CSV containing beta, standard error, Wald z, calibrated p/FDR, effective sample size, bridge diagnostics, and metadata tags for the orthogroup.

### 2. Bayesian SVI pipeline for one orthogroup
```bash
pixi run orthoglmm-pipeline \
  --orthogroup_id OG0000123 \
  --gene_tree_dir data \
  --species_list species_names_new.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --run-node-tests \
  --output_file OG0000123.json
```

This runs the full JAX/Numpyro model, posterior predictive checks, and (optionally) node tests. JSON outputs can be aggregated via `python -m orthoglmm.concat_results`.

### 3. Nextflow orchestration
Legacy (per-OG Bayesian pipeline):
```bash
nextflow run main.nf -profile pixi \
  --mode legacy \
  --gene_trees "data/OG*_tree.txt" \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_list species_names_new.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --species_tree SpeciesTree.tre \
  --output_dir nextflow_results
```

Filter + Verify DAG (ridge screening + calibration + verification):
```bash
nextflow run main.nf -profile pixi \
  --mode filter_verify \
  --traits_csv traits_manifest.csv \
  --gene_trees "data/OG*_tree.txt" \
  --species_list species_names_new.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --n_null 200000 \
  --top_n 2000 \
  --output_dir nextflow_results
```

`--traits_csv` is optional; if omitted, supply `--phenotype_file` and `--trait` (or `--phenotype_column`).

The Nextflow file shells out to the console scripts via `pixi run`, so local development behaves the same as cluster executions.

## Filter → Calibrate → Verify building blocks
You can also run the deterministic DAG manually (useful for debugging outside of Nextflow):
1. **Data prep** – `pixi run python scripts/prepare_data.py --species-list ... --cov-matrix ... --phenotype-file ... --phenotype-column ... --covariate-columns GC --busco-column BUSCO --bridge-scale 5 --bridge-r2-disable 0.95 --output-prefix prep`
2. **Solver** – tree-based or matrix-based:
   - Gene trees: `pixi run python scripts/run_ridge_solver.py --prep-npz prep.npz --gene-tree-glob 'data/*_tree.txt' --rho-blend 0.9 --ridge-lambda 0.05 --out-csv stats.csv --out-format both`
   - Existing count matrix (no trees): `pixi run python scripts/run_ridge_solver.py --prep-npz prep.npz --count-matrix counts.tsv --count-matrix-sep '\t' --ridge-lambda 0.05 --rho-blend 0.9 --out-csv stats.csv --out-format both`
3. **Calibration** – `pixi run orthoglmm-calibrate --stats stats.csv --null-glob "null_suite/*.json" --output calibrated_stats.csv` (use `--n-null 200000` default, adjust `--null-batch-size` if you need smaller memory footprints; pass `--skip-null-parquet` if you do not want the streamed null draws saved to Parquet. Advanced options: `--null-mode` can be `pagel` (default), `iid`, `clade`, or `mix` with `--null-mix pagel,iid` to combine strategies; clade mode requires `--species-tree` and optionally `--clade-blocks`.)
4. **Verification** – `pixi run orthoglmm-filter-verify --stats calibrated_stats.csv --species-tree SpeciesTree.tre --target-branches "NodeA,NodeB" --top-n 2000 --output verified_candidates.csv`
5. **Summary/reporting** – `pixi run python scripts/summarize_candidates.py --stats verified_candidates.csv --out-dir reports/`

Each step can target SLURM/LSF via Pixi tasks or Nextflow wrappers. `scripts/run_ridge_solver.py` now supports `--out-format csv|parquet|both`, so you can emit Parquet files for easy Polars/Pandas merging alongside the default CSV. During calibration, `scripts/calibrate.py` streams Pagel-λ null draws in `--null-batch-size` chunks (default 10k) and can optionally write the normalized draws to chunked Parquet (`_null_chunks.parquet`) for later inspection (requires `pyarrow`). Calibrator inputs are produced by `orthoglmm.nulls.build_calibrator_from_null_dirs` (see `null_suite_det_*` directories for templates). When solver batches are processed in parallel, use `orthoglmm-merge-parquet` to stitch the resulting Parquet shards into a single table without round-tripping through CSV.

## Calibration & QC utilities
- `orthoglmm-calibrate` builds isotonic calibrators and applies them to solver outputs.
- `python -m orthoglmm.qq_plots --input calibrated_stats.csv` renders lambda_gc, QQ, and isotonic vs. empirical comparisons; it now accepts both legacy (`mode`, `p_val`, `lambda_gc`) and new (`test_mode`, `p_val_calibrated`) column names.
- `pixi run python scripts/verify_candidates.py` exposes specificity, dosage, bridge impact, random forest rank, and temporal concordance helpers (also used in tests).
- `orthoglmm-merge-parquet` merges multiple solver/calibrator Parquet shards (optionally tagging each row with its source) so downstream analysis can stream from one file.
- `pixi run python scripts/validate_count_matrix.py` checks that a count matrix is consistent with `species_list` and phenotype tables before running matrix-mode solvers.

## Testing & Benchmarking
- `pixi run pytest` – runs the fast unit test suite (Laplace small-n, pipeline IO, calibrator, QQ columns, verify helpers, temporal concordance, CLI smoke). Heavy JAX paths are skipped if JAX is unavailable.
- `pixi run bench-laplace` – micro-benchmark the deterministic solver on synthetic OG batches (reports wall clock, memory, and iteration counts).
- `pixi run python benchmarks/simulate_traits.py ...` – generate Pagel-λ-correlated traits + predictors for benchmarking (see `benchmarks/README.md`). Follow with the dedicated env under `benchmarks/` to run `run_phyloglm.R` / future wrappers against the same CSVs.

## Repository layout
- `orthoglmm/pipeline.py`, `pipeline_io.py`, `pipeline_models.py`, `pipeline_nodes.py`, `pipeline_cli.py` – Bayesian/VI pipeline.
- `orthoglmm/solver.py` – Laplace/PQL deterministic solver powering the ridge path.
- `orthoglmm/nulls.py` – λ estimation, null draws, isotonic calibration (single source of truth).
- `scripts/prepare_data.py`, `run_ridge_solver.py`, `verify_candidates.py`, `summarize_candidates.py`, `bench_laplace.py`, `validate_count_matrix.py` – deterministic DAG, validation, and benchmarking utilities.
- `main.nf`, `nextflow.config`, `local.config` – Nextflow orchestration (legacy vs. filter+verify).
- `tests/` – unit tests covering IO, Laplace solver, calibrator, verification helpers, QQ plot handling, and CLI entrypoints.
- `HOW_TO_RUN.md` – high-detail HPC playbook for the deterministic solver (kept intentionally lean; see TODO for broader documentation refresh).

## Additional notes
- Real data files (orthogroup trees, null suites, previous smoke outputs) are intentionally gitignored; keep everything reproducible via Pixi tasks.
- If you add new heavy pipelines or notebooks, drop them under `analysis/` and document the CLI surface instead of duplicating logic.
- BUSCO completeness columns are assumed to be in the phenotype table (0–100). The deterministic path rescales them to 0–1, z-scores them, and drops species lacking BUSCO (if every entry is missing, the column is ignored). For onboarding, prefer referencing this README + `HOW_TO_RUN.md` and keep new documentation minimal until the refactor backlog is complete.
