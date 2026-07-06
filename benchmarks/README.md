# Benchmark Harness

This directory holds scripts and configs for parity studies. The initial focus is on generating reproducible phenotypes/orthogroup predictors so OrthoGLMM can be compared against phyloglm/phylolm, CAFE/CAFE5, and Bayesian phylogenetic GLMMs.

## Layout
-| Path | Role |
-| --- | --- |
-| `simulate_traits.py` | CLI to generate binary traits and gene predictors (presence/copy-number) under Pagel-λ correlation with controllable effect sizes. |
-| `configs/` | JSON/YAML manifests that describe benchmark batches (datasets, methods, seeds). |
-| `results/` | Gitignored staging area for generated CSV/Parquet outputs, logs, QQ plots. |

More utilities (R wrappers, CAFE runners, orchestrators) will live here as the parity plan progresses.

## Simulating traits
```
pixi run python benchmarks/simulate_traits.py \
  --species-list examples/v1_tiny_orthofinder/species.txt \
  --cov-matrix examples/v1_tiny_orthofinder/covariance.tsv \
  --n-replicates 10 \
  --lambda 0.9 \
  --trait-prevalence 0.3 \
  --effect-size 1.25 \
  --mode both \
  --output-csv benchmarks/results/sim_traits.csv \
  --summary-csv benchmarks/results/sim_summary.csv
```
Outputs a long-format CSV (`replicate_id`, `species`, `trait`, `gene_presence`, `copy_number`). Use the summary CSV to align with external frameworks.

Future additions:
- `run_phyloglm.R` – wrapper for phyloglm/phylolm (logistic vs lambda continuous) using the simulation CSVs:
  ```bash
  (cd benchmarks && PIXI_CACHE_DIR=../.pixi/rattler-cache pixi run rscript run_phyloglm.R \
     --input-csv ../benchmarks/results/sim_traits.csv \
     --tree ../examples/v1_tiny_orthofinder/species_tree.nwk \
     --mode presence \
     --output-csv ../benchmarks/results/phyloglm_presence.csv)
  ```
- `run_mcmcglmm.R`, `run_cafe.sh` (coming next) to benchmark other frameworks.
- Notebook/Polars analysis scripts for parity metrics (power, type I error, runtime).

## Calibration benchmark
To stress the deterministic calibrator under a controlled null, run:

```bash
pixi run python benchmarks/run_calibration_benchmark.py \
  --out-dir tmp/calibration_benchmark \
  --n-species 8 \
  --n-families 24 \
  --solver-null-ogs 8 \
  --solver-null-perms 4 \
  --rho-blend 0.0
```

This generates a null count matrix independent of the trait, runs `prepare_data.py`,
`run_ridge_solver.py`, and `scripts/calibrate.py --calibration-backend solver_permutation`,
then writes:
- `benchmark_summary.csv` / `benchmark_summary.json` with lambda and uniformity diagnostics
- `qq/qq_presence_iso.png` and `qq/qq_copynumber_iso.png`
- JSON command logs for each stage
