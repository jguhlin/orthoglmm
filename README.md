# OrthoGLMM

Phylogenetic genome-wide association toolkit for orthogroup-level traits. Tests gene-phenotype associations across species while controlling for shared evolutionary history using phylogenetic GLMMs.

## Quick Start

```bash
pixi install          # set up environment
pixi run pytest       # run tests
```

For a complete production workflow (multiple phenotypes, hundreds of thousands of OGs, HPC batching), see **[PIPELINE.md](PIPELINE.md)**.

## Two Inference Backends

| Backend | Script | Best for |
|---------|--------|----------|
| **Deterministic ridge/Laplace** | `scripts/run_ridge_solver.py` | Genome-wide screening (fast, reproducible) |
| **Legacy Bayesian SVI (NumPyro)** | `orthoglmm/pipeline.py` | Candidate-level deep dives only (posteriors, node tests) |

The deterministic solver is the recommended production path for genome-wide scans. The SVI path is retained for legacy analyses and candidate-level posterior checks; do not use it as the primary high-throughput discovery backend.

## Deterministic Pipeline (Recommended)

### One command (easiest)

```bash
pixi run pipeline \
  --species-list species_list.txt \
  --cov-matrix covariance_matrix.txt \
  --phenotype-file phenotypes.tsv \
  --phenotype-columns Eusocial Sociality \
  --gene-tree-glob 'data/OG*_tree.txt' \
  --outdir runs/my_analysis
```

This runs prepare → solve → calibrate → QQ for each phenotype with recommended defaults (`--auto-rho`, `--calibration-backend solver_permutation`). Results in `runs/my_analysis/{trait}/`.

### Step-by-step (for HPC sharding or fine control)

```bash
# 1. Prepare
pixi run python scripts/prepare_data.py \
  --species-list species_list.txt \
  --cov-matrix covariance_matrix.txt \
  --phenotype-file phenotypes.tsv \
  --phenotype-column Eusocial \
  --output-prefix prep

# 2. Solve
pixi run python scripts/run_ridge_solver.py \
  --prep-npz prep.npz \
  --gene-tree-glob 'data/OG*_tree.txt' \
  --auto-rho \
  --ridge-lambda 0.05 \
  --out-csv stats.csv \
  --out-format both

# 3. Calibrate (mandatory for valid p-values)
pixi run python scripts/calibrate.py \
  --genome-wide stats.csv \
  --prep-npz prep.npz \
  --calibration-backend solver_permutation \
  --gene-tree-glob 'data/OG*_tree.txt' \
  --species-tree SpeciesTree.tre \
  --auto-rho \
  --solver-null-ogs 400 \
  --solver-null-scheme fixed_trait_clade \
  --solver-null-binning matched \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-min-pool 1000 \
  --out-prefix calibrated

# 4. QQ plots
pixi run python -m orthoglmm.qq_plots \
  --summary_csv calibrated_genome_wide_stats.csv \
  --outdir qq_plots
```

### Calibration is mandatory

Raw p-values from the solver show genomic inflation (lambda_GC >> 1) and are not valid for inference. The solver-permutation calibration corrects this by re-running the solver on matched null inputs and fitting an empirical map from null z-scores to calibrated p-values. Always pass `--calibration-backend solver_permutation` explicitly.

For highly structured binary traits, use `--solver-null-scheme fixed_trait_clade --solver-null-binning matched` and calibrate presence/absence and copy-number separately. This keeps the phenotype fixed and clade-shuffles orthogroup predictors. Final production runs for whole-genome transitions should target about 10,000 nulls per populated bin; lower-depth runs are useful diagnostics but can saturate tail metrics at the empirical p-value floor.

### Auto-rho for strong phylogeny

When phylogenetic signal is strong, the default `rho=0.0` (full phylogenetic covariance) can produce such low effective sample size that every OG falls back to ridge GLM without phylogenetic correction. Use `--auto-rho` on both `run_ridge_solver.py` and `calibrate.py` to automatically find the minimum covariance blending that achieves the target n_eff.

## Bayesian SVI Pipeline

Legacy/candidate-level only. Use this for per-OG deep dives with posterior distributions, credible intervals, and node-level tests after deterministic screening:

```bash
pixi run orthoglmm-pipeline \
  --orthogroup_id OG0000123 \
  --gene_tree_dir data \
  --species_list species_list.txt \
  --cov_matrix covariance_matrix.txt \
  --phenotype_file phenotypes.tsv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --run-node-tests \
  --output_file OG0000123.json
```

See [HOW_TO_RUN.md](HOW_TO_RUN.md) for full SVI pipeline options and HPC recipes.

## CLI Entry Points

| Command | Purpose |
|---------|---------|
| `pixi run pipeline` | **Full pipeline in one command** (prepare → solve → calibrate → QQ) |
| `orthoglmm-pipeline` | Bayesian/variational GLMM per orthogroup with node tests |
| `orthoglmm-laplace` | Deterministic ridge/Laplace solver (single OG) |
| `orthoglmm-filter-verify` | Candidate verification heuristics (specificity, dosage, LOCO) |
| `orthoglmm-calibrate` | Legacy isotonic calibrator from `NULL_*.json` files |
| `orthoglmm-tools` | Utilities (concatenate results, QQ plots, etc.) |

Helper scripts: `scripts/prepare_data.py`, `scripts/run_ridge_solver.py`, `scripts/calibrate.py`, `scripts/verify_candidates.py`, `scripts/summarize_candidates.py`.

## Testing & Benchmarking

```bash
pixi run pytest              # unit tests
pixi run bench-laplace       # solver micro-benchmark
```

## Repository Layout

- `orthoglmm/solver.py` — deterministic ridge/Laplace/PQL solver
- `orthoglmm/pipeline.py`, `pipeline_models.py`, `pipeline_nodes.py` — Bayesian SVI pipeline
- `orthoglmm/nulls.py` — Pagel's lambda estimation, null simulation, isotonic calibration
- `orthoglmm/permutation.py` — clade block derivation and within-block permutation
- `orthoglmm/concat_results.py`, `qq_plots.py` — aggregation and QC utilities
- `scripts/` — production CLI scripts for the deterministic DAG
- `tests/` — unit and property-based tests
- `PIPELINE.md` — full production workflow guide
- `HOW_TO_RUN.md` — detailed HPC playbook and SVI pipeline reference
