# OrthoGLMM

Phylogenetic genome-wide association toolkit for orthogroup-level traits. Tests gene-phenotype associations across species while controlling for shared evolutionary history using phylogenetic GLMMs.

## Quick Start

```bash
pixi install          # set up environment
pixi run pytest       # run tests
```

For the current production research workflow, see
`docs/research-workflow.md` and `examples/*.toml`. `PIPELINE.md` remains a
long-form HPC playbook, but TOML configs are the recommended interface.

## Production Backend

| Backend | Script | Best for |
|---------|--------|----------|
| **Deterministic ridge/Laplace** | `scripts/run_ridge_solver.py` | Genome-wide screening (fast, reproducible) |

The deterministic solver is the supported production path for genome-wide scans. The old Bayesian/SVI `orthoglmm.pipeline` runner has been retired; reusable IO and predictor helpers now live in smaller modules.

## Deterministic Pipeline (Recommended)

### One command (easiest)

```bash
pixi run pipeline \
  --species-list species_list.txt \
  --cov-matrix covariance_matrix.txt \
  --phenotype-file phenotypes.tsv \
  --phenotype-columns Eusocial Sociality \
  --species-tree SpeciesTree.tre \
  --gene-tree-glob 'data/OG*_tree.txt' \
  --preset standard \
  --outdir runs/my_analysis
```

This runs prepare → solve → calibrate → QQ for each phenotype with recommended production defaults (`--auto-rho`, `--calibration-backend solver_permutation`, automatic null scheme selection, and automatic null binning). With `--species-tree`, the automatic calibration path resolves to `fixed_trait_clade` plus hybrid binning. Results in `runs/my_analysis/{trait}/`.

For repeatable runs, put the same options in TOML and override only what changes:

```toml
[inputs]
species_list = "species_list.txt"
cov_matrix = "covariance_matrix.txt"
phenotype_file = "phenotypes.tsv"
phenotype_columns = ["Eusocial", "Sociality"]
species_tree = "SpeciesTree.tre"

[gene_data]
gene_tree_glob = "data/OG*_tree.txt"

[calibration]
preset = "deep"
solver_null_scheme = "auto"
solver_null_binning = "auto"

[output]
outdir = "runs/my_analysis"
out_format = "both"
```

```bash
pixi run pipeline --config run.toml --outdir runs/my_analysis_retry
```

You can generate a starter config instead of writing it from scratch:

```bash
pixi run pipeline --write-config-template run.toml
```

Use `--dry-run` to print the exact commands without executing them:

```bash
pixi run pipeline --config run.toml --dry-run
```

Presets are `smoke` for quick checks, `standard` for routine runs, and `deep` for production validation depth. Any explicit CLI flag overrides the config file and preset-derived defaults.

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
  --solver-null-binning hybrid \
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

For highly structured binary traits, use `--solver-null-scheme fixed_trait_clade --solver-null-binning hybrid`. This keeps the phenotype fixed and clade-shuffles orthogroup predictors, uses matched representative bins for presence/absence, and pools copy-number nulls globally because matched copy-number bins were over-conservative in v1 validation. Final production runs for whole-genome transitions should target about 10,000 nulls per populated presence bin; lower-depth runs are useful diagnostics but can saturate tail metrics at the empirical p-value floor.

### Auto-rho for strong phylogeny

When phylogenetic signal is strong, the default `rho=0.0` (full phylogenetic covariance) can produce such low effective sample size that every OG falls back to ridge GLM without phylogenetic correction. Use `--auto-rho` on both `run_ridge_solver.py` and `calibrate.py` to automatically find the minimum covariance blending that achieves the target n_eff.

## CLI Entry Points

| Command | Purpose |
|---------|---------|
| `pixi run pipeline` | **Full pipeline in one command** (prepare → solve → calibrate → QQ) |
| `pixi run orthoglmm-laplace` | Deterministic ridge/Laplace solver |
| `pixi run orthoglmm-filter-verify` | Candidate verification heuristics (specificity, dosage, LOCO) |
| `pixi run orthoglmm-tools` | Utilities, including `doctor`, tree prep, and follow-up commands |
| `pixi run sequence-triage` | Sequence-evolution follow-up prioritization |
| `pixi run node-scan` | Internal-node content association scan |

Helper scripts: `scripts/prepare_data.py`, `scripts/run_ridge_solver.py`, `scripts/calibrate.py`, `scripts/verify_candidates.py`, `scripts/summarize_candidates.py`.

## Testing & Benchmarking

```bash
pixi run pytest              # unit tests
pixi run bench-laplace       # solver micro-benchmark
```

## Repository Layout

- `orthoglmm/solver_core.py`, `solver_robust.py` — deterministic ridge/Laplace/PQL solver
- `orthoglmm/pipeline.py` — retired compatibility shim for old imports
- `orthoglmm/predictors.py`, `pipeline_io.py` — predictor and input preparation helpers
- `orthoglmm/nulls.py` — Pagel's lambda estimation, null simulation, isotonic calibration
- `orthoglmm/permutation.py` — clade block derivation and within-block permutation
- `orthoglmm/concat_results.py`, `qq_plots.py` — aggregation and QC utilities
- `scripts/` — production CLI scripts for the deterministic DAG
- `tests/` — unit and property-based tests
- `PIPELINE.md` — full production workflow guide
- `HOW_TO_RUN.md` — historical HPC notes; prefer MkDocs workflow pages for current runs
