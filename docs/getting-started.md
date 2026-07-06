# Getting Started

## 1. Install dependencies with Pixi
```bash
pixi install
```
This resolves both the Python packages (JAX, scikit-learn, pyarrow, etc.) and
the Pixi task entry points defined in `pyproject.toml`. The lockfile is
canonical; do not mix `pip install` calls into the workspace.
The Pixi activation also clears inherited `LD_PRELOAD` values, which prevents
cluster module stacks from forcing an older system `libstdc++` ahead of the
conda-forge runtime used by packages such as `pyarrow`.

## 2. Validate the environment
```bash
pixi run orthoglmm-tools doctor
```
`doctor` checks core Python modules, optional external tools, and run config
syntax when config paths are provided. For code changes, also run the full
suite (`pixi run pytest`) plus the focused statistical tests described in the
developer guide. For the recommended TOML-first analysis path, see
[Recommended Research Workflow](research-workflow.md).

For tree prep, sweeps, and residualization walkthroughs, see [Examples](examples.md).

## 3. Prepare data for the deterministic DAG
```bash
pixi run python -m orthoglmm.prepare_data_cli \
  --species-list species_list.txt \
  --cov-matrix phylo_relatedness_matrix.tsv \
  --phenotype-file phenotypes.tsv \
  --phenotype-column Eusocial \
  --covariate-columns GC \
  --busco-column BUSCO \
  --out-prefix prep
```
Outputs `prep.npz` (arrays) and `prep_meta.json` (metadata). The
`--cov-matrix` file is the phylogenetic relatedness matrix (PRM) built from the
species tree. BUSCO completeness is scaled from 0-100 to [0,1], z-scored, and
dropped when empty; see [Inputs](inputs.md#phenotypes-covariates) for details.

## 4. Run the deterministic solver
```bash
pixi run solver \
  --prep-npz prep.npz \
  --gene-tree-glob "data/OG*_tree.txt" \
  --output-dir runs/test/output \
  --auto-rho \
  --ridge-lambda 0.05 \
  --out-format both
```
`--auto-rho` finds the minimum covariance blending parameter that achieves the target effective sample size, preventing all OGs from falling back to ridge GLM when phylogeny is strong. Use `--rho-blend 0.9` instead if you want manual control. `--output-dir` writes `genome_wide_stats.*`, `solver_meta.json`, `solver_summary.json`, and provenance in one bundle. Set `--out-format parquet` or `both` to get columnar outputs for Polars/Pandas. Large batches can be merged later via `pixi run orthoglmm-merge-parquet`.

## 5. Calibrate against null solver statistics
```bash
pixi run python -m orthoglmm.calibrate_results_cli \
  --genome-wide runs/test/output/genome_wide_stats.csv \
  --prep-npz prep.npz \
  --calibration-backend solver_permutation \
  --gene-tree-glob 'data/*_tree.txt' \
  --species-tree species_tree.nwk \
  --auto-rho \
  --solver-null-ogs 400 \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --solver-null-min-pool 1000 \
  --out-prefix runs/test/output/calibrated
```
This is the preferred production calibration shape for highly structured binary traits. Always pass `--calibration-backend solver_permutation` explicitly because the CLI default is still the legacy `parametric` backend. With `--species-tree`, `auto` resolves to `fixed_trait_clade` plus `hybrid`: it keeps the observed phenotype fixed and clade-shuffles orthogroup response vectors; hybrid binning calibrates presence/absence against representative null OGs with similar prevalence and pools copy-number nulls globally.

For lighter smoke tests, reduce `--solver-reps-per-bin` or `--solver-null-perms`, but final high-structure runs should target about 10,000 nulls per populated presence bin to avoid empirical p-value floor saturation.

For larger calibration fits, split null solves into deterministic packed chunks and apply them afterward:

```bash
pixi run python -m orthoglmm.calibrate_results_cli \
  --genome-wide runs/test/output/genome_wide_stats.csv \
  --prep-npz prep.npz \
  --calibration-backend solver_permutation \
  --gene-tree-glob 'data/*_tree.txt' \
  --species-tree species_tree.nwk \
  --solver-null-task fit \
  --solver-null-n-chunks 64 \
  --solver-null-chunk-indices 0-63 \
  --solver-null-workers 8 \
  --solver-null-output-dir runs/test/null_chunks \
  --resume \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000

pixi run python -m orthoglmm.calibrate_results_cli \
  --genome-wide runs/test/genome_wide_stats.csv \
  --prep-npz prep.npz \
  --calibration-backend solver_permutation \
  --gene-tree-glob 'data/*_tree.txt' \
  --species-tree species_tree.nwk \
  --solver-null-task apply \
  --solver-null-input 'runs/test/null_chunks/chunk*.parquet' \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --out-prefix runs/test/calibrated
```

The old `orthoglmm-calibrate` helper for `NULL_*.json` null-suite outputs has been removed. Use `python -m orthoglmm.calibrate_results_cli --calibration-backend solver_permutation` for direct genome-wide calibration in the deterministic DAG.

## 6. Verify candidates
```bash
pixi run orthoglmm-filter-verify \
  --stats runs/test/calibrated_genome_wide_stats.csv \
  --species-tree species_tree.nwk \
  --target-branches "NodeA,NodeB" \
  --top-n 2000 \
  --output runs/test/verified_candidates.csv
```
Verification reports specificity and dosage metrics, LOCO deltas, random-forest ranks, and temporal concordance heuristics.

## 7. Optional: Nextflow orchestration
Use `nextflow run main.nf -profile pixi --mode filter_verify ...` to wrap the DAG for HPC launches. See [Nextflow workflow](workflows/nextflow.md) for the parameter matrix.
