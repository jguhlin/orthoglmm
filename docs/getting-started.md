# Getting Started

## 1. Install dependencies with Pixi
```bash
pixi install
```
This resolves both the Python packages (NumPyro/JAX, scikit-learn, pyarrow, etc.) and the CLI entry points exported from `pyproject.toml`. The lockfile is canonical; do not mix `pip install` calls into the workspace.

## 2. Validate the environment
```bash
pixi run pytest -k "laplace"
```
The quick test subset ensures the deterministic solver produces finite z-scores on a small synthetic OG. When hacking on the Bayesian pipeline, run the full suite (`pixi run pytest`).
For tree prep, sweeps, and residualization walkthroughs, see [Examples](examples.md).

## 3. Prepare data for the deterministic DAG
```bash
pixi run python scripts/prepare_data.py \
  --species-list species_names.txt \
  --cov-matrix covariance_matrix_new_regularized.txt \
  --phenotype-file GC_master.csv \
  --phenotype-column Eusocial \
  --covariate-columns GC \
  --busco-column BUSCO \
  --output-prefix prep
```
Outputs `prep.npz` (arrays) and `prep_meta.json` (metadata). BUSCO completeness is scaled from 0–100 to [0,1], z-scored, and dropped when empty—see [Inputs](inputs.md#phenotypes-covariates) for details.

## 4. Run the Laplace solver
```bash
pixi run python scripts/run_ridge_solver.py \
  --prep-npz prep.npz \
  --gene-tree-glob "data/OG*_tree.txt" \
  --ridge-lambda 0.05 \
  --rho-blend 0.9 \
  --out-csv runs/test/genome_wide_stats.csv \
  --out-format both
```
Set `--out-format parquet` or `both` to get columnar outputs for Polars/Pandas. Large batches can be merged later via `orthoglmm-merge-parquet`.

## 5. Calibrate with Pagel nulls
```bash
pixi run orthoglmm-calibrate \
  --genome-wide runs/test/genome_wide_stats.csv \
  --prep-npz prep.npz \
  --n-null 200000 \
  --null-batch-size 10000 \
  --out-prefix runs/test/calibrated
```
The calibrator splits presence vs. copy-number modes, applies guard scaling when n_eff is small, and streams Pagel λ draws to a Parquet shard (`*_null_chunks.parquet`).

## 6. Verify candidates
```bash
pixi run orthoglmm-filter-verify \
  --stats runs/test/calibrated_genome_wide_stats.csv \
  --species-tree SpeciesTree.tre \
  --target-branches "NodeA,NodeB" \
  --top-n 2000 \
  --output runs/test/verified_candidates.csv
```
Verification reports specificity and dosage metrics, LOCO deltas, random-forest ranks, and temporal concordance heuristics.

## 7. Optional: Nextflow orchestration
Use `nextflow run main.nf -profile pixi --mode filter_verify ...` to wrap the DAG for HPC launches. See [Nextflow workflow](workflows/nextflow.md) for the parameter matrix.
