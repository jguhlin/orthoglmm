# Bayesian / Variational Workflow

The NumPyro/SVI pipeline is a **legacy, candidate-level workflow**. It remains available through `python -m orthoglmm.pipeline` or Nextflow `--mode legacy` for posterior summaries, node-level tests, or cross-checking deterministic hits. Do not use it as the recommended genome-wide discovery backend; use the deterministic workflow plus solver-permutation calibration for that.

## Key stages
1. **Trait preparation** via `orthoglmm.pipeline_io.prepare_trait_inputs` (called internally) mirrors the deterministic prep, including BUSCO scaling and covariate standardization.
2. **Presence & copy-number models** are fit with separate SVI runs. Choose guides via `--vi-guide-presence` / `--vi-guide-counts` (e.g., `lowrank:8`).
3. **Early stopping** is enabled by default (`--svi-early-stop`); tune `--svi-steps`, `--svi-early-window`, `--svi-early-tol`, and `--svi-min-steps` per phenotype difficulty.
4. **Node tests / canary nulls** supply branch-specific enrichments and permutation QC. Enable with `--run-node-tests` / `--run-canary-null`.
5. **Laplace refinement** (optional) via `--laplace-refine` perturbs posterior variance with a second-order approximation, matching the deterministic solver for comparison.

## Minimal example
```bash
pixi run python -m orthoglmm.pipeline \
  --gene_tree_dir data/ \
  --species_list species_names.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --orthogroup_id OG0000123 \
  --output_file runs/bayes/OG0000123.json
```

Outputs per-orthogroup JSON files (presence & copy-number blocks, posterior summaries, node tests). Aggregate via `python -m orthoglmm.concat_results`.

## Matrix-mode example (no gene trees)

When you already have a gene-family-by-species count table, you can skip gene trees and still run Bayesian presence/copy-number models:

```bash
pixi run python -m orthoglmm.pipeline \
  --count_matrix counts.tsv \
  --species_list species_names.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --orthogroup_id OG0000123 \
  --run-node-tests False \
  --output_file runs/bayes_matrix/OG0000123.json
```

Here `counts.tsv` is a wide table with the first column holding family/orthogroup IDs and the remaining columns matching the species names in `species_names.txt`. Presence is derived as `count>0`, and copy-number uses the raw counts. Node tests and reconciliation-based duplication/loss models are disabled in matrix mode, but main presence/copy-number summaries and calibration behave exactly as in the tree-based pipeline.

!!! note
    Presence models use a Bernoulli GLMM with phylogenetic random effects; copy-number models use Poisson (with optional NB/ZINB escalation). The log joint combines priors \(\beta \sim \mathcal{N}(0,\sigma_\beta^2)\) and variance components \(\sigma^2_{\text{phylo}}\) following Half-Cauchy defaults. Full derivations (including the guide factorization) will be added in the next doc pass.
