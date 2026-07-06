# Benchmark Parity Harness

We are building a reproducible suite to compare OrthoGLMM with other phylogenetic association frameworks (phyloglm/phylolm, CAFE/CAFE5, MCMCglmm/brms, PGLMM variants). The harness lives under `benchmarks/` and currently focuses on generating simulated datasets with controllable correlation/effector structure.

## Simulations
Use `benchmarks/simulate_traits.py` to create correlated binary traits and gene predictors.
```bash
pixi run python benchmarks/simulate_traits.py \
  --species-list examples/v1_tiny_orthofinder/species.txt \
  --cov-matrix examples/v1_tiny_orthofinder/covariance.tsv \
  --n-replicates 50 \
  --lambda 0.8 \
  --trait-prevalence 0.4 \
  --effect-size 1.0 \
  --mode both \
  --output-csv benchmarks/results/sim_traits.csv \
  --summary-csv benchmarks/results/sim_summary.csv \
  --meta-json benchmarks/results/sim_meta.json
```
- Traits follow a Pagel-λ MVN latent model with thresholding to hit the requested prevalence.
- Presence predictors use a logistic link with correlated noise and effect size `β` so we can stress power/type-I error.
- Copy-number predictors draw log-mean counts with correlated noise and convert to Poisson counts.

## Metrics
- **Type I error**: run with `--effect-size 0.0` and evaluate \(\Pr(p \leq 0.05)\) per framework.
- **Power**: sweep effect sizes / prevalences to build ROC/power curves.
- **Runtime**: record wall clock per replicate per framework.
- **Calibration**: compare λ\(_{GC}\) and QQ plots using the simulated nulls.

## Next steps
- Use `benchmarks/run_phyloglm.R` to batch phyloglm/phylolm fits on the simulated data (logistic for presence, lambda model for copy counts). Example:
  ```bash
  (cd benchmarks && PIXI_CACHE_DIR=../.pixi/rattler-cache pixi run rscript run_phyloglm.R \
      --input-csv results/sim_traits.csv \
      --tree ../examples/v1_tiny_orthofinder/species_tree.nwk \
      --mode presence \
      --output-csv results/phyloglm_presence.csv)
  ```
- Run `benchmarks/run_mcmcglmm.R` for a Bayesian reference (categorical/Poisson families with phylogenetic random effects via `MCMCglmm`).
- Run `benchmarks/run_brms.R` when you need Stan-based inference (`brms`)—records β/SE/Rhat/ESS, optional per-replicate RDS dumps.
- Use `benchmarks/run_cafe.sh` to call `cafe5` on a gene-family matrix (requires prepping birth–death λ and CAFÉ input files).
- Define manifest files describing each benchmark batch (dataset, seeds, methods) to keep runs reproducible.
- Integrate results into the docs once parity figures are generated.

Use the benchmark scripts and generated result manifests as the roadmap for
reproducible comparator runs.
