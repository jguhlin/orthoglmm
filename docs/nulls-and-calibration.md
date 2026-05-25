# Nulls & Calibration

Calibrating solver z-scores requires matching the phylogenetic correlation structure of the trait and calibrating against the null distribution of the solver statistic itself.

## Current status
The preferred current backend is `scripts/calibrate.py --calibration-backend solver_permutation`. It reruns the same deterministic solver under matched null phenotypes, pools null `z_beta` values within each test mode, and calibrates against that pooled null. `--calibration-backend parametric` does not meet that standard and should be treated as diagnostic-only.

This is the best current operational path, not a final statistical guarantee. Local larger-family null benchmarks still show unstable presence/absence calibration, so calibrated inference should remain provisional until stronger held-out validation is in place.

## Current preferred workflow
1. Estimate the trait null model or choose a permutation scheme that preserves the required phylogenetic structure.
2. Generate null phenotypes under that model. For binary traits, the preferred phylogenetic scheme is a liability-threshold null that preserves the exact observed case count. For continuous or numeric traits, the preferred phylogenetic scheme rank-matches the observed values onto latent Pagel draws.
3. Rerun the same deterministic solver used for screening and collect null `z_beta` values separately for each `test_mode`.
4. For each mode (`presence_absence`, `copy_number`), compare observed `|z|` to the relevant solver-null `|z|` distribution and compute empirical mid-p values. The preferred high-throughput path uses representative orthogroup bins; the legacy global path may fit an isotonic decreasing mapping only when the pooled null is large enough.
5. Validate the fitted calibrator on held-out null runs with QQ, `lambda_gc`, and uniform-p diagnostics before treating the resulting p-values as inferential.

## MathJax form
The λ-adjusted covariance is
\[
\Sigma_\lambda = \lambda \Sigma_{phylo} + (1-\lambda) I, \quad 0 \le \lambda \le 1.
\]
Latent null phenotypes draw \(\ell^{(b)} \sim \mathcal{N}(0, \Sigma_\lambda)\). Binary liability-threshold nulls set the largest \(k\) liabilities to 1, where \(k\) is the observed number of cases. Rank-matched nulls assign the sorted observed phenotype values to the sorted latent liabilities. The deterministic solver is rerun on each null phenotype to obtain null statistics \(z_i^{(b)}\).

For each observed statistic \(z_j\) and null solver statistic \(z^{(b)}_{i}\) we count
\[
g_j = \sum_{i,b} \mathbf{1}\left(|z^{(b)}_{i}| > |z_j|\right), \quad e_j = \sum_{i,b} \mathbf{1}\left(|z^{(b)}_{i}| = |z_j|\right).
\]
The mid-p estimator is
\[
\hat{p}_j = \frac{1 + g_j + 0.5 e_j}{1 + B M},
\]
where \(B\) is the number of batches and \(M\) the batch size (i.e., total null draws per mode).

Isotonic regression fits a monotone mapping \(f(|z|) = p\) via the pool-adjacent-violators algorithm so that calibrated \(p_j = f(|z_j|)\) respects the ordering of \(|z|\). When the pooled null is too small, the solver-permutation backend should fall back to empirical mid-p values rather than fitting an unstable isotonic curve.

## Chunked null-solver output
Large solver-permutation jobs can be split into two phases:

```bash
python scripts/calibrate.py ... --solver-null-task fit \
  --solver-null-n-chunks 20 --solver-null-chunk-index "${SLURM_ARRAY_TASK_ID}" \
  --solver-null-output "null_${SLURM_ARRAY_TASK_ID}.parquet"

python scripts/calibrate.py ... --solver-null-task apply \
  --solver-null-input 'null_*.parquet' \
  --out-prefix calibrated
```

Use `.parquet` when PyArrow is available, or `.csv` for a dependency-light path. Each shard includes a settings hash; `apply` refuses shards generated under incompatible calibration settings.

## Per-mode metadata
The calibrator JSON now records every test mode independently:

```json
{
  "stat": "z_beta",
  "lambda_hat": 0.83,
  "n_null": 200000,
  "modes": {
    "presence_absence": {
      "mode": "solver_permutation_pooled_isotonic",
      "z_input": "abs_z_score",
      "null_pool_size": 80000,
      "solver_null_scheme": "iid",
      "solver_null_ogs": 400,
      "solver_null_perms": 200,
      "lambda_gc_raw": 1.02,
      "lambda_gc_calibrated": 0.98,
      "z": [...],
      "p": [...]
    },
    "copy_number": {
      "mode": "solver_permutation_pooled_isotonic",
      "z_input": "abs_z_score",
      "null_pool_size": 80000,
      "solver_null_scheme": "iid",
      "solver_null_ogs": 400,
      "solver_null_perms": 200,
      "lambda_gc_raw": 1.61,
      "lambda_gc_calibrated": 1.04,
      "z": [...],
      "p": [...]
    }
  },
  "presence": {"$ref": "modes.presence_absence"},
  "copynumber": {"$ref": "modes.copy_number"}
}
```

The top-level `presence` / `copynumber` aliases keep legacy tooling working, while `modes{}` exposes every raw block for downstream QC. Any fallback path should be treated as a diagnostic aid unless it has been validated against held-out null runs.

## Alternative null modes
- `solver_permutation`: rerun the solver on phenotype permutations or other matched null phenotypes and calibrate on pooled null solver statistics. This is the preferred current backend.
- `phylo_matched`: auto-select `liability` for binary phenotypes and `rank_match` otherwise. With `--solver-null-binning auto`, this uses representative OG bins.
- `liability`: latent Pagel Gaussian draw thresholded to preserve the exact binary trait prevalence.
- `rank_match`: latent Pagel Gaussian draw whose ranks receive the observed phenotype values, preserving the exact observed value distribution.
- `pagel`: Pagel-λ phenotype draws. Useful as a building block for future solver-statistic calibration, but not sufficient on its own unless the solver is rerun.
- `iid`: baseline debugging null.
- `clade`: block-wise nulls respecting monophyletic partitions (requires `--species-tree`, `--clade-blocks`).

## Representative OG bins
Matched solver calibration assigns observed OGs and representative null OGs to bins before computing empirical mid-p values:

- `presence_absence`: fixed prevalence bins, controlled by `--solver-presence-bins`.
- `copy_number`: a mean-count by zero-fraction grid, controlled by `--solver-copy-bins`.

Each non-empty bin contributes up to `--solver-reps-per-bin` representative OGs, capped by `--solver-null-ogs`. Per-row output records `calibration_bin`, `calibration_null_pool_size`, `calibration_null_scheme`, and `calibration_null_binning` so downstream QC can find global fallbacks or thin bins.

Clade shuffles or λ-matched draws can still be useful upstream for generating null phenotypes:
\[
\mathbf{y}^{(b)} = P \mathbf{u}, \quad u_k \sim \mathcal{N}(0,1),
\]
where \(P\) maps species to their monophyletic block index. Optional iid noise with variance \(\tau^2\) adds \(\mathcal{N}(0,\tau^2 I)\) to each draw, after which the solver should be rerun to obtain null test statistics.

!!! warning
    Pooling presence and copy-number nulls leads to QQ distortion. Always calibrate per mode.

!!! note
    Matrix mode (no gene trees) uses the same test modes (`presence_absence`, `copy_number`) and species covariance as the tree-based solver. The same solver-statistic calibration design applies as long as the null reruns match the screening solver path.
