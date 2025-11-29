# Nulls & Calibration

Calibrating solver z-scores requires matching the phylogenetic correlation structure of the trait. We use Pagel's λ clade shuffles plus isotonic regression.

## Workflow
1. Estimate λ via generalized least squares over the phenotype vector and phylogenetic covariance (`estimate_pagels_lambda`).
2. Simulate null phenotypes with the fitted λ using `simulate_lambda_nulls` (JAX) or optional IID/clade shuffles.
3. Normalize each chunk to zero mean / unit variance per null mode to protect against over-dispersion.
4. For each test mode (`presence_absence`, `copy_number`), compare observed |z| values to the streamed nulls, compute mid-p counts, and fit an isotonic decreasing function `z -> p`.
5. Apply empirical fallback when `n_eff < 25` or the observed SD exceeds 2.

## MathJax form
The λ-adjusted covariance is
\[
\Sigma_\lambda = \lambda \Sigma_{phylo} + (1-\lambda) I, \quad 0 \le \lambda \le 1.
\]
Simulated phenotypes draw \(\mathbf{y} \sim \mathcal{N}(0, \Sigma_\lambda)\); each null chunk is standardized before counting exceedances.

For each observed statistic \(z_j\) and standardized null chunk \(z^{(b)}_{i}\) we count
\[
g_j = \sum_{i,b} \mathbf{1}\left(|z^{(b)}_{i}| > |z_j|\right), \quad e_j = \sum_{i,b} \mathbf{1}\left(|z^{(b)}_{i}| = |z_j|\right).
\]
The mid-p estimator is
\[
\hat{p}_j = \frac{1 + g_j + 0.5 e_j}{1 + B M},
\]
where \(B\) is the number of batches and \(M\) the batch size (i.e., total null draws per mode).

Isotonic regression fits a monotone mapping \(f(z) = p\) via the pool-adjacent-violators algorithm so that calibrated \(p_j = f(z_j)\) respects the ordering of \(|z|\).

## Chunked Parquet output
Passing the default options writes `*_null_chunks.parquet` containing `(chunk, z)` pairs for auditing. Use `orthoglmm-merge-parquet` to recombine shards from multiple runs.

## Per-mode metadata & guards
The calibrator JSON now records every test mode independently:

```json
{
  "stat": "z_beta",
  "lambda_hat": 0.83,
  "n_null": 200000,
  "modes": {
    "presence_absence": {
      "mode": "isotonic",
      "lambda_gc": 1.02,
      "guard": {
        "enabled": true,
        "reasons": ["low_neff"],
        "scale_factor": 1.87
      },
      "z": [...],
      "p": [...],
      "null_chunks_parquet": "runs/<name>/calibrated_presence_absence_null_chunks.parquet"
    },
    "copy_number": {
      "mode": "isotonic",
      "guard": {
        "enabled": true,
        "reasons": ["low_neff", "inflated_sd"],
        "scale_factor": 13.08
      },
      "lambda_gc": 1.61,
      "z": [...],
      "p": [...]
    }
  },
  "presence": {"$ref": "modes.presence_absence"},
  "copynumber": {"$ref": "modes.copy_number"}
}
```

The guard section documents why null scaling fired. When `scale_factor` > 1 the normalized null draws are multiplied by this value before fitting the isotonic curve; this removes the “pooled variance catastrophe” that previously deflated presence-mode λGC while inflating copy-number. The top-level `presence` / `copynumber` aliases keep legacy tooling working, while `modes{}` exposes every raw block for downstream QC.

## Alternative null modes
- `pagel` (default): Pagel-λ draws respecting tree covariance.
- `iid`: baseline standard normal draws (mostly for debugging).
- `clade`: block-wise IID draws respecting monophyletic partitions (requires `--species-tree`, `--clade-blocks`).
- `mix`: specify `--null-mix pagel,iid` to interleave modes; counts split evenly.

Clade shuffles implement Pagel’s lambda-style permutations (“clade shuffle”) by sampling block-wise Gaussian residuals:
\[
\mathbf{y}^{(b)} = P \mathbf{u}, \quad u_k \sim \mathcal{N}(0,1),
\]
where \(P\) maps species to their monophyletic block index. Optional iid noise with variance \(\tau^2\) adds \(\mathcal{N}(0,\tau^2 I)\) to each draw.

!!! warning
    Pooling presence and copy-number nulls leads to QQ distortion. Always calibrate per mode (handled automatically by `orthoglmm-calibrate`).

!!! note
    Matrix mode (no gene trees) uses the same test modes (`presence_absence`, `copy_number`) and species covariance as the tree-based solver. As long as the genome-wide stats produced by `scripts/run_ridge_solver.py` carry the same `test_mode` labels, the null simulation and isotonic calibration workflow applies unchanged, regardless of whether predictors came from gene trees or a raw count matrix.
