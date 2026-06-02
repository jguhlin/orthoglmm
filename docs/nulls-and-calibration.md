# Nulls & Calibration

Calibrating solver z-scores requires matching the phylogenetic correlation structure of the trait and calibrating against the null distribution of the solver statistic itself.

## Current status
The preferred current backend is `scripts/calibrate.py --calibration-backend solver_permutation`. It reruns the same deterministic solver under matched null inputs and calibrates against empirical null `z_beta` values. For highly structured binary traits, the preferred `hybrid` binning calibrates presence/absence within representative bins and pools copy-number nulls globally. `--calibration-backend parametric` does not meet that standard and should be treated as diagnostic-only.

For highly structured binary traits, evaluate calibration with the tail-centric policy in [Calibration QC Standards](calibration-qc-standards.md). Median `lambda_gc` is deprecated as the presence/absence pass/fail metric because ridge/PQL null shrinkage can make the null median artificially small.

## Current preferred workflow
1. Estimate the trait null model or choose a permutation scheme that preserves the required phylogenetic structure.
2. Generate matched null inputs. For ordinary traits this may mean null phenotypes. For highly structured binary traits, the preferred scheme is `fixed_trait_clade`: hold the observed phenotype fixed and clade-shuffle orthogroup predictors.
3. Rerun the same deterministic solver used for screening and collect null `z_beta` values separately for each `test_mode`.
4. For each `test_mode`, compare observed `|z|` to the relevant solver-null `|z|` distribution and compute empirical mid-p values. Standard OG/HOG rows emit `presence_absence` and `copy_number`; duplication rows emit `duplication_presence` and `duplication_count`; putative xenolog burden rows emit `xenolog_presence` and `xenolog_count`. The preferred high-throughput path uses representative feature bins; the legacy global path may fit an isotonic decreasing mapping only when the pooled null is large enough.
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

With matched representative bins, the denominator is the bin-specific null pool size. A bin with 10 representatives and 1000 permutations has 10,000 null draws and an empirical p-value floor of \(1/(1+10000) \approx 10^{-4}\). For highly structured production traits, target at least 10,000 nulls per populated presence bin so tail metrics do not saturate at the empirical floor.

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

For local packed execution, prefer the scheduler-agnostic output-directory
shape:

```bash
python scripts/calibrate.py ... --solver-null-task fit \
  --solver-null-n-chunks 64 \
  --solver-null-chunk-indices 0-63 \
  --solver-null-workers 8 \
  --solver-null-output-dir null_chunks \
  --resume

python scripts/calibrate.py ... --solver-null-task apply \
  --solver-null-input 'null_chunks/chunk*.parquet' \
  --out-prefix calibrated
```

This is the primitive that SLURM, Nextflow, Snakemake, or a local shell wrapper
should call. Packed execution changes how null tasks are scheduled and stored;
it does not change the null definition, representative-bin selection, empirical
mid-p calculation, or final FDR calculation.

Each completed chunk has a sidecar JSON file with the settings hash, chunk
index/count, selected task count, finite row count, worker information, dedup
diagnostics, and output hash. With `--resume`, chunks are skipped only when the
output and metadata validate against the current settings.

## Exact Deduplication

Solver-null fit chunks deduplicate exact response-vector signatures before
running the solver. The signature includes the response vector, finite species
mask, mode, model family, calibration bin, trait hash, phylogenetic covariance
hash, covariate and weight hashes, response transform, and solver settings that
affect `z_beta`.

Deduplication is an execution optimization only. Duplicate signatures are
expanded back into the null shard output, so downstream apply mode sees the same
row weighting it would have seen without deduplication. The null shards expose
`signature_id` and `signature_member_count`; calibrated result rows expose
`dedup_signature` and retain the standard empirical p/q behavior.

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
    },
    "duplication_presence": {
      "mode": "solver_permutation_pooled_isotonic",
      "z_input": "abs_z_score",
      "solver_null_scheme": "fixed_trait_clade",
      "solver_null_binning": "matched",
      "z": [...],
      "p": [...]
    }
  },
  "presence": {"$ref": "modes.presence_absence"},
  "copynumber": {"$ref": "modes.copy_number"}
}
```

The top-level `presence` / `copynumber` aliases keep legacy tooling working, while `modes{}` exposes every raw block for downstream QC. New feature modes are recorded by their exact `test_mode` names. Any fallback path should be treated as a diagnostic aid unless it has been validated against held-out null runs.

## Alternative null modes
- `solver_permutation`: rerun the solver on matched null inputs and calibrate on pooled null solver statistics. This is the preferred current backend.
- `phylo_matched`: auto-select `liability` for binary phenotypes and `rank_match` otherwise. With `--solver-null-binning auto`, this uses representative OG bins.
- `liability`: latent Pagel Gaussian draw thresholded to preserve the exact binary trait prevalence.
- `rank_match`: latent Pagel Gaussian draw whose ranks receive the observed phenotype values, preserving the exact observed value distribution.
- `fixed_trait_clade`: keep the observed phenotype and covariates fixed, then clade-shuffle the orthogroup predictor vectors before rerunning the solver. This is the preferred current scheme for highly structured binary traits when paired with hybrid binning. It is deliberately an \(X_{OG}\)-permutation null rather than a simulated-\(Y\) null because liability-threshold trait simulations can miss evolutionary singularities such as eusociality.
- `pagel`: Pagel-λ phenotype draws. Useful as a building block for future solver-statistic calibration, but not sufficient on its own unless the solver is rerun.
- `iid`: baseline debugging null.
- `clade`: block-wise nulls respecting monophyletic partitions (requires `--species-tree`, `--clade-blocks`).

## Representative OG bins
Matched solver calibration assigns observed features and representative null features to bins before computing empirical mid-p values. Hybrid calibration uses those bins for presence-like modes and pools count-like null z-scores globally:

- Presence-like modes (`presence_absence`, `duplication_presence`, `xenolog_presence`): fixed prevalence bins, controlled by `--solver-presence-bins`.
- Count-like modes (`copy_number`, `duplication_count`, `xenolog_count`): a mean-count by zero-fraction grid, controlled by `--solver-copy-bins`.

Each non-empty bin contributes up to `--solver-reps-per-bin` representative OGs, capped by `--solver-null-ogs`. Per-row output records `calibration_bin`, `calibration_null_pool_size`, `calibration_null_scheme`, and `calibration_null_binning` so downstream QC can find global fallbacks or thin bins.

For final high-structure production runs, use enough representatives and permutations to reach 10,000 nulls per populated presence bin. Example settings are `--solver-null-binning hybrid --solver-reps-per-bin 10 --solver-null-perms 1000` or `--solver-null-binning hybrid --solver-reps-per-bin 5 --solver-null-perms 2000`. Shallow settings are useful for smoke tests, but can make \(\lambda_{90}\) report the p-value floor rather than the biological tail.

Clade shuffles or λ-matched draws can still be useful upstream for generating null phenotypes:
\[
\mathbf{y}^{(b)} = P \mathbf{u}, \quad u_k \sim \mathcal{N}(0,1),
\]
where \(P\) maps species to their monophyletic block index. Optional iid noise with variance \(\tau^2\) adds \(\mathcal{N}(0,\tau^2 I)\) to each draw, after which the solver should be rerun to obtain null test statistics.

!!! warning
    Pooling presence and copy-number nulls leads to QQ distortion. Always calibrate per mode.

!!! note
    Matrix mode (no gene trees) uses the same solver-statistic calibration design as tree and OrthoFinder feature mode, as long as the null reruns match the screening solver path and calibrate each `test_mode` separately.
