# OrthoGLMM Calibration Handoff

This note is intended for statistical review of OrthoGLMM's current calibration
strategy. The package scans orthogroups across species, not genomic loci. Some
file and option names still say `genome_wide` for historical reasons, but the
inference unit is an orthogroup and each orthogroup contributes one or more
association tests.

!!! note "Final standard"
    This handoff is retained for statistical-review context. The locked production standard is summarized in [Calibration QC Standards](calibration-qc-standards.md) and [Publication Methods Notes](publication-methods.md): `solver_permutation` calibration with `fixed_trait_clade` for highly structured binary traits, hybrid binning, and about 10,000 nulls per populated presence bin for final high-structure production runs.

## Short Summary

OrthoGLMM tests whether orthogroup presence/absence or copy number is associated
with a species-level trait while accounting for phylogenetic covariance among
species. The fast production path uses a deterministic ridge/PQL-style solver to
produce effect estimates, standard errors, z statistics, and raw Wald p-values
for each orthogroup and test mode.

Raw solver p-values are often badly miscalibrated because orthogroups are not
independent exchangeable observations and because the finite-sample solver
statistic does not necessarily follow its nominal asymptotic null. We therefore
calibrate p-values after the scan.

The most defensible current calibration is:

```bash
scripts/calibrate.py --calibration-backend solver_permutation
```

This reruns the same deterministic solver on matched null inputs, collects
null solver z statistics per test mode, and maps observed absolute z statistics
to calibrated p-values. The legacy `parametric` backend can produce attractive
lambda values, but it is diagnostic-only because it does not rerun the solver
under the null and therefore compares observed solver statistics to the wrong
null scale.

Current calibrated CSV outputs include:

- `p_value_raw`
- `p_value_calibrated`
- `p_val_calibrated`
- `lambda_gc_raw`
- `lambda_gc_calibrated`
- `ks_d_raw`
- `ks_p_raw`
- `ks_n_raw`
- `ks_d_calibrated`
- `ks_p_calibrated`
- `ks_n_calibrated`
- `fdr`

The calibrator JSON also records per-mode lambda and KS diagnostics.

## Package Goal

The package is designed to answer questions of this form:

> Across a species tree, are orthogroup-level gene features associated with a
> species trait after accounting for shared evolutionary history?

The main orthogroup features are:

- presence/absence: whether a species has any member of an orthogroup
- copy number: how many members of an orthogroup are present in a species
- optional node/clade summaries in the older Bayesian/SVI path

The main trait is a species-level phenotype such as sociality, eusociality,
obligate eusociality, diazotrophy, or another binary/continuous annotation.

## What The Program Does End To End

OrthoGLMM is an orthogroup association scanner. It is not a within-genome GWAS
tool and does not test loci along a chromosome. Instead, it treats each
orthogroup as a gene-family feature observed across species, then asks whether
that feature is associated with a species-level trait after accounting for
phylogenetic relatedness.

The core end-to-end workflow is:

1. Align inputs to a shared species order.
2. Build an analysis bundle containing the phenotype vector, phylogenetic
   relatedness matrix, covariates, and optional PC fallback covariates.
3. Convert each orthogroup to one or more response vectors:
   - binary presence/absence
   - numeric copy number
4. Fit a per-orthogroup phylogenetic GLMM-style association model.
5. Emit raw effect estimates and raw p-values.
6. Calibrate the raw p-values using matched nulls.
7. Rank candidates and generate QQ/lambda/KS diagnostics.
8. Optionally run follow-up candidate verification or older Bayesian/SVI
   deep-dive models.

## Main Inputs

The standard deterministic workflow consumes:

- species list: the canonical species order for all matrices and traits
- phylogenetic relatedness matrix: derived from a species tree and passed
  through the historical `--cov-matrix` / `COV_MATRIX` input
- phenotype table: one or more species-level traits to test
- orthogroup data, either:
  - gene trees per orthogroup, or
  - a family-by-species count matrix
- optional nuisance covariates such as BUSCO, GC, assembly quality, or other
  per-species annotations
- optional species tree for clade-constrained calibration

The count-matrix route is the relevant route for many current production runs.
Gene-tree naming and node-test language exist for older workflows, but the
current scan still boils down to orthogroup-by-species predictors.

## Main Outputs

The deterministic scanner writes one row per orthogroup and test mode. The most
important fields are:

- `orthogroup_id`: orthogroup identifier
- `test_mode`: usually `presence_absence` or `copy_number`
- `beta`: estimated trait effect
- `se` or `se_beta`: estimated standard error
- `z_score`: Wald-style test statistic
- `wald_p`: raw nominal p-value
- `p_value_calibrated` / `p_val_calibrated`: calibrated p-value for inference
- `fdr`: BH FDR based on calibrated p-values
- `lambda_gc_raw` and `lambda_gc_calibrated`: median-inflation diagnostics
- `ks_d_raw` and `ks_d_calibrated`: full-distribution QQ diagnostics

The output name `genome_wide_stats.csv` is historical. For current usage it
should be read as "all orthogroup scan statistics."

## Association Tests

For each orthogroup, the deterministic production path typically runs:

- `presence_absence`: binary feature indicating whether each species has at
  least one gene in the orthogroup
- `copy_number`: count feature indicating how many genes each species has in
  the orthogroup

The same trait is tested against both response modes. Calibration is performed
per mode because presence and copy-number statistics can have very different
null behavior.

## Design Constraints

Several practical issues drive the package design:

- The number of orthogroups can be large, so the production solver must be fast.
- Species are phylogenetically correlated, so iid regression p-values are not
  acceptable.
- Many orthogroups have rare, common, or nearly separated presence patterns,
  which can distort asymptotic Wald p-values.
- Copy-number tests and presence tests do not share the same null distribution.
- A single scalar lambda can look good while QQ shape is still poor, so the
  program must report both median-inflation and full-distribution diagnostics.

## High-Level Architecture

### Production Deterministic Path

The preferred high-throughput path is:

1. `scripts/prepare_data.py`
   - aligns species list, phenotype table, and phylogenetic covariance
   - writes `prep.npz` and `prep_meta.json`
   - estimates Pagel lambda and effective sample size metadata

2. `scripts/run_ridge_solver.py`
   - converts each orthogroup to predictors
   - supports gene-tree input or count-matrix input
   - tests `presence_absence` and `copy_number`
   - writes `genome_wide_stats.csv` and `solver_meta.json`

3. `scripts/calibrate.py`
   - calibrates raw solver statistics
   - preferred backend: `solver_permutation`
   - writes calibrated CSV, top candidates CSV, calibrator JSON, and null
     metadata

4. `orthoglmm.qq_plots`
   - generates QQ plots for raw, empirical, or calibrated p-values
   - reports lambda in plot titles

The one-command wrapper `scripts/run_pipeline.py` runs these steps with current
recommended defaults.

### Retired Bayesian/SVI Path

The older `orthoglmm.pipeline.py` path fit per-orthogroup Bayesian/SVI models
and emitted posterior summaries and node/clade tests. That runner and its
NumPyro helper modules are now removed; the supported production path is the
deterministic solver plus solver-permutation calibration.

### Shared Libraries

- `orthoglmm/solver_core.py`, `orthoglmm/solver_robust.py`, and `orthoglmm/solver_utils.py`: deterministic ridge/PQL solver, design matrices,
  effective sample size utilities, auto-rho helpers.
- `orthoglmm/nulls.py`: Pagel lambda estimation, null phenotype simulation,
  isotonic calibration helpers.
- `orthoglmm/permutation.py`: clade blocks and constrained permutation helpers.
- `orthoglmm/pipeline_io.py`: count-matrix loading and input preparation.
- `orthoglmm/predictors.py`: gene-tree and reconciliation predictor generation.
- `orthoglmm/concat_results.py`: legacy aggregation for older JSON outputs.
- `orthoglmm/qq_plots.py`: QQ plotting and lambda from p-values.

## Mathematical Setup

Let there be \(n\) species. For a trait vector \(x \in \mathbb{R}^n\), a
phylogenetic covariance matrix \(K \in \mathbb{R}^{n \times n}\), and an
orthogroup response \(y_j\), OrthoGLMM fits a model of the rough form

\[
g(\mathbb{E}[y_j]) = \alpha_j + \beta_j x + C\gamma_j + u,
\quad
u \sim \mathcal{N}(0, \sigma^2 K_\rho),
\]

where \(C\) contains optional covariates, \(g\) is the link function, and the
response family depends on test mode:

\[
y_j =
\begin{cases}
\text{presence/absence}, & \text{Bernoulli-like test} \\
\text{copy number}, & \text{Poisson-like count test}.
\end{cases}
\]

The solver reports an estimated effect \(\hat{\beta}_j\), standard error
\(\widehat{\mathrm{se}}(\hat{\beta}_j)\), and Wald statistic

\[
z_j = \frac{\hat{\beta}_j}{\widehat{\mathrm{se}}(\hat{\beta}_j)}.
\]

The nominal raw p-value is derived from the asymptotic normal or chi-square
reference distribution. This raw p-value is what we do not trust without
calibration.

### Phylogenetic Blending and Effective Sample Size

The deterministic solver uses a blended covariance in some workflows:

\[
K_\rho = \rho K + (1-\rho) I.
\]

`--auto-rho` chooses a blend that avoids collapsing the effective sample size
too far while retaining phylogenetic structure. The same rho used in the
screening solver should be used during solver-permutation calibration.

### Pagel Lambda Null Phenotypes

For legacy null simulations, Pagel lambda uses

\[
K_\lambda = \lambda K + (1-\lambda) I,
\quad 0 \le \lambda \le 1,
\]

and simulates null traits from

\[
x^{(b)} \sim \mathcal{N}(0, K_\lambda).
\]

These null phenotypes are useful only if the solver is rerun on them. Comparing
observed solver z statistics directly to simulated phenotype values is not a
valid final calibration.

## Calibration Problem

The raw scan can show severe inflation:

\[
\lambda_{\mathrm{GC}} =
\frac{\mathrm{median}(z_j^2)}
{\mathrm{median}(\chi^2_1)}.
\]

Here \(\mathrm{median}(\chi^2_1) \approx 0.4549364\). Values near 1 are ideal
for a mostly-null calibrated scan. Values much larger than 1 indicate that the
middle of the test statistic distribution is too extreme.

However, lambda only checks the median. A p-value distribution can have
\(\lambda_{\mathrm{GC}} \approx 1\) while still having a badly warped QQ shape.
For that reason the calibrated output also records a Kolmogorov-Smirnov distance
from Uniform(0, 1):

\[
D = \sup_t \left| \hat{F}(t) - t \right|,
\quad 0 \le t \le 1,
\]

where \(\hat{F}\) is the empirical CDF of p-values. Smaller \(D\) is better.
The KS p-value is also recorded, but with very large orthogroup scans it can be
effectively zero even for moderate deviations. The main effect-size diagnostic
is \(D\), not the KS p-value.

## Current Preferred Calibration: Solver Permutation

Command shape:

```bash
python scripts/calibrate.py \
  --genome-wide genome_wide_stats.csv \
  --prep-npz prep.npz \
  --calibration-backend solver_permutation \
  --auto-rho \
  --solver-meta solver_meta.json \
  --solver-null-ogs 400 \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-scheme fixed_trait_clade \
  --solver-null-binning hybrid \
  --solver-null-min-pool 1000 \
  --species-tree species_tree.nwk \
  --count-matrix gene_counts.tsv \
  --out-prefix calibrated
```

The method:

1. Select calibration orthogroups from the observed scan, stratified by
   prevalence and number present.
2. Generate null phenotypes by either iid permutation or within-clade
   constrained permutation.
3. Rerun the same deterministic solver on each selected orthogroup and each
   null phenotype.
4. Pool null solver z statistics separately by test mode.
5. Convert each observed \(|z_j|\) to an empirical mid-p value:

\[
\hat{p}_j =
\frac{1 + \#\{|z^{(b)}| > |z_j|\}
      + 0.5\#\{|z^{(b)}| = |z_j|\}}
     {1 + M},
\]

where \(M\) is the pooled null count for that mode.

6. If the null pool is large enough, fit a monotone isotonic mapping from
   observed \(|z|\) to empirical p-values; otherwise use empirical mid-p values
   directly.

Why this is the most defensible current method:

- It calibrates the actual solver statistic, not an idealized proxy.
- It preserves mode-specific behavior by calibrating presence and copy number
  separately.
- It can use the same rho, ridge, covariates, count matrix, and solver path as
  the real scan.
- Its assumptions are inspectable through null-pool size, lambda, KS D, and QQ
  plots.

Caveats:

- It is computationally expensive. The number of solves is roughly
  `solver_null_ogs * solver_null_perms * number_of_test_modes`.
- A small null pool can make tail p-values coarse and isotonic fits unstable.
- Reusing the same observed scan to choose calibration orthogroups is practical
  but not the same as a fully held-out validation suite.
- Clade permutation may be more biologically appropriate than iid permutation
  for strongly phylogenetic traits, but it is only as good as the clade-block
  construction.
- A good lambda is not enough. Review QQ plots and KS D as well.

## Current Output Diagnostics

Each calibrated row includes per-mode diagnostics repeated across rows:

- `lambda_gc_raw`: median inflation of the raw z or raw p distribution.
- `lambda_gc_calibrated`: median inflation after calibration.
- `ks_d_raw`: KS distance of raw p-values from Uniform(0, 1).
- `ks_d_calibrated`: KS distance of calibrated p-values from Uniform(0, 1).
- `ks_p_raw`, `ks_p_calibrated`: formal KS p-values.
- `ks_n_raw`, `ks_n_calibrated`: number of p-values used in each KS statistic.

The calibrator JSON records the same quantities inside each `modes` entry, e.g.

```json
{
  "modes": {
    "presence_absence": {
      "lambda_gc_raw": 6.3,
      "lambda_gc_calibrated": 1.0,
      "ks_d_raw": 0.54,
      "ks_d_calibrated": 0.04,
      "null_pool_size": 80000
    }
  }
}
```

Interpretation:

- Lambda close to 1 says the middle of the distribution is close to the
  reference expectation.
- KS D close to 0 says the full p-value distribution is close to uniform.
- QQ plots are the final visual sanity check.

## Calibration Methods Inventory

### 1. Solver-Permutation Pooled Nulls

Status: preferred current method.

Implemented in `scripts/calibrate.py --calibration-backend solver_permutation`.

Pros:

- Calibrates the same statistic produced by the production solver.
- Handles presence and copy number separately.
- Supports count-matrix and gene-tree predictor sources.
- Compatible with `--auto-rho`, solver metadata, ridge settings, and clade
  permutation.
- Produces auditable metadata: null counts, lambda, KS, calibration mode.

Cons:

- Expensive.
- Requires access to predictors for the calibration orthogroups.
- Needs enough null solves for stable tails.
- Still benefits from held-out null validation before publication-level claims.

Best use:

- Production inference and collaborator review.

### 2. Parametric Pagel-Lambda Isotonic Calibration

Status: legacy diagnostic-only.

Implemented as `scripts/calibrate.py --calibration-backend parametric`, and this
is still the parser default for backward compatibility. The code emits
`diagnostic_only: true` for this backend.

What it does:

- Estimates Pagel lambda for the trait.
- Simulates many null phenotype values under \(K_\lambda\).
- Normalizes/scales those null values.
- Compares observed solver z statistics to this simulated null pool.
- Fits isotonic p-value calibration.

Pros:

- Fast compared with solver reruns.
- Can make lambda look much better.
- Useful as a rough diagnostic of inflation.
- Historically produced lambda near 1 in some Phoebe outputs.

Cons:

- Statistically mismatched: observed values are solver z statistics, but the
  null pool is not generated by rerunning the solver.
- Can fix median inflation while leaving QQ shape badly distorted.
- Does not capture solver artifacts, predictor distributions, separation,
  ridge behavior, count transform behavior, or orthogroup prevalence effects.

Best use:

- Quick exploratory diagnostic only; not final inference.

### 3. IID Nulls

Status: debugging baseline.

Available as a null mode in the parametric backend and as a phenotype
permutation scheme for solver-permutation calibration.

Pros:

- Simple and fast.
- Useful as a baseline to check whether calibration machinery works.
- Good for smoke tests.

Cons:

- Ignores phylogenetic trait structure.
- Usually not biologically defensible for strongly phylogenetic traits.

Best use:

- Debugging, smoke tests, sensitivity checks.

### 4. Clade-Constrained Nulls

Status: useful option for solver-permutation calibration.

Available via `--solver-null-scheme clade` with `--species-tree`.

Pros:

- Preserves some local phylogenetic/block structure.
- More plausible than iid permutation for clade-structured binary traits.
- Still reruns the solver when used under `solver_permutation`.

Cons:

- Depends on block construction and number of blocks.
- May be too conservative or too liberal depending on trait distribution across
  clades.
- More parameters to explain and validate.

Best use:

- Current bacterial/trait runs where iid shuffling is too exchangeable and a
  species tree is available.

### 5. Old Deterministic Null-Suite Isotonic Calibrator

Status: older workflow, conceptually close to solver-permutation but outside
the current production script.

Found in old workspaces such as `orthoglmm_run` and `phoebe_orthoglmm`.

What it did:

- Select a stratified set of null orthogroups.
- Rerun deterministic ridge solver for many permutations per orthogroup.
- Build a standalone `z_beta -> p` isotonic calibrator from `NULL_*.json`.
- Apply the calibrator later during aggregation.

Pros:

- Reruns the solver, so it is much more defensible than the parametric backend.
- Can use large null suites, e.g. hundreds or thousands of orthogroups and many
  permutations each.
- Leaves auditable `NULL_*.json` files.

Cons:

- Older tooling and file formats.
- Often presence-only.
- Not integrated with current count-matrix production runs.
- Easy to apply a stale calibrator to a mismatched dataset, trait, or solver
  configuration.

Best use:

- Historical comparison and inspiration for larger held-out null suites.

### 6. Legacy SVI Canary Nulls

Status: historical.

Older runs used canary/null permutations inside or near the Bayesian/SVI
pipeline and then built isotonic calibrators from those canary distributions.

Pros:

- Matched the older Bayesian pipeline more closely than pure parametric nulls.
- Useful for candidate-level or historical SVI outputs.

Cons:

- Too slow for modern high-throughput screening.
- Not the production deterministic solver path.
- Harder to compare directly with current ridge/PQL outputs.

Best use:

- Interpreting old SVI artifacts, not new production scans.

## Evidence From Existing Artifacts

Recent artifact inspection showed:

- Some Phoebe calibrated outputs have attractive lambda values near 1 under the
  old Pagel/isotonic calibration.
- Those same outputs can still have large KS D values, meaning lambda was fixed
  while QQ shape remained distorted.
- The old `orthoglmm_run` deterministic/null-suite artifacts show that a
  solver-rerun null-suite design existed, but the visible calibrated outputs do
  not cleanly demonstrate that all modes achieved both good lambda and good QQ.

This is why the current recommendation is not "use whichever method gives
lambda closest to 1." The recommendation is to calibrate the actual solver
statistic, then inspect lambda, KS D, and QQ plots together.

## Practical Recommendations

For new production runs:

1. Use `scripts/run_pipeline.py` or explicitly call
   `scripts/calibrate.py --calibration-backend solver_permutation`.
2. Pass `--auto-rho` and `--solver-meta` so calibration uses the screening
   solver's rho.
3. For highly structured binary traits, prefer
   `--solver-null-scheme fixed_trait_clade --solver-null-binning hybrid`.
   This keeps the observed phenotype fixed and clade-shuffles orthogroup
   predictors before rerunning the solver, then applies matched presence
   calibration and global copy-number calibration.
4. For final high-structure production, target about 10,000 nulls per populated
   presence bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`.
   A small example such as `100 OGs * 25 perms` is operationally useful but can
   saturate tail metrics at the empirical p-value floor.
5. Use liability-threshold or rank-matched phenotype nulls as diagnostics when
   they match the scientific question, but do not substitute them for
   `fixed_trait_clade` on singular binary transitions without A/B validation.
6. Judge calibration by all of:
   - `lambda_gc_calibrated`
   - `lambda_gc_90_calibrated`
   - `ks_d_calibrated`
   - QQ plot shape
   - null pool size
   - representative-bin coverage
   - biological plausibility of the null scheme
7. Treat legacy parametric/Pagel calibration as diagnostic unless independently
   validated against held-out solver-rerun nulls.

## Next Implementation Direction

The current fast path extends `solver_permutation` rather than replacing it.
The strongest practical design is:

1. Generate null phenotypes with the fitted Pagel covariance.
2. For binary traits, threshold latent Gaussian liabilities so every null has
   the exact observed case count.
3. For numeric traits, rank-match the observed phenotype values onto latent
   Gaussian draws so the null preserves the exact observed marginal values.
4. Select representative OGs by prevalence for presence/absence and by
   mean-count x zero-fraction bins for copy number.
5. Rerun the production solver on those representative OGs and null phenotypes.
6. Use empirical mid-p values against each OG's matched bin, with a global
   fallback only when a bin is too thin.
7. Validate this fast binned approximation against the slower global/full
   solver-rerun baseline on a small subset before using it as a production
   default.

## Questions For A Statistical Collaborator

1. Is solver-permutation over selected orthogroups an acceptable calibration
   target for this scan, or should calibration be based on a fully held-out null
   orthogroup suite?
2. For a clade-structured trait, is within-clade permutation a defensible null,
   or should we simulate traits under a fitted phylogenetic threshold/latent
   Gaussian model?
3. Should isotonic calibration be fit on observed scan z values and null-pool
   mid-p values, or should it be fit only on calibration/null orthogroups and
   evaluated on held-out orthogroups?
4. What null-pool size is sufficient for tail inference at the desired p-value
   thresholds?
5. Should p-values be interpreted as calibrated frequentist p-values, or should
   the package report them more cautiously as rank-calibrated screening scores?
6. Are lambda and KS D sufficient routine diagnostics, or should we add other
   summaries such as QQ slope, tail-area diagnostics, pi0 estimates, or binned
   prevalence-specific QQ checks?

## Current Best Defensible Statement

The most defensible current OrthoGLMM calibration is solver-permutation
calibration: rerun the same deterministic solver under empirical null inputs
and calibrate observed statistics against the mode-aware solver-null
distribution. For structured
binary traits, median lambda is descriptive only because the null-shrinkage
paradox can distort the median ratio; KS D, lambda90, QQ morphology, empirical
p-value floor occupancy, and copy-number lambdaGC drive production QC. Legacy
Pagel/parametric isotonic calibration is
useful for diagnostics and historical comparison but is not the preferred basis
for final inference.
