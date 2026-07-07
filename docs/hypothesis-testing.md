# Hypothesis Testing

OrthoGLMM is a calibrated phylogenetic association scan. It tests whether each
orthogroup, HOG, count-matrix feature, or derived feature is associated with a
focal species-level trait after accounting for shared ancestry and optional
covariates.

## Model Orientation

The production solver treats each feature as the response and the trait as the
focal predictor:

```text
feature presence/count ~ trait + phylogeny + covariates
```

For feature \(j\), the focal coefficient is \(\beta_j\). A positive estimate
means the feature is more present, or has higher copy burden, in trait-positive
species after phylogenetic and covariate adjustment. A negative estimate means
the feature is depleted or lower copy in trait-positive species.

This is an enrichment or association test, not a causal proof. Causal claims
require follow-up evidence such as timing, independent transitions, dosage,
specificity, annotation, or sequence-level validation.

## Null And Alternative Hypotheses

For each feature and test mode:

```text
H0: beta_j = 0
```

The focal trait has no association with the feature response after accounting
for phylogeny, covariates, and the mode-specific response model.

```text
H1: beta_j != 0
```

The feature is enriched, depleted, expanded, or reduced in trait-positive
lineages after the same adjustments.

OrthoGLMM uses two-sided tests by default because both enrichment and depletion
are biologically meaningful. Direction is read from the fitted effect estimate
and z statistic.

## Test Modes

Standard orthogroup and HOG scans report separate mode-specific tests:

- `presence_absence`: binary feature presence is modeled with the Bernoulli
  solver path.
- `copy_number`: feature copy burden is rank-inverse-normal transformed and
  modeled with the Gaussian solver path.

Additional derived modes, such as duplication or xenolog burden modes, follow
the same rule: each mode has its own response definition, fitted statistic,
null pool, calibrated p-value, and q-value.

Presence-like and count-like modes are not pooled for inference. Pooling them
distorts the null distribution because sparse binary separation and continuous
copy variation behave differently under phylogenetic regularization.

## Raw Test Statistic

The observed scan estimates an effect \(\hat{\beta}_j\), standard error
\(\widehat{se}(\hat{\beta}_j)\), and Wald-style statistic:

\[
z_j = \frac{\hat{\beta}_j}{\widehat{se}(\hat{\beta}_j)}.
\]

The raw asymptotic Wald p-value is useful diagnostic metadata, but it is not the
final inferential p-value for production runs. In phylogenetic genome scans,
finite sample size, sparse features, clade structure, and regularization can
make nominal Wald p-values miscalibrated.

## Empirical Solver-Null Calibration

Production inference uses solver-rerun empirical calibration:

```bash
--calibration-backend solver_permutation
```

The key principle is that the null distribution must be the null distribution
of the same solver statistic used in the observed scan. Calibration therefore
reruns the deterministic solver under matched null inputs and collects null
\(z\) statistics for each mode.

For highly structured binary traits, the preferred automatic choice with a
species tree is:

```text
solver_null_scheme = fixed_trait_clade
solver_null_binning = hybrid
```

This keeps the observed trait and covariates fixed, clade-shuffles feature
response vectors within monophyletic blocks, reruns the same solver, calibrates
presence-like modes in matched representative bins, and uses a global empirical
pool for copy-like modes.

For less singular trait geometries, `phylo_matched` remains available. It draws
null phenotypes under the fitted phylogenetic covariance and preserves the
trait prevalence or rank structure. The chosen scheme should match the
scientific null for the trait.

## Empirical P-Values

For an observed statistic \(z_j\), OrthoGLMM compares \(|z_j|\) to the matched
solver-null absolute statistics. With null pool size \(N\), greater-than count
\(g_j\), and tie count \(e_j\), the empirical mid-p estimate is:

\[
\hat{p}_j = \frac{1 + g_j + 0.5 e_j}{1 + N}.
\]

The `+1` correction avoids zero p-values. The empirical p-value floor is
\(1/(1+N)\), so final production runs need enough null depth for the intended
tail interpretation. For highly structured binary traits, target about 10,000
null statistics per populated presence bin.

The final per-row inference columns are:

- `empirical_p`: calibrated empirical p-value.
- `empirical_q`: Benjamini-Hochberg FDR q-value computed from calibrated
  empirical p-values.

Legacy calibrated-p columns may be present for compatibility, but production
interpretation should use `empirical_p` and `empirical_q` when emitted.

## Multiple Testing

OrthoGLMM scans many features and modes. Discovery claims should be based on
calibrated q-values, not raw p-values. The default production interpretation is
Benjamini-Hochberg FDR control within the calibrated result table for the run.

Because modes have different response definitions and null distributions, mode
labels and calibration metadata should be kept with downstream result tables.
Do not combine raw p-values across modes before calibration.

## Calibration QC

A run is not ready for biological interpretation just because it emitted
p-values. Production handoff should include:

- mode-specific calibrated QQ plots;
- KS distance \(D\) from Uniform(0, 1), using \(D\), not the formal KS p-value,
  as the distribution-shape metric;
- copy-number median \(\lambda_{GC}\) as the continuous-mode system control;
- tail lambda such as \(\lambda_{90}\);
- empirical p-value floor and floor occupancy;
- the calibration scheme, binning, null counts, and solver settings.

For highly structured binary traits, median \(\lambda_{GC}\) for
presence/absence is descriptive metadata rather than the pass/fail criterion.
The maintained QC policy is described in
[Calibration QC Standards](calibration-qc-standards.md).

## Interpretation

An OrthoGLMM hit means:

```text
This feature is associated with the trait under a calibrated phylogenetic
feature-response model, at the reported empirical p-value and FDR.
```

It does not by itself mean:

```text
This feature caused the trait.
```

Prioritized hits should be followed up with specificity, dosage, temporal
concordance, annotation, independent transitions, sequence evolution, or
experimental evidence depending on the biological question.
