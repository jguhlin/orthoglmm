# Calibration QC Standards

Date: May 26, 2026

This page defines the production calibration and quality-control standard for OrthoGLMM deterministic association scans. It supersedes older guidance that treated median genomic-control lambda as the primary pass/fail metric for every test mode.

## Executive Summary

The locked production architecture is the deterministic hybrid solver plus empirical `fixed_trait_clade` calibration. Presence/absence and copy-number modes are calibrated separately because binary separation and continuous count variation interact differently with phylogenetic penalties.

For highly structured evolutionary transitions such as eusociality, parasitism, or endosymbiosis, a heavy calibrated tail can be real biology rather than a calibration failure. In these cases, KS D is the primary health metric for the calibrated p-value distribution, copy-number median \(\lambda_{GC}\) is the system-control metric, and \(\lambda_{90}\) is interpreted as a tail-load descriptor rather than a universal pass/fail gate.

## Locked Architecture

These mechanisms are the maintained production foundation and should not be changed without explicit A/B calibration benchmarks.

- Presence/absence mode uses the Bernoulli solver path with the orthogroup/feature presence vector as the response and the trait as the focal predictor. The nearly unpenalized focal trait effect (`focal_ridge_lambda = 1e-4`) keeps sparse or separated binary response signals from being crushed by the ridge/PQL penalty.
- Copy-number mode uses rank-inverse-normal transformation (RINT), then fits the transformed response with the Gaussian solver path. The Gaussian path correlation-normalizes the kinship matrix and applies a variance clamp penalty to prevent random-effect variance from absorbing flat likelihood surfaces.
- Calibration uses `fixed_trait_clade` for highly structured binary traits: phenotype and covariates are held fixed, while orthogroup response vectors are clade-shuffled before rerunning the same deterministic solver.
- Representative calibration is stratified by mode: prevalence bins for presence/absence, and mean-count by sparsity bins for copy-number.
- Highly structured production traits should target 10,000 nulls per bin, for example `10` representatives per bin times `1000` permutations, or `5` representatives times `2000` permutations. This pushes the empirical p-value floor to approximately \(10^{-4}\) and prevents \(\lambda_{90}\) from saturating at the 500-null plateau.

## Scientific Defense: The Null-Shrinkage Paradox

In phylogenetic comparative GWAS, standard median genomic control, \(\lambda_{GC}\), is not a valid calibration-health metric for highly structured binary presence/absence traits evaluated with penalized solvers such as ridge or PQL.

For traits with severe phylogenetic collinearity, such as eusociality, observed test statistics are driven by blocky clade-specific gene presence. The strongest current null for these traits is `fixed_trait_clade`: keep the observed phenotype and covariates fixed, then shuffle orthogroup response vectors within clades.

That null preserves the trait geometry, but it breaks the most severe feature-response collinearity with the trait. When the penalized solver evaluates these jagged null response vectors against the blocky phenotype, the ridge penalty often shrinks null coefficients toward zero. The median null statistic can therefore become artificially small. Any median-ratio metric then reports apparent inflation even when the discovery tail is controlled.

This is the null-shrinkage paradox: a high binary-trait median \(\lambda_{GC}\) can be a mathematical artifact of regularization under structured permutations, not evidence of failed Type I error control.

## Deprecated Metric

Do not use standard median \(\lambda_{GC}\) as the pass/fail criterion for presence/absence calibration.

If a reviewer or collaborator flags high median \(\lambda_{GC}\) for a highly structured binary trait, report the null-shrinkage mechanism above and evaluate the run with tail-centric metrics instead.

Median \(\lambda_{GC}\) remains useful for copy-number mode because copy-number is rank-inverse-normal transformed and behaves as a continuous response in the deterministic solver path.

## Required QC Metrics

Use these four checks before handing a production run to biological interpretation.

### 1. Tail Inflation: \(\lambda_{90}\)

Definition: genomic-control lambda computed as the 90th percentile of observed chi-square statistics divided by the 90th percentile of a \(\chi^2_1\) distribution:

\[
\lambda_{90} = \frac{Q_{0.90}(\chi^2_{obs})}{Q_{0.90}(\chi^2_1)}.
\]

Targets:

- Standard traits: \(1.0 \le \lambda_{90} \le 1.5\).
- Whole-genome transitions: \(\lambda_{90}\) may naturally sit in the \(2.0\) to \(3.5\) range if KS D remains low and the QQ plot shows a resolved bulk plus a biological tail.

Rationale: GWAS discovery happens in the tail. \(\lambda_{90}\) evaluates whether plausible discoveries are controlled while avoiding the over-penalized median of binary null fits.

For whole-genome transitions, the 90th percentile can fall inside the true signal wave. In that setting, a high \(\lambda_{90}\) is not automatically a pipeline error; it can indicate that more than 5-10% of orthogroups track the same evolutionary transition. Check the empirical p-value floor before interpreting the number. If more than 10% of rows are at the floor, \(\lambda_{90}\) is resolution-limited; increase null depth. If \(\lambda_{90}\) is below the floor-implied ceiling but remains high, treat it as a heavy-tail signal and interpret alongside KS D and QQ morphology.

### 2. Distribution Shape: KS D

Definition: Kolmogorov-Smirnov distance from Uniform(0, 1). Use the distance \(D\), not the KS p-value, because production scans are large enough that tiny harmless deviations can produce vanishing p-values.

Target: \(D < 0.20\) for production handoff.

Legacy tolerance bands were looser for binary presence/absence and stricter for copy-number. The final standard uses \(D < 0.20\) as the primary cross-mode threshold because it captures whether the calibrated p-value distribution is close enough to Uniform(0, 1) for FDR control while allowing real heavy tails in whole-genome transitions.

Rationale: KS D catches large plateaus and distribution bowing that can distort FDR.

### 3. System Control: Copy-Number \(\lambda_{GC}\)

Definition: standard median \(\lambda_{GC}\), evaluated only on copy-number mode.

Target: \(0.8 \le \lambda_{GC} \le 1.5\).

Rationale: copy-number mode is the system control for the solver, kinship matrix, and permutation machinery. If copy-number median lambda is badly inflated or deflated, investigate the run even if presence/absence tail metrics look acceptable.

### 4. Visual Check: Sag-and-Hug QQ

Inspect mode-specific calibrated QQ plots.

Expected morphology:

- Sag: the curve may sag below the diagonal around the median. This is expected for structured binary traits.
- Hug: the curve should return toward the diagonal in the high-significance tail.
- Lift: the extreme tail may lift from the diagonal if real biological discoveries are present.
- Plateau: a horizontal top plateau means the empirical p-value floor has been reached. Report the floor and the fraction of rows at the floor; increase null depth if the plateau occupies the percentile used by the tail metric.

The QQ plot title should include at least \(\lambda_{90}\) and KS D. Median \(\lambda_{GC}\) may also be shown, but it is not the binary-trait pass/fail criterion.

## Required Deliverables

Every production calibration handoff must include these artifacts.

### Data Artifacts

- `calibrated_genome_wide_stats.csv`: raw p-values, calibrated p-values, calibrated FDR, per-mode lambda, tail lambda, and KS columns.
- `calibrated_calibrator.json`: calibration backend, null scheme such as `fixed_trait_clade`, null binning, number of representative OGs, number of permutations, null pool sizes, \(\lambda_{GC}\), \(\lambda_{90}\), and KS D for each mode.
- `recalibration_qc_summary.csv` or equivalent summary table for multi-run production batches.

### Visual Results

- `qq/qq_presence_iso.png`
- `qq/qq_copynumber_iso.png`

The plots must include the expected diagonal and show \(\lambda_{90}\) and KS D in the title or subtitle.

### Analysis Sign-Off

The analyst must provide a concise QC block:

```text
[ ] Copy-number lambdaGC is within [0.8, 1.5]. Value: X.XX
[ ] KS D is < 0.20 for each calibrated mode. Presence/absence: X.XX; copy-number: X.XX
[ ] Presence/absence lambda90 is interpreted for the trait class. Value: X.XX; class: standard / whole-genome transition
[ ] Empirical p-value floor and floor occupancy are reported. Floor: X.XXe-Y; occupancy: X.X%
[ ] QQ plots show acceptable sag-and-hug morphology, with any floor plateau documented.
Conclusion: certified / not certified for biological interpretation.
```

If a metric fails, the handoff must state whether the failure is a known null-resolution/null-shrinkage artifact or a true blocker.

## Current Recommended Binary-Trait Calibration

For highly structured binary traits, prefer:

```bash
python scripts/calibrate.py \
  --calibration-backend solver_permutation \
  --solver-null-scheme fixed_trait_clade \
  --solver-null-binning hybrid \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-min-pool 1000
```

This gives 10,000 nulls per populated representative presence bin. Hybrid binning keeps presence/absence matched by prevalence and pools copy-number null z-scores globally. The effective `solver_null_ogs` is the number of selected representatives across bins and modes; set it high enough that `--solver-reps-per-bin` can be satisfied in each non-empty bin.

For exploratory runs or compute-constrained diagnostics, 500 nulls per bin is acceptable, but repeated \(\lambda_{90}\) values near 3.53 usually indicate finite-null resolution saturation:

\[
p_{min} = \frac{1}{501} \approx 0.001996,\quad
\lambda_{90,floor} = \frac{\chi^2_1(1-p_{min})}{\chi^2_1(0.90)} \approx 3.53.
\]

Do not enable `--solver-representative-min-raw-p` by default for singular binary traits. In the Phoebe eusociality diagnostics, p-neutral representative filtering produced narrower nulls and worse calibration because p-neutral OGs did not share the pathological phylogenetic geometry of the structured scan.

## Interpreting Heavy Tails

For whole-genome transitions, a calibrated tail with \(\lambda_{90} > 2.0\), low KS D, and a documented empirical floor is interpreted as a broad biological signal. It means many orthogroups share the same phylogenetic transition geometry. In the Phoebe `no_alt_eusocial` deep diagnostic, 10,000 nulls per bin reduced KS D to approximately 0.13 in both modes while about 7-8% of valid rows still hit the \(10^{-4}\) empirical floor. That result supports calibrated FDR control for the bulk distribution while documenting a real heavy tail around the eusocial transition.
