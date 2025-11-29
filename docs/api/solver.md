# Solver API

The deterministic solver lives in `orthoglmm.solver`. Import it when you need programmatic access instead of the CLI.

```python
from orthoglmm.solver import assemble_design_matrix, solve_glmm_robust
```

## `assemble_design_matrix`
- Inputs: phenotype vector, BUSCO completeness array (optional), extra covariates.
- Outputs: standardized predictors suitable for the solver plus metadata (means, scales).

Phenotype scaling: \(\tilde{y} = (y - \bar{y}) / (\mathrm{sd}(y) + 10^{-8})\). BUSCO/covariates share the same transform so the Hessian remains well-conditioned.

## `solve_glmm_robust`
Arguments (abridged):
- `x_pheno`: standardized phenotype (n × 1).
- `y_vec`: predictor vector for presence or copy-number.
- `phylo_cov`: covariance matrix.
- `covariates`: extra regressors.
- `weights`: optional bridge weights.
- `family`: `"bernoulli"` or `"poisson"` (future NB/ZINB extensions live in the Bayesian path).
- `ridge_lambda`: L2 penalty.
- `neff_threshold`: fallback threshold for PC-based regularization.
- `rho_blend`: blends Σ with identity: \(\Sigma' = (1-\rho)\Sigma + \rho I\).

Returns a dict with `beta`, `se_beta`, `z_beta`, `wald_p`, `n_eff`, `rho_used`, and convergence diagnostics. See `scripts/run_ridge_solver.py` for orchestration and batching.

### Mathematical outline
We optimize the penalized log-likelihood
\[
\mathcal{L}(\beta) = \sum_{i=1}^{n} \left[y_i \eta_i - b(\eta_i)\right] - \frac{\lambda}{2}\Vert\beta\Vert_2^2,
\]
where \(\eta = X\beta\) and \(b(\cdot)\) is the cumulant function for Bernoulli/Poisson families. Newton updates solve
\[
H \Delta = g, \quad H = X^\top W X + \lambda I, \quad g = X^\top (y - \mu) - \lambda \beta,
\]
with weights \(W\) derived from the variance function. The Laplace (deterministic) approximation provides standard errors via
\[
\mathrm{Var}(\hat{\beta}) \approx H^{-1}.
\]
Effective sample size is estimated by comparing the diagonal of the hat matrix to a ridge-adjusted identity, triggering PCA fallback when \(n_{\text{eff}}\) is too small.

## Laplace approximation summary
For each orthogroup/mode we optimize
\[
\ell(\beta) = \log p(y \mid X, \beta, \Sigma) - \frac{\lambda}{2}\Vert\beta\Vert_2^2,
\]
using Newton-CG with Hessian-based standard errors. Per-mode z-scores feed into the calibrator described in [Nulls & Calibration](../nulls-and-calibration.md).

!!! info
    A full derivation (including Hessian construction and damping) will be ported from `deterministic_glmm_solver.md` in a later docs pass.
