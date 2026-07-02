# Solver API

The deterministic solver is split across focused modules. Import the function you need directly when you need programmatic access instead of the CLI.

```python
from orthoglmm.solver_robust import solve_glmm_robust
from orthoglmm.solver_utils import (
    assemble_design_matrix,
    calculate_neff_from_cov,
    find_optimal_rho,
)
```

## `assemble_design_matrix`
- Inputs: phenotype vector, BUSCO completeness array (optional), extra covariates.
- Outputs: standardized predictors suitable for the solver plus metadata (means, scales).

Phenotype scaling: \(\tilde{y} = (y - \bar{y}) / (\mathrm{sd}(y) + 10^{-8})\). BUSCO/covariates share the same transform so the Hessian remains well-conditioned.

## `solve_glmm_robust`
Arguments (abridged):
- `x_pheno`: standardized phenotype (n × 1).
- `y_vec`: orthogroup/feature response vector for presence or copy-number.
- `phylo_cov`: covariance matrix.
- `covariates`: extra regressors.
- `weights`: optional bridge weights.
- `family`: `"bernoulli"` or `"poisson"`.
- `ridge_lambda`: L2 penalty on fixed effects.
- `neff_threshold`: fallback threshold for PC-based regularization.
- `rho_blend`: blends Σ with identity: \(\Sigma' = (1-\rho)\Sigma + \rho I\).

Returns a dict with `beta`, `se_beta`, `z_beta`, `wald_p`, `n_eff`, `rho_used`, and convergence diagnostics.

## Production mode strategy

The deterministic production path is intentionally hybrid by test mode.

- Presence/absence uses the Bernoulli solver path with the orthogroup/feature presence vector as the response and the trait as the focal predictor. The focal trait effect uses a soft prior (`focal_ridge_lambda = 1e-4`) rather than the main covariate ridge penalty, which prevents true separated binary response signals from being erased by regularization.
- Copy-number uses rank-inverse-normal transformation (RINT) and then fits the transformed response as Gaussian. In this mode the blended kinship matrix is converted to a correlation matrix, and the Gaussian objective includes a variance clamp penalty that discourages random-effect variance blow-up on flat likelihood surfaces.

These choices are part of the calibrated architecture. Changing focal penalties, RINT behavior, covariance normalization, or the Gaussian variance clamp changes the null distribution and requires rerunning empirical calibration benchmarks.

Exact Bernoulli fits can use `SolverOptions.firth_policy`:

- `always`: legacy behavior; run Firth fixed-effect refit for every Bernoulli exact model.
- `auto`: run Firth only for sparse, separated, nonfinite, or poorly converged rows.
- `never`: skip Firth refit.

`SolverOptions.pql_reuse_newton_hessian` reuses the dense PQL Hessian across damping attempts within one Newton step. `SolverOptions.firth_padded_design` keeps the Firth design shape fixed and masks unused rows with zero weight, which reduces repeated compilation for padded scans.

### Tiered fallback logic

`solve_glmm_robust` uses four fallback tiers:

1. **High-rho shortcut**: if ρ ≥ 0.85, use ridge GLM directly (observations are near-independent).
2. **Low n_eff fallback**: compute n_eff from the blended covariance. If n_eff < threshold, fall back to PC-based ridge GLM using leading eigenvectors of P as covariates.
3. **Full PQL/Laplace GLMM**: Cholesky-decompose the blended covariance and fit the phylogenetic model.
4. **PQL failure fallback**: if PQL fails to converge, fall back to ridge GLM with diagnostic message.

## `find_optimal_rho`
Binary search for the minimum ρ ∈ [0, 1] such that n_eff(P_blend(ρ)) ≥ target_neff.

```python
rho = find_optimal_rho(phylo_cov, target_neff=15.0, iters=12)
```

Returns 0.0 if no blending is needed, or 1.0 if even full independence doesn't meet the target (n < target).

## `calculate_neff_from_cov`
Compute the effective sample size:

\[
n_{\text{eff}} = \mathbf{1}^T P^{-1} \mathbf{1}
\]

Computed via Cholesky triangular solves (forward + backward substitution) for numerical stability.

---

## Mathematical Derivation

### Loss function

The solver minimizes the negative penalized log-posterior over parameters θ = (α, β, γ, log σ, u_raw):

\[
\begin{aligned}
\mathcal{L}(\theta) = -\Bigl[
&\sum_{i=1}^{n} w_i \, \ell_i(\eta_i, y_i)
+ \log p(u_{\text{raw}}) \\
&+ \log p(\beta) + \log p(\gamma) + \log p(\sigma)
\Bigr].
\end{aligned}
\]

where:
- \(\eta_i = \alpha + \beta \, x_i + \sum_j \gamma_j \, c_{ij} + \sigma \cdot (L' \, u_{\text{raw}})_i\)
- \(w_i\) are observation weights (bridge weights when available)

**Observation log-likelihoods:**

Let \(\operatorname{sp}(t) = \operatorname{softplus}(t)\).

- Bernoulli:

\[
\ell_i(\eta, y) =
-y\,\operatorname{sp}(-\eta)
-(1-y)\operatorname{sp}(\eta).
\]

- Poisson:

\[
\begin{aligned}
\ell_i(\eta, y) =
&y\log(\exp(\eta) + 10^{-12}) \\
&- \exp(\eta) - \log\Gamma(y+1).
\end{aligned}
\]

- Gaussian:

\[
\ell_i(\eta, y) = -\tfrac{1}{2}(y - \eta)^2.
\]

**Priors (L2 penalties):**

\[
\log p(u_{\text{raw}}) =
-\tfrac{1}{2}\sum_i u_{\text{raw},i}^2
\]

\[
\log p(\beta) =
-\tfrac{\lambda_{\text{focal}}}{2}\beta^2
\]

\[
\log p(\gamma) =
-\tfrac{\lambda_{\text{cov}}}{2}\|\gamma\|^2
\]

\[
\log p(\sigma) =
-\tfrac{1}{2}(\log\sigma)^2
\]

### PQL iteration (Bernoulli)

For non-Gaussian families, the solver iterates PQL working-response updates (Breslow & Clayton, 1993):

1. Compute \(\mu_i = \text{sigmoid}(\eta_i)\), clipped to \([10^{-5},\, 1-10^{-5}]\)
2. Working weights: \(w_i^{(\text{pql})} = \text{clip}(\mu_i(1-\mu_i),\, 10^{-3},\, 0.25)\)
3. Working response: \(z_i = \eta_i + (y_i - \mu_i) / w_i^{(\text{pql})}\)
4. Refit the Gaussian GLMM on \((z, w \cdot w^{(\text{pql})})\)
5. Repeat until convergence

### RINT transformation (count data)

Poisson/count responses are rank-inverse-normal transformed before fitting:

\[
\text{RINT}(y)_i = \Phi^{-1}\!\left(\frac{R_i + 1 - c}{n + 1 - 2c}\right)
\]

where \(R_i\) is the average rank of \(y_i\) (handling ties), \(c = 0.375\) (Blom correction), and \(\Phi^{-1}\) is the standard normal quantile. The transformed response is fitted as Gaussian.

### Firth bias correction

For small-sample Bernoulli models, the solver applies Firth's penalized likelihood:

\[
\ell_{\text{Firth}}(\beta) = \ell(\beta) + \tfrac{1}{2}\log\det\mathcal{I}(\beta) - \tfrac{\lambda}{2}\sum_k \beta_k^2
\]

where \(\mathcal{I}(\beta) = X^T \text{diag}(V) \, X\) is the Fisher information and \(V_i = \text{clip}(\mu_i(1-\mu_i), 10^{-9}, 0.25)\). Optimized via Newton-Raphson with adaptive damping and jitter escalation on failure.

### Variance of β (Hessian)

Standard errors use three fallback tiers:

**Tier 1 — Full Hessian:**
\[
\text{Var}(\hat{\beta}) = [H^{-1}]_{1,1}, \quad H = \nabla^2\mathcal{L}(\hat{\theta}) + \lambda_{\text{jitter}} I
\]

Computed via Cholesky decomposition and `cho_solve` for numerical stability.

**Tier 2 — Schur complement** (marginal variance after profiling out random effects):

Partition the Hessian into fixed-effects block (α, β, γ) and random-effects block (log σ, u_raw):

\[
H = \begin{pmatrix} H_{ff} & H_{fr} \\ H_{rf} & H_{rr} \end{pmatrix}
\]

The Schur complement gives the marginal Hessian of fixed effects:

\[
S = H_{ff} - H_{fr} \, H_{rr}^{-1} \, H_{rf}
\]

\[
\text{Var}(\hat{\beta}) = [S^{-1}]_{1,1}
\]

The block split uses `n_fixed = 2 + n_covariates` to correctly handle models with covariates.

**Tier 3 — Finite difference:**
\[
f''(\hat{\beta}) \approx \frac{f(\hat{\beta}+\epsilon) - 2f(\hat{\beta}) + f(\hat{\beta}-\epsilon)}{\epsilon^2}, \quad \text{Var}(\hat{\beta}) = \frac{1}{f''(\hat{\beta})}
\]

### Wald test

\[
z_\beta = \frac{\hat{\beta}}{\text{SE}(\hat{\beta})}, \quad p = 2\,\Phi(-|z_\beta|)
\]

These raw p-values must be calibrated via `scripts/calibrate.py --calibration-backend solver_permutation`. See [Nulls & Calibration](../nulls-and-calibration.md).
