# Elastic Branch Lengths for OrthoGLMM

## Overview

The elastic branch length feature allows OrthoGLMM to learn branch-specific scalars that stretch or shrink the phylogenetic tree to better fit trait data. This is an experimental feature that enables:

- **Adaptive phylogenies** - The tree structure adapts to heterogeneous evolutionary rates across lineages
- **Lineage-specific effects** - Identify clades with atypical trait evolution patterns
- **Better model fit** - When the fixed phylogenetic covariance doesn't match trait evolution

## What Are Elastic Branch Lengths?

In a standard GLMM, the phylogenetic covariance matrix **P** is fixed - computed once from the species tree and never changed. This assumes the tree accurately captures all phylogenetic relationships.

**Elastic branch lengths** relax this assumption by introducing learnable parameters θᵢ for each branch i:

```
stretched_lengthᵢ = original_lengthᵢ × exp(θᵢ)
```

Where:
- θᵢ > 0: Branch is stretched (longer = slower evolution than expected)
- θᵢ ≈ 0: Branch unchanged
- θᵢ < 0: Branch is shrunk (shorter = faster evolution than expected)

An L2 penalty prevents overfitting: `penalty = λ × Σ θᵢ²`

## When Should You Use This?

### ✅ Good Use Cases

1. **Heterogeneous evolutionary rates** - Some lineages evolve faster/slower than the tree suggests
2. **Tree misspecification** - Branch lengths don't perfectly match trait evolution
3. **Adaptive radiation** - Rapid trait evolution in specific clades
4. **Exploratory analysis** - Identify which lineages have atypical patterns

### ❌ Not Recommended For

1. **Production analysis** - This is experimental; use the standard solver for confirmed results
2. **Small datasets** - Not enough signal to learn ~1000 branch parameters
3. **Well-specified trees** - If your fixed tree works well, elastic branches won't help much
4. **Primary analysis** - Elastic branches should supplement, not replace, standard analysis

## Quick Start

### Installation

The elastic branch length feature is included with OrthoGLMM. No additional dependencies required.

### Python API

```python
from orthoglmm.elastic_phylo import ElasticPhyloKernel
from orthoglmm.solver_elastic import fit_glmm_laplace_elastic
import numpy as np

# 1. Create elastic kernel from species tree
kernel = ElasticPhyloKernel("species_tree.nwk")
print(f"Tree has {kernel.n_nodes} nodes and {kernel.n_branches} branches")

# 2. Fit model with elastic branches
result = fit_glmm_laplace_elastic(
    x_pheno=gene_presence,      # Gene presence/absence (n_samples,)
    y=trait,                    # Binary trait (n_samples,)
    elastic_kernel=kernel,
    branch_penalty_weight=0.1,   # L2 regularization strength
    family="bernoulli",
)

# 3. Examine results
print(f"Beta (gene-trait association): {result.beta:.4f}")
print(f"Z-score: {result.z:.4f}")
print(f"P-value: {result.p:.4e}")
print(f"Converged: {result.converged}")

# 4. Examine branch stretching
print(f"\nBranch stretching summary:")
print(f"  Branches stretched: {result.branch_summary['n_stretched']}")
print(f"  Branches shrunk: {result.branch_summary['n_shrunk']}")
print(f"  Mean |stretch-1|: {result.branch_summary['mean_abs_stretch']:.4f}")
print(f"  Max stretch factor: {result.branch_summary['max_stretch']:.2f}x")
print(f"  Min stretch factor: {result.branch_summary['min_stretch']:.2f}x")

# 5. Get individual branch stretch factors
stretch_factors = np.array(result.branch_stretch_factors)
print(f"\nFirst 10 branch stretch factors: {stretch_factors[:10]}")
```

### CLI Usage

```bash
# Run elastic solver across all gene trees
pixi run python scripts/run_elastic_solver.py \
  --prep-npz data/prep_bundle.npz \
  --species-tree data/species_tree.nwk \
  --tree-glob "gene_trees/*_tree.txt" \
  --branch-penalty 0.1 \
  --out-csv elastic_results.csv \
  --save-branch-scalars
```

**Output files:**
- `elastic_results.csv` - Genome-wide statistics with elastic-specific columns:
  - `n_branches_stretched`, `n_branches_shrunk`
  - `mean_abs_stretch`, `max_stretch_factor`, `min_stretch_factor`
  - `rms_stretch`
- `branch_scalars.parquet` - Learned scalars for each orthogroup (if `--save-branch-scalars`)
- `elastic_solver_meta.json` - Metadata (tree info, penalty weight, etc.)

### Visualization

```bash
# Visualize elastic tree with stretched branches highlighted
pixi run python analysis/visualize_node_effects.py \
  --results elastic_results.json \
  --gene_tree gene_tree.nwk \
  --outdir plots/ \
  --elastic-branch-scalars branch_scalars.parquet \
  --elastic-color-threshold 0.1 \
  --elastic-width-scale 5.0
```

**Output:**
- `plots/elastic_tree.png` - Tree with branch widths proportional to stretch:
  - **Red branches**: Stretched (slower evolution)
  - **Teal branches**: Shrunk (faster evolution)
  - **Gray branches**: Unchanged

## Hyperparameter Tuning

### Branch Penalty Weight (`branch_penalty_weight`)

Controls how much the tree can deviate from its original form.

| Value | Effect | Use Case |
|-------|--------|----------|
| **0.01** | Tree can change a lot | Exploratory, large datasets |
| **0.1** (default) | Moderate stretching | Most analyses |
| **0.5** | Conservative stretching | Small datasets |
| **1.0** | Minimal stretching | Very conservative |

**How to tune:**

```python
# Cross-validation approach
penalties = [0.01, 0.05, 0.1, 0.2, 0.5]
best_penalty = None
best_likelihood = -np.inf

for penalty in penalties:
    result = fit_glmm_laplace_elastic(
        x_pheno, y, kernel,
        branch_penalty_weight=penalty,
        family="bernoulli",
    )
    # Compare likelihoods (lower is better for loss)
    if result.fun < best_likelihood:
        best_likelihood = result.fun
        best_penalty = penalty

print(f"Best penalty: {best_penalty}")
```

**Rule of thumb:**
- Start with 0.1 (default)
- Increase if many branches are stretched (>20%)
- Decrease if almost no stretching occurs (<5%)

### Convergence Issues?

If the elastic solver fails to converge:

1. **Increase branch penalty** - Try 0.5 or 1.0
2. **Use standard solver first** - Initialize with `fit_glmm_laplace`, then use elastic
3. **Check your data** - Ensure `n_samples > n_branches`
4. **Reduce complexity** - Remove covariates, test with simpler model

```python
# Strategy: Start with standard solver
from orthoglmm.solver_core import fit_glmm_laplace

# Get initial estimates with fixed tree
result_fixed = fit_glmm_laplace(x_pheno, y, L_phylo, family="bernoulli")

# Then try elastic (may converge better)
result_elastic = fit_glmm_laplace_elastic(x_pheno, y, kernel, family="bernoulli")
```

## Interpreting Results

### Branch Stretch Factors

The stretch factor `exp(θᵢ)` tells you how much each branch changed:

| Stretch Factor | Interpretation |
|----------------|----------------|
| **> 2.0** | Branch doubled in length (much slower evolution) |
| **1.2 - 2.0** | Moderately stretched |
| **0.8 - 1.2** | Essentially unchanged |
| **0.5 - 0.8** | Moderately shrunk |
| **< 0.5** | Branch halved (much faster evolution) |

### Summary Statistics

```python
summary = result.branch_summary

# How many branches changed significantly?
n_changed = summary['n_stretched'] + summary['n_shrunk']
pct_changed = 100 * n_changed / summary['n_branches']
print(f"{pct_changed:.1f}% of branches changed significantly")

# How much did the tree change overall?
print(f"Mean absolute stretch: {summary['mean_abs_stretch']:.4f}")
print(f"RMS stretch: {summary['rms_stretch']:.4f}")

# Most extreme changes
print(f"Max stretch: {summary['max_stretch']:.2f}x")
print(f"Min stretch: {summary['min_stretch']:.2f}x")
```

### Comparing Elastic vs Fixed Tree

```python
# Fit both models
result_fixed = fit_glmm_laplace(x_pheno, y, L_phylo, family="bernoulli")
result_elastic = fit_glmm_laplace_elastic(x_pheno, y, kernel, family="bernoulli")

# Compare fit (lower loss = better fit)
print(f"Fixed tree loss: {result_fixed.fun:.4f}")
print(f"Elastic tree loss: {result_elastic.fun:.4f}")

# Compare parameter estimates
print(f"\nFixed tree beta: {result_fixed.beta:.4f}")
print(f"Elastic tree beta: {result_elastic.beta:.4f}")

# Likelihood ratio test (if applicable)
if result_fixed.converged and result_elastic.converged:
    lr_stat = result_fixed.fun - result_elastic.fun
    from scipy.stats import chi2
    p_lr = 1 - chi2.cdf(2 * lr_stat, df=kernel.n_branches)
    print(f"\nLR test p-value: {p_lr:.4e}")
```

## Examples

### Example 1: Identify Atypical Lineages

```python
# Find which branches are most stretched
stretch_factors = np.array(result.branch_stretch_factors)

# Top 5 stretched branches
top_stretched_idx = np.argsort(stretch_factors)[-5:]
print("Most stretched branches:")
for idx in top_stretched_idx:
    print(f"  Branch {idx}: {stretch_factors[idx]:.2f}x")

# Bottom 5 shrunk branches
top_shrunk_idx = np.argsort(stretch_factors)[:5]
print("\nMost shrunk branches:")
for idx in top_shrunk_idx:
    print(f"  Branch {idx}: {stretch_factors[idx]:.2f}x")
```

### Example 2: Simulate and Recover

```python
# Simulate data with known branch stretching
from orthoglmm.elastic_phylo import ElasticPhyloKernel
import numpy as np

kernel = ElasticPhyloKernel("species_tree.nwk")

# Create true stretching pattern (stretch first 20% of branches)
true_scalars = np.zeros(kernel.n_branches)
n_stretch = int(0.2 * kernel.n_branches)
true_scalars[:n_stretch] = 0.3  # Stretch by exp(0.3) ≈ 1.35

# Get stretched covariance
P_stretched = kernel.compute_covariance(true_scalars)

# Simulate trait under stretched tree
from scipy.stats import multivariate_normal
latent = multivariate_normal.rvs(cov=np.array(P_stretched))
y_binary = (latent > np.median(latent)).astype(int)

# Now fit elastic model and recover scalars
result = fit_glmm_laplace_elastic(
    x_pheno=np.ones(len(y_binary)),  # Intercept-only
    y=y_binary,
    elastic_kernel=kernel,
    branch_penalty_weight=0.1,
    family="bernoulli",
)

# Check recovery
learned_scalars = np.array(result.branch_scalars)
correlation = np.corrcoef(true_scalars, learned_scalars)[0, 1]
print(f"Correlation between true and learned scalars: {correlation:.3f}")
```

### Example 3: Visualization Pipeline

```python
# Complete pipeline: fit → save → visualize
import pandas as pd

# 1. Fit model
result = fit_glmm_laplace_elastic(x_pheno, y, kernel, family="bernoulli")

# 2. Save branch scalars
branch_data = pd.DataFrame({
    "branch_index": np.arange(len(result.branch_scalars)),
    "log_scalars": result.branch_scalars,
    "stretch_factors": result.branch_stretch_factors,
})
branch_data.to_parquet("branch_scalars.parquet", index=False)

# 3. Visualize (via CLI)
# In shell:
# python analysis/visualize_node_effects.py \
#   --results results.json \
#   --gene_tree tree.nwk \
#   --outdir plots/ \
#   --elastic-branch-scalars branch_scalars.parquet
```

## Performance Considerations

### Computational Cost

Elastic solver adds ~1000 parameters (one per branch) to the optimization:

| Metric | Fixed Tree | Elastic Tree |
|--------|------------|--------------|
| **Parameters** | ~5 (α, β, γ, σ, u) | ~1005 (+ branch scalars) |
| **Time per fit** | ~0.1-1 sec | ~0.5-5 sec |
| **Memory** | ~O(n²) | ~O(n²) (same) |

**Bottleneck:** Recomputing Cholesky factorization each iteration (for elastic covariance)

**Optimization tips:**
- JIT compilation helps (automatic in JAX)
- Reduce `maxiter` for faster (less accurate) results
- Use BFGS instead of Newton for large trees

### Scalability

| # Taxa | Fixed Tree | Elastic Tree | Recommended |
|--------|------------|--------------|-------------|
| **< 100** | Fast | Fast | ✅ Use elastic |
| **100-500** | Fast | Moderate | ✅ Use elastic |
| **> 500** | Slow | Very Slow | ⚠️ Consider sparse implementation |

For >500 taxa, the current dense implementation may be slow. A sparse Laplacian version (as in D-Phylo) would be needed but is not yet implemented.

## Troubleshooting

### Common Issues

#### 1. "Not enough samples to learn branch scalars"

**Error:** `ValueError: n_samples < n_branches`

**Solution:** Elastic solver needs `n_samples >= n_branches`. Reduce tree size or use standard solver.

#### 2. "Failed to converge"

**Error:** `result.converged == False`

**Solutions:**
- Increase `branch_penalty_weight` (try 0.5 or 1.0)
- Increase `maxiter` in `SolverOptions`
- Use simpler model (remove covariates)
- Check data quality (missing values, extreme phenotypes)

#### 3. "All branches stretched" or "No branches stretched"

**Issue:** Branch penalty too small or too large.

**Solution:** Tune `branch_penalty_weight`:
- If all stretched → increase penalty
- If none stretched → decrease penalty

#### 4. "Hessian not positive definite"

**Warning:** `result.hessian_ok == False`

**Impact:** Standard errors unreliable

**Solution:**
- Check convergence
- Increase `hessian_jitter` in `SolverOptions`
- May still be usable for point estimates

### Debugging Tips

```python
# Check gradient flow
from orthoglmm.elastic_phylo import ElasticPhyloKernel
import jax

kernel = ElasticPhyloKernel("tree.nwk")
scalars = kernel.init_scalars()

def loss_fn(s):
    cov = kernel.compute_covariance(s)
    return jnp.sum(cov ** 2)

grads = jax.grad(loss_fn)(scalars)
print(f"Gradient norm: {jnp.linalg.norm(grads):.4f}")

# Should be non-zero (gradients flow!)
assert jnp.linalg.norm(grads) > 0
```

## API Reference

### `ElasticPhyloKernel`

```python
class ElasticPhyloKernel:
    """Elastic phylogenetic kernel with learnable branch scalars."""

    def __init__(self, tree_newick: str, preserve_underscores: bool = True):
        """Initialize from Newick tree file."""

    def init_scalars(self) -> np.ndarray:
        """Return zero-initialized branch scalars (no stretching)."""

    def compute_covariance(self, log_scalars: jax.Array) -> jax.Array:
        """Compute elastic covariance matrix from log-scalars."""

    def branch_penalty(self, log_scalars: jax.Array, weight: float = 0.1) -> jax.Array:
        """Compute L2 penalty: weight × Σ scalars²"""

    def get_branch_stretch_factors(self, log_scalars: jax.Array) -> np.ndarray:
        """Convert log-scalars to multiplicative factors: exp(scalar)."""

    def summarize_stretching(self, log_scalars: jax.Array, threshold: float = 0.1) -> dict:
        """Return summary statistics about branch stretching."""
```

### `fit_glmm_laplace_elastic`

```python
def fit_glmm_laplace_elastic(
    x_pheno: Array | np.ndarray,
    y: Array | np.ndarray,
    elastic_kernel: ElasticPhyloKernel,
    *,
    init_branch_scalars: Optional[Array] = None,
    branch_penalty_weight: float = 0.1,
    offset: Optional[Array] = None,
    covariates: Optional[Array] = None,
    weights: Optional[Array] = None,
    mask: Optional[Array] = None,
    family: Literal["bernoulli", "poisson"] = "bernoulli",
    options: SolverOptions | None = None,
) -> ElasticSolverResult:
    """Fit GLMM with learnable branch lengths."""
```

### `ElasticSolverResult`

```python
@dataclass
class ElasticSolverResult(SolverResult):
    """Result from elastic solver."""

    # Standard fields (inherited from SolverResult)
    alpha: float          # Intercept
    beta: float           # Gene-trait association
    sigma: float          # Phylogenetic variance
    se: float             # Standard error of beta
    z: float              # Z-score
    p: float              # Wald p-value
    converged: bool       # Convergence status
    hessian_ok: bool      # Hessian positive definite

    # Elastic-specific fields
    branch_scalars: list[float]        # Learned log-scalars
    branch_stretch_factors: list[float]  # Multiplicative factors
    branch_penalty: float               # Penalty value
    branch_summary: dict                # Summary statistics
```

## References

### Theory

- **Pagel's Lambda**: Pagel (1999) "Inferring the historical pattern of biological evolution"
- **Phylogenetic regression**: Hadfield & Nakagawa (2010) "General linear mixed model for phylogenetic data"
- **Elastic phylogenies**: See `DPHYLO_DESIGN_DOCUMENT.md` for the original design

### Implementation

- **JAX autodiff**: Used for all gradient computations
- **PQL/Laplace**: Penalized quasi-likelihood with Laplace approximation
- **Newton/BFGS**: Optimization methods available

### Related Tools

- **MCMCglmm**: Bayesian MCMC implementation (R)
- **brms**: Phylogenetic regression in Stan (R)
- **caper**: Comparative analysis in R

## Future Development

### Planned Features

- [ ] Sparse Laplacian implementation for >500 taxa
- [ ] PQL iterations for elastic mode (currently disabled)
- [ ] Weight support in elastic solver
- [ ] Multi-trait elastic models
- [ ] Time-calibrated elastic trees (with fossil constraints)

### Contributing

The elastic branch length feature is **experimental**. We welcome:

- Bug reports
- Performance benchmarks
- Usage examples
- Feature requests

Please open an issue on GitHub with:
- Dataset size (# taxa, # genes)
- Error messages or unexpected behavior
- Comparison with fixed-tree solver (if applicable)

## License

Same as OrthoGLMM project.

## Contact

For questions or issues:
- GitHub Issues: https://github.com/your-org/orthoglmm/issues
- Documentation: https://orthoglmm.readthedocs.io/
