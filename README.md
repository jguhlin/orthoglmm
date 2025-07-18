# OrthoGLMM: Orthogonal Generalized Linear Mixed Models

OrthoGLMM is a Python library for fitting generalized linear mixed models (GLMMs) with phylogenetic relatedness. It provides tools for:

1. Loading and processing phylogenetic trees
2. Building phylogenetic relatedness matrices
3. Fitting null models with phylogenetic random effects
4. Testing orthogroups in the context of phylogenetic relatedness

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
import jax
import jax.numpy as jnp
from orthoglmm.phylo_relatedness import load_phylogenetic_tree, build_cophenetic_matrix, convert_distances_to_covariances, project_to_psd
from orthoglmm.null_model import fit_null_model
from orthoglmm.lmm import test_one_orthogroup

# Load phylogenetic tree
tree_path = "SpeciesTree.tre"
tree = load_phylogenetic_tree(tree_path)

# Build cophenetic matrix
D = build_cophenetic_matrix(tree)

# Convert distances to covariances
G = convert_distances_to_covariances(D)

# Project to PSD
P = project_to_psd(jnp.array(G))

# Generate some example data
n = P.shape[0]
X_cov = jnp.ones((n, 1))  # Intercept only
y = jnp.random.normal(size=n)

# Fit null model
null_fit = fit_null_model(
    y=jnp.array(y),
    P=P,
    X_cov=X_cov,
    outcome="gaussian",
    method="SVI"
)

# Generate orthogroup data
og = jnp.random.normal(size=n)

# Test one orthogroup
samples = test_one_orthogroup(
    og=og,
    y=jnp.array(y),
    null_fit=null_fit,
    logistic=False
)
```

## Modules

### Phylogenetic Relatedness

- `load_phylogenetic_tree(tree_path: str) -> dendropy.Tree`: Load a phylogenetic tree from a file.
- `build_cophenetic_matrix(tree: dendropy.Tree) -> np.ndarray`: Build a cophenetic matrix of MRCA-distances from a phylogenetic tree.
- `convert_distances_to_covariances(D: np.ndarray) -> np.ndarray`: Convert distances to covariances under Brownian Motion model.
- `project_to_psd(P: jnp.ndarray, epsilon: float = 1e-4) -> jnp.ndarray`: Project a matrix to the Positive Semi-Definite (PSD) cone.

### Null Model

- `fit_null_model(...)`: Fit the baseline null model with phylogenetic random effect.

### Linear Mixed Models

- `phylo_ordinal(...)`: Phylogenetic ordinal model.
- `phylo_multinomial(...)`: Phylogenetic multinomial model.
- `test_one_orthogroup(...)`: Test one orthogroup in the model.