"""
OrthoGLMM: Orthogonal Generalized Linear Mixed Models
Example usage of the library
"""

import numpy as np
import jax
import jax.numpy as jnp
from orthoglmm.phylo_relatedness import (
    load_phylogenetic_tree,
    build_cophenetic_matrix,
    convert_distances_to_covariances,
    project_to_psd,
)
from orthoglmm.null_model import fit_null_model
from orthoglmm.lmm import test_one_orthogroup


def main():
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
        y=jnp.array(y), P=P, X_cov=X_cov, outcome="gaussian", method="SVI"
    )

    # Generate orthogroup data
    og = jnp.random.normal(size=n)

    # Test one orthogroup
    samples = test_one_orthogroup(
        og=og, y=jnp.array(y), null_fit=null_fit, logistic=False
    )

    print("Null model fit completed")
    print("Orthogroup test completed")


if __name__ == "__main__":
    main()
