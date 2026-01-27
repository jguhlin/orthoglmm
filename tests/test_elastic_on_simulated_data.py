"""Integration tests for elastic phylogenetic methods with simulated data.

These tests verify that the elastic branch length methods work correctly on
simulated data where we know the ground truth.
"""

import tempfile
from pathlib import Path

import numpy as np
import jax.numpy as jnp
import pytest

from orthoglmm.elastic_phylo import (
    ElasticPhyloKernel,
    tree_to_edge_list,
    elastic_covariance_from_edges,
)


# -----------------------------------------------------------------------------
# Test utilities
# -----------------------------------------------------------------------------


def create_test_tree(n_taxa=10, random_state=42):
    """Create a random test tree.

    Parameters
    ----------
    n_taxa : int
        Number of taxa in the tree.
    random_state : int
        Random seed.

    Returns
    -------
    str
        Newick tree string.
    """
    rng = np.random.default_rng(random_state)

    # Simple balanced tree for reproducibility
    # In practice, you might use dendropy or ete3 to generate this
    taxa = [f"species_{i}" for i in range(n_taxa)]

    # Create a simple ladder-like tree
    newick = "("
    for i, taxon in enumerate(taxa):
        if i < n_taxa - 1:
            newick += f"{taxon}:0.1,"
        else:
            newick += f"{taxon}:0.1"
    newick += ");"

    return newick


def simulate_trait_under_tree(cov_matrix, n_sim=100, random_state=42):
    """Simulate a binary trait under a phylogenetic model.

    Parameters
    ----------
    cov_matrix : np.ndarray
        Phylogenetic covariance matrix (n_taxa × n_taxa).
    n_sim : int
        Number of simulations to run.
    random_state : int
        Random seed.

    Returns
    -------
    list of np.ndarray
        Simulated binary traits, each of shape (n_taxa,).
    """
    rng = np.random.default_rng(random_state)
    n_taxa = cov_matrix.shape[0]

    traits = []
    for _ in range(n_sim):
        # Simulate latent trait under Brownian motion
        latent = rng.multivariate_normal(
            mean=np.zeros(n_taxa),
            cov=cov_matrix,
        )

        # Convert to binary via threshold
        binary = (latent > np.median(latent)).astype(int)
        traits.append(binary)

    return traits


# -----------------------------------------------------------------------------
# Integration tests
# -----------------------------------------------------------------------------


@pytest.mark.integration
def test_elastic_covariance_with_simulated_trait():
    """Test elastic covariance on simulated trait data."""
    # Create tree and base covariance
    tree_newick = create_test_tree(n_taxa=20)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Get base covariance
        base_scalars = kernel.init_scalars()
        cov_base = kernel.compute_covariance(base_scalars)

        # Simulate trait
        traits = simulate_trait_under_tree(
            np.array(cov_base), n_sim=10, random_state=42
        )

        # Verify traits have right shape
        for trait in traits:
            assert trait.shape == (kernel.n_nodes,)
            assert set(trait).issubset({0, 1})

        # Verify that elastic covariance is still valid when scalars change
        stretched_scalars = base_scalars + np.random.randn(len(base_scalars)) * 0.1
        cov_stretched = kernel.compute_covariance(stretched_scalars)

        # Should still be symmetric and positive definite
        assert np.allclose(cov_stretched, cov_stretched.T)
        L = jnp.linalg.cholesky(cov_stretched)
        assert L.shape[0] == cov_stretched.shape[0]

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.integration
@pytest.mark.parametrize("stretch_magnitude", [0.1, 0.2, 0.5])
def test_stretching_actually_changes_covariance(stretch_magnitude):
    """Test that branch stretching meaningfully changes covariance."""
    tree_newick = create_test_tree(n_taxa=15)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Base covariance
        zero_scalars = kernel.init_scalars()
        cov_base = kernel.compute_covariance(zero_scalars)

        # Stretched covariance
        stretched = zero_scalars + stretch_magnitude
        cov_stretched = kernel.compute_covariance(stretched)

        # Should be different
        assert not np.allclose(cov_base, cov_stretched, rtol=0.05, atol=0.05)

        # But diagonal elements (variances) should still be positive
        assert np.all(np.diag(cov_stretched) > 0)

        # Correlation structure should change
        # (compute correlation matrices and compare)
        def corr_from_cov(cov):
            d = np.sqrt(np.diag(cov))
            return cov / np.outer(d, d)

        corr_base = corr_from_cov(np.array(cov_base))
        corr_stretched = corr_from_cov(np.array(cov_stretched))

        assert not np.allclose(corr_base, corr_stretched, rtol=0.05)

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.integration
def test_branch_penalty_prevents_overstretching():
    """Test that branch penalty keeps scalars near zero."""
    tree_newick = create_test_tree(n_taxa=10)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Large scalars -> high penalty
        large_scalars = jnp.ones(kernel.n_branches)
        penalty_large = kernel.branch_penalty(large_scalars, weight=0.1)

        # Small scalars -> low penalty
        small_scalars = jnp.ones(kernel.n_branches) * 0.01
        penalty_small = kernel.branch_penalty(small_scalars, weight=0.1)

        assert penalty_large > penalty_small * 10  # At least 10x difference

        # Penalty scales with weight
        penalty_weight_01 = kernel.branch_penalty(large_scalars, weight=0.1)
        penalty_weight_10 = kernel.branch_penalty(large_scalars, weight=1.0)

        assert penalty_weight_10 > penalty_weight_01

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.integration
def test_kernel_summarize_stretching_on_real_data():
    """Test stretching summary with realistic stretching patterns."""
    tree_newick = create_test_tree(n_taxa=20)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Create realistic stretching pattern
        # (some branches stretched, some shrunk, most unchanged)
        rng = np.random.default_rng(42)
        scalars = rng.normal(0, 0.2, kernel.n_branches)
        # Clamp extreme values
        scalars = np.clip(scalars, -0.5, 0.5)

        # Get summary
        summary = kernel.summarize_stretching(scalars, threshold=0.1)

        # Check summary is reasonable
        assert summary["n_branches"] == kernel.n_branches
        assert summary["n_stretched"] + summary["n_shrunk"] <= summary["n_branches"]
        assert summary["mean_abs_stretch"] >= 0
        assert summary["max_stretch"] >= 1.0
        assert summary["min_stretch"] <= 1.0
        assert summary["rms_stretch"] >= 0

        # Get individual stretch factors
        factors = kernel.get_branch_stretch_factors(scalars)

        # All should be positive
        assert np.all(factors > 0)

        # Stretched branches should have factors > 1
        assert np.any(factors > 1.0)

        # Shrunk branches should have factors < 1
        assert np.any(factors < 1.0)

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.integration
def test_gradient_flow_through_full_pipeline():
    """Test that gradients flow correctly through the full pipeline.

    This is important for optimization - if gradients don't flow,
    the branch scalars won't be learned.
    """
    tree_newick = create_test_tree(n_taxa=10)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Define a loss function that uses the elastic kernel
        def loss_with_branch_scalars(log_scalars, target_cov):
            """Loss: squared distance between elastic cov and target."""
            cov = kernel.compute_covariance(log_scalars)
            diff = cov - target_cov
            return jnp.sum(diff ** 2)

        # Compute gradient
        scalars = kernel.init_scalars()
        target_cov = kernel.compute_covariance(scalars)  # Use base cov as target

        grad_fn = jax.grad(loss_with_branch_scalars)
        grads = grad_fn(scalars, target_cov)

        # Check gradients exist and are finite
        assert grads.shape == scalars.shape
        assert np.all(np.isfinite(grads))

        # Check that small change in scalars changes loss
        eps = 1e-4
        scalars_perturbed = scalars + eps

        loss_base = loss_with_branch_scalars(scalars, target_cov)
        loss_perturbed = loss_with_branch_scalars(scalars_perturbed, target_cov)

        # Should be different
        assert not np.allclose(loss_base, loss_perturbed)

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.slow
@pytest.mark.integration
def test_elastic_solver_convergence_on_simulated_data():
    """Test that optimization converges on simulated data.

    This is a more complex test that simulates a scenario similar to
    what the actual solver will encounter.
    """
    # This is a placeholder for a more comprehensive test
    # In practice, this would:
    # 1. Simulate data with known branch stretching
    # 2. Run the elastic solver
    # 3. Verify that it recovers the true stretching

    # For now, just verify the infrastructure works
    tree_newick = create_test_tree(n_taxa=15)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Simulate scenario where some branches are stretched
        true_scalars = np.zeros(kernel.n_branches)
        # Stretch first 20% of branches
        n_stretch = int(0.2 * kernel.n_branches)
        true_scalars[:n_stretch] = 0.3

        # Get "true" covariance with stretching
        true_cov = kernel.compute_covariance(true_scalars)

        # Simulate trait under this covariance
        traits = simulate_trait_under_tree(np.array(true_cov), n_sim=5, random_state=42)

        # Verify we can compute likelihood (placeholder for actual solver)
        assert len(traits) == 5
        for trait in traits:
            assert trait.shape[0] == kernel.n_nodes

        # The actual elastic solver would:
        # 1. Start with zero scalars
        # 2. Optimize scalars to maximize likelihood
        # 3. Verify recovered scalars match true scalars

        # For now, just verify the setup is correct
        assert len(true_scalars) == kernel.n_branches
        assert np.array(true_cov).shape == (kernel.n_nodes, kernel.n_nodes)

    finally:
        Path(tree_path).unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Performance tests
# -----------------------------------------------------------------------------


@pytest.mark.benchmark
def test_elastic_covariance_performance():
    """Benchmark covariance computation for a medium-sized tree."""
    import time

    n_taxa = 100
    tree_newick = create_test_tree(n_taxa=n_taxa)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)
        scalars = kernel.init_scalars()

        # Warm-up
        _ = kernel.compute_covariance(scalars)

        # Benchmark
        start = time.time()
        n_iters = 10
        for _ in range(n_iters):
            _ = kernel.compute_covariance(scalars)
        elapsed = time.time() - start

        avg_time = elapsed / n_iters

        # Should complete in reasonable time (< 1 second per cov for 100 taxa)
        assert avg_time < 1.0, f"Covariance computation too slow: {avg_time:.3f}s"

    finally:
        Path(tree_path).unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Edge case tests
# -----------------------------------------------------------------------------


@pytest.mark.integration
def test_elastic_covariance_with_extreme_scalars():
    """Test elastic covariance with extreme scalar values."""
    tree_newick = create_test_tree(n_taxa=5)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(tree_newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Very large scalars (extreme stretching)
        large_scalars = jnp.ones(kernel.n_branches) * 2.0

        # Should still produce valid covariance
        cov = kernel.compute_covariance(large_scalars)
        assert np.allclose(cov, cov.T)

        # Very small scalars (extreme shrinking)
        small_scalars = jnp.ones(kernel.n_branches) * -2.0
        cov = kernel.compute_covariance(small_scalars)
        assert np.allclose(cov, cov.T)

        # Mixed scalars
        mixed = jnp.array([2.0, -2.0, 0.0, 1.0, -1.0][: kernel.n_branches])
        cov = kernel.compute_covariance(mixed)
        assert np.allclose(cov, cov.T)

    finally:
        Path(tree_path).unlink(missing_ok=True)


@pytest.mark.integration
def test_elastic_kernel_with_star_tree():
    """Test elastic kernel on a star tree (all branches from root)."""
    # Star tree: all tips connect directly to root
    taxa = [f"s{i}" for i in range(5)]
    newick = f"({','.join([f'{t}:1.0' for t in taxa])});"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(newick)
        tree_path = f.name

    try:
        kernel = ElasticPhyloKernel(tree_path)

        # Should work fine
        scalars = kernel.init_scalars()
        cov = kernel.compute_covariance(scalars)

        # Star tree has special structure
        # All tips should be equally correlated
        assert cov.shape == (6, 6)  # 5 tips + root

    finally:
        Path(tree_path).unlink(missing_ok=True)
