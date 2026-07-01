"""Unit tests for elastic phylogenetic kernel."""

import tempfile
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from orthoglmm.elastic_phylo import (
    tree_to_edge_list,
    elastic_covariance_from_edges,
    ElasticPhyloKernel,
    _get_node_label,
)


# -----------------------------------------------------------------------------
# Test fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def simple_tree_newick():
    """A simple 3-taxon tree for testing."""
    return "((A:1.0,B:1.0):1.0,C:2.0);"


@pytest.fixture
def simple_tree_file(simple_tree_newick):
    """Create a temporary tree file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(simple_tree_newick)
        path = f.name
    yield path
    Path(path).unlink(missing_ok=True)


@pytest.fixture
def larger_tree_newick():
    """A larger 5-taxon tree for more realistic testing."""
    return "(((A:0.5,B:0.5):0.5,(C:0.5,D:0.5):0.5):0.5,E:2.0);"


@pytest.fixture
def larger_tree_file(larger_tree_newick):
    """Create a temporary larger tree file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write(larger_tree_newick)
        path = f.name
    yield path
    Path(path).unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Tests for tree_to_edge_list
# -----------------------------------------------------------------------------


def test_tree_to_edge_list_simple(simple_tree_file):
    """Test edge extraction from simple tree."""
    rows, cols, base_lengths, node_to_idx = tree_to_edge_list(simple_tree_file)

    # Rooted trees include the root plus the internal AB node.
    assert len(node_to_idx) == 5  # 3 tips + 1 internal + root

    # Edges should be bidirectional
    assert len(rows) == len(cols)
    assert len(base_lengths) == len(rows)

    # Should have at least some edges
    assert len(rows) >= 6  # At least 3 edges × 2 directions

    # Node indices should be non-negative
    assert np.all(rows >= 0)
    assert np.all(cols >= 0)

    # Branch lengths should be positive
    assert np.all(base_lengths >= 0)


def test_tree_to_edge_list_larger(larger_tree_file):
    """Test edge extraction from larger tree."""
    rows, cols, base_lengths, node_to_idx = tree_to_edge_list(larger_tree_file)

    # Should have 5 tips + internal nodes
    assert len(node_to_idx) >= 5

    # Should have bidirectional edges
    assert len(rows) % 2 == 0  # Even number for bidirectional


def test_tree_to_edge_list_invalid_file():
    """Test that invalid tree file raises error."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".nwk", delete=False) as f:
        f.write("not a valid newick tree")
        path = f.name

    with pytest.raises(ValueError, match="Failed to parse"):
        tree_to_edge_list(path)

    Path(path).unlink(missing_ok=True)


# -----------------------------------------------------------------------------
# Tests for elastic_covariance_from_edges
# -----------------------------------------------------------------------------


def test_elastic_covariance_symmetric(simple_tree_file):
    """Test that elastic covariance is symmetric."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)

    # With zero scalars (no stretching)
    n_branches = len(base_lengths)
    zero_scalars = jnp.zeros(n_branches)

    cov = elastic_covariance_from_edges(rows, cols, base_lengths, zero_scalars)

    # Should be symmetric
    assert np.allclose(cov, cov.T)


def test_elastic_covariance_positive_definite(simple_tree_file):
    """Test that elastic covariance is positive definite."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)

    zero_scalars = jnp.zeros(len(base_lengths))

    cov = elastic_covariance_from_edges(rows, cols, base_lengths, zero_scalars)

    # Check positive definiteness via Cholesky
    try:
        L = jnp.linalg.cholesky(cov)
        assert L.shape[0] == cov.shape[0]
    except Exception as e:
        pytest.fail(f"Covariance not positive definite: {e}")


def test_elastic_covariance_reduces_to_base(simple_tree_file):
    """Test that zero scalars give base tree covariance."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)

    n_branches = len(base_lengths)
    zero_scalars = jnp.zeros(n_branches)

    cov_zero = elastic_covariance_from_edges(rows, cols, base_lengths, zero_scalars)

    # Small scalars should give similar result
    small_scalars = jnp.full(n_branches, 1e-6)
    cov_small = elastic_covariance_from_edges(rows, cols, base_lengths, small_scalars)

    # Should be very close
    assert np.allclose(cov_zero, cov_small, rtol=1e-3, atol=1e-4)


def test_elastic_covariance_stretching_changes_cov(simple_tree_file):
    """Test that non-zero scalars actually change the covariance."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)

    n_branches = len(base_lengths)
    zero_scalars = jnp.zeros(n_branches)
    stretched_scalars = jnp.full(
        n_branches, 0.5
    )  # Stretch all branches by exp(0.5) ≈ 1.65

    cov_base = elastic_covariance_from_edges(rows, cols, base_lengths, zero_scalars)
    cov_stretched = elastic_covariance_from_edges(
        rows, cols, base_lengths, stretched_scalars
    )

    # Should be different
    assert not np.allclose(cov_base, cov_stretched)

    # But still symmetric and positive definite
    assert np.allclose(cov_stretched, cov_stretched.T)
    try:
        jnp.linalg.cholesky(cov_stretched)
    except Exception as e:
        pytest.fail(f"Stretched covariance not positive definite: {e}")


def test_elastic_covariance_gradient_flows(simple_tree_file):
    """Test that gradients flow through branch scalars."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)

    n_branches = len(base_lengths)
    scalars = jnp.zeros(n_branches)

    def loss_fn(s):
        cov = elastic_covariance_from_edges(rows, cols, base_lengths, s)
        # Simple loss: sum of covariance
        return jnp.sum(cov**2)

    # Check that we can compute gradients
    grad_fn = jax.grad(loss_fn)
    grads = grad_fn(scalars)

    # Should have gradients for all scalars
    assert grads.shape == scalars.shape
    assert np.all(np.isfinite(grads))


# -----------------------------------------------------------------------------
# Tests for ElasticPhyloKernel
# -----------------------------------------------------------------------------


def test_elastic_kernel_init(simple_tree_file):
    """Test ElasticPhyloKernel initialization."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    assert kernel.n_branches > 0
    assert kernel.n_nodes >= 3  # At least the 3 tips
    assert len(kernel.rows) == len(kernel.cols)
    assert len(kernel.rows) == len(kernel.base_lengths)


def test_elastic_kernel_init_scalars(simple_tree_file):
    """Test scalar initialization."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    scalars = kernel.init_scalars()

    assert scalars.shape == (kernel.n_branches,)
    assert np.all(scalars == 0.0)


def test_elastic_kernel_compute_covariance(simple_tree_file):
    """Test covariance computation through kernel interface."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    scalars = kernel.init_scalars()
    cov = kernel.compute_covariance(scalars)

    # Should be square matrix
    assert cov.shape == (kernel.n_nodes, kernel.n_nodes)

    # Should be symmetric
    assert np.allclose(cov, cov.T)

    # Should be positive definite
    try:
        jnp.linalg.cholesky(cov)
    except Exception as e:
        pytest.fail(f"Covariance not positive definite: {e}")


def test_elastic_kernel_wrong_scalar_count(simple_tree_file):
    """Test that wrong number of scalars raises error."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    # Wrong number of scalars
    wrong_scalars = jnp.zeros(kernel.n_branches + 1)

    with pytest.raises(ValueError, match="Expected .* scalars"):
        kernel.compute_covariance(wrong_scalars)
    with pytest.raises(ValueError, match="Expected .* scalars"):
        kernel.branch_penalty(wrong_scalars)
    with pytest.raises(ValueError, match="Expected .* scalars"):
        kernel.get_branch_stretch_factors(wrong_scalars)
    with pytest.raises(ValueError, match="Expected .* scalars"):
        kernel.summarize_stretching(wrong_scalars)


def test_elastic_kernel_branch_penalty(simple_tree_file):
    """Test branch penalty computation."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    # Zero scalars -> zero penalty
    zero_scalars = kernel.init_scalars()
    penalty_zero = kernel.branch_penalty(zero_scalars, weight=0.1)
    assert penalty_zero == 0.0

    # Non-zero scalars -> positive penalty
    nonzero_scalars = jnp.ones(kernel.n_branches)
    penalty_nonzero = kernel.branch_penalty(nonzero_scalars, weight=0.1)
    assert penalty_nonzero > 0

    # Penalty should scale with weight
    penalty_weight_1 = kernel.branch_penalty(nonzero_scalars, weight=0.1)
    penalty_weight_2 = kernel.branch_penalty(nonzero_scalars, weight=0.5)
    assert penalty_weight_2 > penalty_weight_1


def test_elastic_kernel_stretch_factors(simple_tree_file):
    """Test conversion to stretch factors."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    # Zero scalars -> all ones
    zero_scalars = kernel.init_scalars()
    factors = kernel.get_branch_stretch_factors(zero_scalars)
    assert np.allclose(factors, 1.0)

    # Log scalars -> exp transformation
    log_scalars = jnp.array(
        [0.0, 0.5, -0.5, 1.0, -1.0] + [0.0] * max(0, kernel.n_branches - 5)
    )
    factors = kernel.get_branch_stretch_factors(log_scalars)
    expected = np.exp(
        np.array([0.0, 0.5, -0.5, 1.0, -1.0] + [0.0] * max(0, kernel.n_branches - 5))
    )
    assert np.allclose(factors, expected)


def test_elastic_kernel_summarize_stretching(simple_tree_file):
    """Test stretching summary."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    # No stretching
    zero_scalars = kernel.init_scalars()
    summary = kernel.summarize_stretching(zero_scalars, threshold=0.01)

    assert summary["n_branches"] == kernel.n_branches
    assert summary["n_stretched"] == 0
    assert summary["n_shrunk"] == 0
    assert summary["mean_abs_stretch"] < 1e-6
    assert summary["max_stretch"] == pytest.approx(1.0, abs=1e-6)
    assert summary["min_stretch"] == pytest.approx(1.0, abs=1e-6)

    # With stretching
    stretched = jnp.array([0.0, 0.2, -0.2, 0.5, -0.5] + [0.0] * (kernel.n_branches - 5))
    summary = kernel.summarize_stretching(stretched, threshold=0.1)

    assert summary["n_stretched"] >= 2  # At least 0.2 and 0.5
    assert summary["n_shrunk"] >= 2  # At least -0.2 and -0.5
    assert summary["mean_abs_stretch"] > 0


# -----------------------------------------------------------------------------
# Tests for _get_node_label helper
# -----------------------------------------------------------------------------


def test_get_node_label_taxon():
    """Test extracting label from node with taxon."""

    # Create a mock node object
    class MockTaxon:
        def __init__(self, label):
            self.label = label

    class MockNode:
        def __init__(self):
            self.taxon = MockTaxon("test_species")

    node = MockNode()
    label = _get_node_label(node)
    assert label == "test_species"


def test_get_node_label_direct():
    """Test extracting label from node with direct label."""

    class MockNode:
        def __init__(self):
            self.taxon = None
            self.label = "direct_label"

    node = MockNode()
    label = _get_node_label(node)
    assert label == "direct_label"


def test_get_node_label_none():
    """Test that None is returned when no label available."""

    class MockNode:
        def __init__(self):
            self.taxon = None

    node = MockNode()
    label = _get_node_label(node)
    assert label is None


# -----------------------------------------------------------------------------
# Integration tests
# -----------------------------------------------------------------------------


def test_full_workflow_elastic_kernel(simple_tree_file):
    """Test full workflow: init -> compute cov -> penalty -> summary."""
    kernel = ElasticPhyloKernel(simple_tree_file)

    # Initialize
    scalars = kernel.init_scalars()
    assert scalars.shape == (kernel.n_branches,)

    # Modify scalars
    modified = scalars.copy()
    modified[:3] = np.array([0.1, -0.1, 0.2], dtype=float)

    # Compute covariance
    cov = kernel.compute_covariance(modified)
    assert cov.shape == (kernel.n_nodes, kernel.n_nodes)
    assert np.allclose(cov, cov.T)

    # Compute penalty
    penalty = kernel.branch_penalty(modified, weight=0.1)
    assert penalty > 0

    # Get summary
    summary = kernel.summarize_stretching(modified)
    assert summary["n_branches"] == kernel.n_branches

    # Get stretch factors
    factors = kernel.get_branch_stretch_factors(modified)
    assert factors.shape == (kernel.n_branches,)
    assert np.all(factors > 0)


@pytest.mark.parametrize("jitter", [1e-8, 1e-6, 1e-4])
def test_elastic_covariance_different_jitters(simple_tree_file, jitter):
    """Test that different jitter values still produce valid covariances."""
    rows, cols, base_lengths, _ = tree_to_edge_list(simple_tree_file)
    scalars = jnp.zeros(len(base_lengths))

    cov = elastic_covariance_from_edges(
        rows, cols, base_lengths, scalars, jitter=jitter
    )

    # Should still be symmetric and positive definite
    assert np.allclose(cov, cov.T)
    try:
        jnp.linalg.cholesky(cov)
    except Exception:
        pytest.fail(f"Covariance with jitter={jitter} not positive definite")
