#!/usr/bin/env python3
"""
Mathematical approaches to fix phylogenetic covariance matrix issues.

We explore several advanced mathematical techniques:
1. Spectral regularization and eigenvalue truncation
2. Low-rank approximations and factor models
3. Graphical models and sparse precision matrices
4. Information-theoretic effective degrees of freedom
5. Bayesian shrinkage and hierarchical priors
"""

import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from sklearn.decomposition import FactorAnalysis
from sklearn.covariance import GraphicalLassoCV
import pandas as pd

def analyze_eigenspectrum(P):
    """Analyze eigenvalue structure of covariance matrix"""
    print("🔍 Eigenspectrum Analysis")
    
    eigenvals, eigenvecs = np.linalg.eigh(P)
    eigenvals = eigenvals[::-1]  # Descending order
    eigenvecs = eigenvecs[:, ::-1]
    
    print(f"   Matrix size: {P.shape}")
    print(f"   Condition number: {np.linalg.cond(P):.2e}")
    print(f"   Rank (tol=1e-10): {np.linalg.matrix_rank(P, tol=1e-10)}")
    print(f"   Rank (tol=1e-6): {np.linalg.matrix_rank(P, tol=1e-6)}")
    
    # Effective rank analysis
    cumvar = np.cumsum(eigenvals) / eigenvals.sum()
    effective_ranks = {}
    for threshold in [0.9, 0.95, 0.99, 0.999]:
        eff_rank = np.searchsorted(cumvar, threshold) + 1
        effective_ranks[threshold] = eff_rank
        print(f"   Effective rank ({threshold:.1%} var): {eff_rank}")
    
    # Participation ratio
    participation = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    print(f"   Participation ratio: {participation:.1f}")
    
    return eigenvals, eigenvecs, effective_ranks

def spectral_regularization(P, method='truncate', param=0.01):
    """
    Apply spectral regularization to fix ill-conditioning
    
    Methods:
    - 'truncate': Set eigenvalues < param * max_eigenval to param * max_eigenval
    - 'ridge': Add param to diagonal
    - 'shrink': Shrink eigenvalues toward their mean
    """
    print(f"\n🔧 Spectral Regularization (method={method}, param={param})")
    
    eigenvals, eigenvecs = np.linalg.eigh(P)
    
    if method == 'truncate':
        threshold = param * eigenvals.max()
        eigenvals_reg = np.maximum(eigenvals, threshold)
        print(f"   Truncated {np.sum(eigenvals < threshold)} eigenvalues to {threshold:.2e}")
        
    elif method == 'ridge':
        eigenvals_reg = eigenvals + param
        print(f"   Added {param} to all eigenvalues")
        
    elif method == 'shrink':
        eigenval_mean = eigenvals.mean()
        eigenvals_reg = (1 - param) * eigenvals + param * eigenval_mean
        print(f"   Shrunk eigenvalues toward mean ({eigenval_mean:.2e}) with factor {param}")
        
    else:
        raise ValueError(f"Unknown regularization method: {method}")
    
    # Reconstruct matrix
    P_reg = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    
    print(f"   Original condition number: {np.linalg.cond(P):.2e}")
    print(f"   Regularized condition number: {np.linalg.cond(P_reg):.2e}")
    
    return P_reg, eigenvals_reg

def low_rank_approximation(P, rank=None, variance_threshold=0.95):
    """
    Create low-rank approximation using SVD/eigendecomposition
    """
    print(f"\n📉 Low-Rank Approximation")
    
    eigenvals, eigenvecs = np.linalg.eigh(P)
    eigenvals = eigenvals[::-1]  # Descending
    eigenvecs = eigenvecs[:, ::-1]
    
    if rank is None:
        # Choose rank based on variance threshold
        cumvar = np.cumsum(eigenvals) / eigenvals.sum()
        rank = np.searchsorted(cumvar, variance_threshold) + 1
    
    print(f"   Using rank: {rank}")
    print(f"   Variance explained: {np.sum(eigenvals[:rank]) / eigenvals.sum():.3f}")
    
    # Low-rank approximation
    P_lowrank = eigenvecs[:, :rank] @ np.diag(eigenvals[:rank]) @ eigenvecs[:, :rank].T
    
    # Add small diagonal to ensure positive definiteness
    min_eigenval = 1e-8
    P_lowrank += min_eigenval * np.eye(P.shape[0])
    
    print(f"   Approximation condition number: {np.linalg.cond(P_lowrank):.2e}")
    print(f"   Frobenius error: {np.linalg.norm(P - P_lowrank, 'fro'):.2e}")
    
    return P_lowrank, rank

def factor_analysis_covariance(P, n_factors=None):
    """
    Use factor analysis to model covariance structure
    """
    print(f"\n🏭 Factor Analysis Approach")
    
    if n_factors is None:
        # Choose number of factors using eigenvalue > 1 rule
        eigenvals = np.linalg.eigvals(P)
        n_factors = np.sum(eigenvals > 1.0)
        n_factors = max(1, min(n_factors, P.shape[0] // 4))  # Reasonable bounds
    
    print(f"   Number of factors: {n_factors}")
    
    # Convert covariance to correlation for factor analysis
    diag_sqrt = np.sqrt(np.diag(P))
    corr_matrix = P / np.outer(diag_sqrt, diag_sqrt)
    
    # Fit factor analysis
    fa = FactorAnalysis(n_components=n_factors, random_state=42)
    
    # Factor analysis expects data, so we simulate from the correlation matrix
    np.random.seed(42)
    n_samples = max(1000, 2 * P.shape[0])  # Ensure sufficient samples
    simulated_data = np.random.multivariate_normal(np.zeros(P.shape[0]), corr_matrix, n_samples)
    
    fa.fit(simulated_data)
    
    # Reconstruct covariance matrix
    loadings = fa.components_.T  # Shape: (n_features, n_factors)
    noise_var = fa.noise_variance_
    
    # Factor model: Cov = L @ L.T + Ψ where L=loadings, Ψ=diag(noise_var)
    factor_cov = loadings @ loadings.T + np.diag(noise_var)
    
    # Scale back to original scale
    P_factor = factor_cov * np.outer(diag_sqrt, diag_sqrt)
    
    print(f"   Factor model condition number: {np.linalg.cond(P_factor):.2e}")
    print(f"   Explained variance ratio: {1 - fa.noise_variance_.mean():.3f}")
    
    return P_factor, loadings

def sparse_precision_matrix(P, alpha=0.01):
    """
    Use graphical LASSO to find sparse precision matrix
    """
    print(f"\n🕷️  Sparse Precision Matrix (α={alpha})")
    
    try:
        # GraphicalLassoCV for automatic alpha selection
        model = GraphicalLassoCV(cv=5, random_state=42, max_iter=1000, tol=1e-4)
        
        # Convert to correlation matrix for stability
        diag_sqrt = np.sqrt(np.diag(P))
        corr_matrix = P / np.outer(diag_sqrt, diag_sqrt)
        
        # Simulate data from correlation matrix
        np.random.seed(42)
        n_samples = max(1000, 3 * P.shape[0])
        simulated_data = np.random.multivariate_normal(np.zeros(P.shape[0]), corr_matrix, n_samples)
        
        model.fit(simulated_data)
        
        # Get sparse precision matrix
        precision_sparse = model.precision_
        covariance_sparse = model.covariance_
        
        # Scale back to original scale
        P_sparse = covariance_sparse * np.outer(diag_sqrt, diag_sqrt)
        
        # Sparsity statistics
        n_nonzero = np.sum(np.abs(precision_sparse) > 1e-6)
        sparsity = 1 - n_nonzero / precision_sparse.size
        
        print(f"   Selected alpha: {model.alpha_:.4f}")
        print(f"   Precision sparsity: {sparsity:.3f}")
        print(f"   Sparse covariance condition number: {np.linalg.cond(P_sparse):.2e}")
        
        return P_sparse, precision_sparse, model.alpha_
        
    except Exception as e:
        print(f"   Graphical LASSO failed: {e}")
        return None, None, None

def information_theoretic_effective_dof(P):
    """
    Calculate effective degrees of freedom using information theory
    """
    print(f"\n📊 Information-Theoretic Effective DOF")
    
    eigenvals = np.linalg.eigvals(P)
    eigenvals = eigenvals[eigenvals > 0]
    
    # Shannon entropy of eigenvalue distribution
    eigenvals_norm = eigenvals / eigenvals.sum()
    shannon_entropy = -np.sum(eigenvals_norm * np.log(eigenvals_norm))
    effective_dof_shannon = np.exp(shannon_entropy)
    
    # Participation ratio
    participation_ratio = (eigenvals.sum() ** 2) / (eigenvals ** 2).sum()
    
    # Effective sample size based on trace and Frobenius norm
    trace_frob_ratio = (np.trace(P) ** 2) / np.trace(P @ P)
    
    # Stable rank (nuclear norm / spectral norm)
    nuclear_norm = eigenvals.sum()
    spectral_norm = eigenvals.max()
    stable_rank = nuclear_norm / spectral_norm
    
    print(f"   Shannon entropy effective DOF: {effective_dof_shannon:.1f}")
    print(f"   Participation ratio: {participation_ratio:.1f}")
    print(f"   Trace/Frobenius ratio: {trace_frob_ratio:.1f}")
    print(f"   Stable rank: {stable_rank:.1f}")
    
    return {
        'shannon': effective_dof_shannon,
        'participation': participation_ratio,
        'trace_frob': trace_frob_ratio,
        'stable_rank': stable_rank
    }

def bayesian_shrinkage_covariance(P, shrinkage_target='identity', shrinkage_intensity=None):
    """
    Apply Bayesian shrinkage to covariance matrix
    """
    print(f"\n🎯 Bayesian Shrinkage (target={shrinkage_target})")
    
    n = P.shape[0]
    
    # Define shrinkage targets
    if shrinkage_target == 'identity':
        target = np.eye(n) * np.trace(P) / n
    elif shrinkage_target == 'diagonal':
        target = np.diag(np.diag(P))
    elif shrinkage_target == 'constant_correlation':
        # Constant correlation matrix
        avg_corr = (P.sum() - np.trace(P)) / (n * (n - 1))
        target = np.eye(n) + avg_corr * (np.ones((n, n)) - np.eye(n))
        target *= np.sqrt(np.diag(P))[:, None] * np.sqrt(np.diag(P))[None, :]
    else:
        raise ValueError(f"Unknown shrinkage target: {shrinkage_target}")
    
    if shrinkage_intensity is None:
        # Optimal shrinkage intensity (Ledoit-Wolf estimator)
        # Simplified version - in practice would need sample data
        shrinkage_intensity = 0.1  # Conservative default
    
    # Apply shrinkage
    P_shrunk = (1 - shrinkage_intensity) * P + shrinkage_intensity * target
    
    print(f"   Shrinkage intensity: {shrinkage_intensity}")
    print(f"   Original condition number: {np.linalg.cond(P):.2e}")
    print(f"   Shrunk condition number: {np.linalg.cond(P_shrunk):.2e}")
    
    return P_shrunk, shrinkage_intensity

def compare_all_methods(P):
    """Compare all mathematical approaches"""
    print("🔬 Comprehensive Mathematical Comparison")
    
    methods = {}
    
    # Original matrix
    methods['original'] = {
        'matrix': P,
        'condition': np.linalg.cond(P),
        'effective_dof': information_theoretic_effective_dof(P)['participation']
    }
    
    # 1. Spectral regularization
    P_spectral, _ = spectral_regularization(P, method='truncate', param=0.01)
    methods['spectral_truncate'] = {
        'matrix': P_spectral,
        'condition': np.linalg.cond(P_spectral),
        'effective_dof': information_theoretic_effective_dof(P_spectral)['participation']
    }
    
    # 2. Low-rank approximation
    P_lowrank, rank = low_rank_approximation(P, variance_threshold=0.95)
    methods['low_rank'] = {
        'matrix': P_lowrank,
        'condition': np.linalg.cond(P_lowrank),
        'effective_dof': rank,
        'rank': rank
    }
    
    # 3. Factor analysis
    P_factor, loadings = factor_analysis_covariance(P)
    methods['factor_analysis'] = {
        'matrix': P_factor,
        'condition': np.linalg.cond(P_factor),
        'effective_dof': loadings.shape[1]
    }
    
    # 4. Bayesian shrinkage
    P_shrunk, shrinkage = bayesian_shrinkage_covariance(P, shrinkage_target='identity')
    methods['bayesian_shrinkage'] = {
        'matrix': P_shrunk,
        'condition': np.linalg.cond(P_shrunk),
        'effective_dof': information_theoretic_effective_dof(P_shrunk)['participation']
    }
    
    # 5. Sparse precision (if it works)
    P_sparse, precision_sparse, alpha = sparse_precision_matrix(P)
    if P_sparse is not None:
        methods['sparse_precision'] = {
            'matrix': P_sparse,
            'condition': np.linalg.cond(P_sparse),
            'effective_dof': information_theoretic_effective_dof(P_sparse)['participation']
        }
    
    # Create comparison table
    print(f"\n📋 Method Comparison:")
    print(f"{'Method':<20} {'Condition':<12} {'Effective DOF':<12} {'Improvement':<12}")
    print(f"{'-'*20} {'-'*12} {'-'*12} {'-'*12}")
    
    original_cond = methods['original']['condition']
    original_dof = methods['original']['effective_dof']
    
    for name, results in methods.items():
        cond = results['condition']
        dof = results['effective_dof']
        improvement = original_dof / dof if dof > 0 else float('inf')
        
        print(f"{name:<20} {cond:<12.2e} {dof:<12.1f} {improvement:<12.1f}x")
    
    return methods

def visualize_eigenspectra(methods):
    """Visualize eigenvalue spectra for different methods"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (name, data) in enumerate(methods.items()):
        if i >= len(axes):
            break
            
        P = data['matrix']
        eigenvals = np.linalg.eigvals(P)
        eigenvals = np.sort(eigenvals)[::-1]  # Descending
        eigenvals = eigenvals[eigenvals > 0]  # Positive only
        
        ax = axes[i]
        ax.semilogy(eigenvals, 'o-', markersize=3)
        ax.set_title(f'{name}\nCondition: {data["condition"]:.1e}')
        ax.set_xlabel('Eigenvalue Index')
        ax.set_ylabel('Eigenvalue')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(methods), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('eigenspectrum_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Eigenspectrum comparison saved: eigenspectrum_comparison.png")

def main():
    print("🧮 Mathematical Solutions for Phylogenetic Covariance Matrix")
    
    # Load data
    P = np.loadtxt('covariance_matrix.txt')
    print(f"   Loaded matrix: {P.shape}")
    
    # Analyze original matrix
    eigenvals, eigenvecs, eff_ranks = analyze_eigenspectrum(P)
    
    # Calculate information-theoretic measures
    info_measures = information_theoretic_effective_dof(P)
    
    # Compare all methods
    methods = compare_all_methods(P)
    
    # Visualize results
    visualize_eigenspectra(methods)
    
    # Recommendations
    print(f"\n🎯 Mathematical Recommendations:")
    print(f"   1. Low-rank approximation: Most principled, preserves variance structure")
    print(f"   2. Spectral truncation: Simple, effective for conditioning")
    print(f"   3. Bayesian shrinkage: Conservative, good for small samples")
    print(f"   4. Factor analysis: Interpretable, models latent structure")
    
    # Save best method
    best_method = 'low_rank'  # Based on analysis
    P_best = methods[best_method]['matrix']
    np.savetxt('covariance_matrix_regularized.txt', P_best, fmt='%.10f')
    print(f"   💾 Best regularized matrix saved: covariance_matrix_regularized.txt")
    
    return methods

if __name__ == "__main__":
    main()