#!/usr/bin/env python3
"""
Standalone spectral regularization utility for phylogenetic covariance matrices.
Can be used to regularize any existing covariance matrix.
"""

import numpy as np
import argparse
from pathlib import Path

def spectral_regularize_matrix(matrix, eigenval_threshold=0.01, verbose=True):
    """
    Apply optimal spectral regularization to covariance matrix
    
    Args:
        matrix: Input covariance matrix
        eigenval_threshold: Minimum eigenvalue as fraction of max eigenvalue
        verbose: Print diagnostics
    
    Returns:
        matrix_reg: Regularized matrix
        info: Dictionary with regularization information
    """
    if verbose:
        print(f"🔬 Spectral Regularization")
        print(f"   Threshold: {eigenval_threshold} (eigenvalues < {eigenval_threshold}×max will be truncated)")
    
    # Original diagnostics
    orig_cond = np.linalg.cond(matrix)
    orig_eigenvals = np.linalg.eigvals(matrix)
    orig_min_eig = np.min(orig_eigenvals.real)
    orig_max_eig = np.max(orig_eigenvals.real)
    
    if verbose:
        print(f"\n📊 Original Matrix:")
        print(f"   Condition number: {orig_cond:.2e}")
        print(f"   Eigenvalue range: [{orig_min_eig:.2e}, {orig_max_eig:.2e}]")
    
    # Eigendecomposition
    eigenvals, eigenvecs = np.linalg.eigh(matrix)
    
    # Set threshold
    threshold = eigenval_threshold * eigenvals.max()
    
    # Truncate small eigenvalues
    eigenvals_reg = np.maximum(eigenvals, threshold)
    n_truncated = np.sum(eigenvals < threshold)
    
    # Reconstruct matrix
    matrix_reg = eigenvecs @ np.diag(eigenvals_reg) @ eigenvecs.T
    
    # Ensure symmetry
    matrix_reg = (matrix_reg + matrix_reg.T) / 2
    
    # Calculate metrics
    new_cond = np.linalg.cond(matrix_reg)
    effective_dof = np.sum(eigenvals_reg > threshold * 10)
    participation_ratio = (eigenvals_reg.sum() ** 2) / (eigenvals_reg ** 2).sum()
    
    if verbose:
        print(f"\n✅ Regularized Matrix:")
        print(f"   Condition number: {new_cond:.2e}")
        print(f"   Eigenvalue range: [{eigenvals_reg.min():.2e}, {eigenvals_reg.max():.2e}]")
        print(f"   Improvement factor: {orig_cond/new_cond:.0f}x")
        print(f"   Eigenvalues truncated: {n_truncated}/{len(eigenvals)}")
        print(f"   Effective DOF: {effective_dof}")
        print(f"   Participation ratio: {participation_ratio:.1f}")
    
    info = {
        'original_condition': orig_cond,
        'regularized_condition': new_cond,
        'improvement_factor': orig_cond / new_cond,
        'n_truncated': n_truncated,
        'threshold': threshold,
        'effective_dof': effective_dof,
        'participation_ratio': participation_ratio,
        'eigenvals_original': eigenvals,
        'eigenvals_regularized': eigenvals_reg
    }
    
    return matrix_reg, info

def main():
    parser = argparse.ArgumentParser(
        description='Apply spectral regularization to phylogenetic covariance matrix',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default threshold (1%)
  python spectral_regularization.py --input covariance_matrix.txt --output covariance_regularized.txt
  
  # More aggressive regularization (0.1% threshold)
  python spectral_regularization.py --input covariance_matrix.txt --output covariance_regularized.txt --threshold 0.001
  
  # Check matrix without saving
  python spectral_regularization.py --input covariance_matrix.txt --check-only
        """
    )
    
    parser.add_argument('--input', required=True, help='Input covariance matrix file')
    parser.add_argument('--output', help='Output regularized matrix file')
    parser.add_argument('--threshold', type=float, default=0.01, 
                       help='Eigenvalue threshold as fraction of max (default: 0.01)')
    parser.add_argument('--check-only', action='store_true', 
                       help='Only analyze matrix without saving output')
    parser.add_argument('--save-info', help='Save regularization info as JSON')
    
    args = parser.parse_args()
    
    print(f"🧬 Spectral Regularization for Phylogenetic Covariance Matrix")
    print(f"   Input: {args.input}")
    
    # Load matrix
    print(f"\n📊 Loading matrix...")
    matrix = np.loadtxt(args.input)
    print(f"   Shape: {matrix.shape}")
    
    # Check if square
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Matrix must be square, got {matrix.shape}")
    
    # Apply regularization
    matrix_reg, info = spectral_regularize_matrix(matrix, args.threshold)
    
    # Save output
    if not args.check_only and args.output:
        print(f"\n💾 Saving regularized matrix...")
        np.savetxt(args.output, matrix_reg, fmt='%.10f')
        print(f"   Saved to: {args.output}")
    
    # Save info if requested
    if args.save_info:
        import json
        # Convert numpy arrays to lists for JSON serialization
        info_json = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                    for k, v in info.items()}
        
        with open(args.save_info, 'w') as f:
            json.dump(info_json, f, indent=2)
        print(f"   Info saved to: {args.save_info}")
    
    # Final recommendations
    print(f"\n🎯 Recommendations:")
    
    if info['regularized_condition'] > 1e6:
        print(f"   ⚠️  Matrix still poorly conditioned after regularization")
        print(f"   Consider using a smaller threshold (e.g., --threshold 0.001)")
    elif info['effective_dof'] < 10:
        print(f"   ⚠️  Very low effective DOF ({info['effective_dof']:.1f})")
        print(f"   Statistical inference may be unreliable")
    else:
        print(f"   ✅ Matrix successfully regularized!")
        print(f"   Suitable for phylogenetic GWAS analysis")
    
    if args.check_only:
        print(f"\n💡 To save regularized matrix, run without --check-only and specify --output")

if __name__ == "__main__":
    main()