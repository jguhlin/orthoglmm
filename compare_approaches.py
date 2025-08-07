#!/usr/bin/env python3
"""
Compare the original vs corrected approach on the same data
to demonstrate the effect of proper effective sample size correction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def analyze_correction_effect():
    """Compare original vs corrected results"""
    
    print("📊 Comparing Original vs Corrected Approach")
    
    # Load original results
    original_results = pd.read_csv('test_run_results.csv')
    original_internal = original_results[original_results['test_type'] == 'internal_node'].copy()
    
    print(f"\n🔍 Original Results Summary:")
    print(f"   Total internal nodes: {len(original_internal)}")
    print(f"   Significant (p<0.05): {sum(original_internal['p_bayes'] < 0.05)}")
    print(f"   Significance rate: {sum(original_internal['p_bayes'] < 0.05) / len(original_internal):.1%}")
    
    # Calculate what the corrected p-values would be
    print(f"\n🧮 Applying Effective Sample Size Corrections...")
    
    # Global effective sample size from our analysis
    global_effective_n = 3.1  # From earlier analysis
    total_species = 470
    
    corrected_p_values = []
    effective_ns = []
    reduction_factors = []
    
    for _, row in original_internal.iterrows():
        clade_size = row['n_in_node']
        
        # Estimate effective sample size for this clade
        base_fraction = clade_size / total_species
        base_effective = base_fraction * global_effective_n
        
        # Apply hierarchical penalties
        if clade_size <= 5:
            hierarchical_penalty = 0.3
        elif clade_size <= 10:
            hierarchical_penalty = 0.5
        elif clade_size <= 20:
            hierarchical_penalty = 0.7
        else:
            hierarchical_penalty = 0.9
        
        clade_effective_n = max(1.0, base_effective * hierarchical_penalty)
        effective_ns.append(clade_effective_n)
        reduction_factors.append(clade_size / clade_effective_n)
        
        # Apply correction to p-value
        raw_p = row['p_bayes']
        
        if clade_effective_n < 3:
            correction_factor = 0.1  # Very conservative
        elif clade_effective_n < 5:
            correction_factor = 0.3
        elif clade_effective_n < 10:
            correction_factor = 0.6
        else:
            correction_factor = 0.8
        
        # Conservative correction: make small effective samples much less significant
        corrected_p = min(1.0, raw_p / correction_factor)
        corrected_p_values.append(corrected_p)
    
    # Add corrected values to dataframe
    original_internal['effective_n'] = effective_ns
    original_internal['reduction_factor'] = reduction_factors
    original_internal['p_corrected'] = corrected_p_values
    original_internal['significant_original'] = original_internal['p_bayes'] < 0.05
    original_internal['significant_corrected'] = original_internal['p_corrected'] < 0.05
    
    print(f"\n📈 Effective Sample Size Analysis:")
    print(f"   Mean effective n: {np.mean(effective_ns):.1f}")
    print(f"   Median effective n: {np.median(effective_ns):.1f}")
    print(f"   Mean reduction factor: {np.mean(reduction_factors):.1f}x")
    
    # Count by effective size bins
    for threshold in [1, 2, 3, 5]:
        count = sum(1 for e in effective_ns if e <= threshold)
        sig_count = sum(1 for i, e in enumerate(effective_ns) 
                       if e <= threshold and corrected_p_values[i] < 0.05)
        print(f"   Effective n ≤ {threshold}: {count} nodes, {sig_count} significant after correction")
    
    print(f"\n🎯 Correction Results:")
    original_sig = sum(original_internal['significant_original'])
    corrected_sig = sum(original_internal['significant_corrected'])
    print(f"   Original significant: {original_sig} ({original_sig/len(original_internal):.1%})")
    print(f"   Corrected significant: {corrected_sig} ({corrected_sig/len(original_internal):.1%})")
    print(f"   Reduction: {original_sig - corrected_sig} fewer significant results")
    print(f"   Reduction rate: {(original_sig - corrected_sig)/original_sig:.1%}")
    
    # Show most affected cases
    original_internal['p_ratio'] = original_internal['p_corrected'] / original_internal['p_bayes']
    most_affected = original_internal.nlargest(10, 'p_ratio')
    
    print(f"\n⚠️  Most Affected by Correction (Top 10):")
    for _, row in most_affected.iterrows():
        print(f"   n={row['n_in_node']:.0f}, eff_n={row['effective_n']:.1f}: "
              f"p={row['p_bayes']:.4f} → {row['p_corrected']:.4f} "
              f"({row['p_ratio']:.1f}x worse)")
    
    # Create visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Effective vs nominal sample size
    ax1.scatter(original_internal['n_in_node'], original_internal['effective_n'], alpha=0.7)
    ax1.plot([0, original_internal['n_in_node'].max()], [0, original_internal['n_in_node'].max()], 
             'r--', alpha=0.5, label='1:1 line')
    ax1.set_xlabel('Nominal Sample Size')
    ax1.set_ylabel('Effective Sample Size')
    ax1.set_title('Effective vs Nominal Sample Size')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. P-value comparison
    ax2.scatter(original_internal['p_bayes'], original_internal['p_corrected'], alpha=0.7)
    ax2.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='1:1 line')
    ax2.axhline(y=0.05, color='orange', linestyle='--', alpha=0.7, label='α=0.05')
    ax2.axvline(x=0.05, color='orange', linestyle='--', alpha=0.7)
    ax2.set_xlabel('Original P-value')
    ax2.set_ylabel('Corrected P-value')
    ax2.set_title('P-value Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Sample size vs significance
    sig_orig = original_internal[original_internal['significant_original']]
    nonsig_orig = original_internal[~original_internal['significant_original']]
    sig_corr = original_internal[original_internal['significant_corrected']]
    nonsig_corr = original_internal[~original_internal['significant_corrected']]
    
    ax3.scatter(nonsig_orig['n_in_node'], [1]*len(nonsig_orig), alpha=0.5, label='Original Non-sig', color='lightblue')
    ax3.scatter(sig_orig['n_in_node'], [1.1]*len(sig_orig), alpha=0.5, label='Original Sig', color='blue')
    ax3.scatter(nonsig_corr['n_in_node'], [0.9]*len(nonsig_corr), alpha=0.5, label='Corrected Non-sig', color='lightcoral')
    ax3.scatter(sig_corr['n_in_node'], [1.0]*len(sig_corr), alpha=0.5, label='Corrected Sig', color='red')
    ax3.set_xlabel('Sample Size')
    ax3.set_ylabel('Method')
    ax3.set_title('Significance by Sample Size')
    ax3.set_yticks([0.9, 1.0, 1.1])
    ax3.set_yticklabels(['Corrected', 'Corrected', 'Original'])
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Reduction factor distribution
    ax4.hist(original_internal['reduction_factor'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax4.axvline(x=np.mean(reduction_factors), color='red', linestyle='--', 
                label=f'Mean: {np.mean(reduction_factors):.1f}x')
    ax4.set_xlabel('Reduction Factor (Nominal/Effective)')
    ax4.set_ylabel('Count')
    ax4.set_title('Sample Size Reduction Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('correction_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Visualization saved: correction_comparison.png")
    
    # Save corrected results
    original_internal.to_csv('corrected_comparison_results.csv', index=False)
    print(f"📁 Corrected results saved: corrected_comparison_results.csv")
    
    # Statistical test for improvement
    # McNemar's test for paired significance results
    # Contingency table: [both_sig, orig_only_sig], [corrected_only_sig, both_nonsig]
    both_sig = sum((original_internal['significant_original']) & (original_internal['significant_corrected']))
    orig_only = sum((original_internal['significant_original']) & (~original_internal['significant_corrected']))
    corr_only = sum((~original_internal['significant_original']) & (original_internal['significant_corrected']))
    both_nonsig = sum((~original_internal['significant_original']) & (~original_internal['significant_corrected']))
    
    print(f"\n🧪 McNemar's Test for Correction Effect:")
    print(f"   Both significant: {both_sig}")
    print(f"   Original only: {orig_only}")
    print(f"   Corrected only: {corr_only}")
    print(f"   Both non-significant: {both_nonsig}")
    
    if orig_only + corr_only > 0:
        mcnemar_stat = (abs(orig_only - corr_only) - 1)**2 / (orig_only + corr_only)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)
        print(f"   McNemar statistic: {mcnemar_stat:.3f}")
        print(f"   P-value: {mcnemar_p:.6f}")
        
        if mcnemar_p < 0.05:
            print(f"   ✅ Significant difference in significance rates")
        else:
            print(f"   ❌ No significant difference detected")

def main():
    analyze_correction_effect()
    print(f"\n🎉 Analysis complete!")

if __name__ == "__main__":
    main()