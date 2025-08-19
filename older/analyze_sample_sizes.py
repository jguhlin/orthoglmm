#!/usr/bin/env python3
"""
Analyze relationship between sample sizes and statistical significance
to determine if small nodes should be filtered and whether phylogenetic
relatedness matrix captures small sample size issues.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def main():
    print("📊 Analyzing sample sizes and significance patterns...")
    
    # Load results
    results = pd.read_csv('test_run_results.csv')
    
    # Filter to internal node tests only (exclude root test)
    internal_nodes = results[results['test_type'] == 'internal_node'].copy()
    
    # Define significance threshold
    alpha = 0.05
    internal_nodes['significant'] = internal_nodes['p_bayes'] < alpha
    
    print(f"\n🔢 Sample Size Summary:")
    print(f"   Total internal nodes tested: {len(internal_nodes)}")
    print(f"   Significant nodes: {internal_nodes['significant'].sum()}")
    print(f"   Non-significant nodes: {(~internal_nodes['significant']).sum()}")
    
    # Analyze sample sizes
    sample_sizes = internal_nodes['n_in_node'].values
    significant_mask = internal_nodes['significant'].values
    
    print(f"\n📈 Sample Size Distribution:")
    print(f"   Overall range: {sample_sizes.min()} - {sample_sizes.max()}")
    print(f"   Overall median: {np.median(sample_sizes)}")
    print(f"   Overall mean: {np.mean(sample_sizes):.1f}")
    
    sig_sizes = sample_sizes[significant_mask]
    nonsig_sizes = sample_sizes[~significant_mask]
    
    print(f"\n   Significant nodes:")
    print(f"     Range: {sig_sizes.min()} - {sig_sizes.max()}")
    print(f"     Median: {np.median(sig_sizes)}")
    print(f"     Mean: {np.mean(sig_sizes):.1f}")
    
    print(f"\n   Non-significant nodes:")
    print(f"     Range: {nonsig_sizes.min()} - {nonsig_sizes.max()}")
    print(f"     Median: {np.median(nonsig_sizes)}")
    print(f"     Mean: {np.mean(nonsig_sizes):.1f}")
    
    # Statistical test for difference in sample sizes
    stat, p_value = stats.mannwhitneyu(sig_sizes, nonsig_sizes, alternative='two-sided')
    print(f"\n🧪 Mann-Whitney U test (significant vs non-significant sample sizes):")
    print(f"   U-statistic: {stat}")
    print(f"   P-value: {p_value:.6f}")
    
    # Count nodes by size bins
    print(f"\n📊 Sample Size Distribution by Significance:")
    size_bins = [0, 3, 5, 10, 15, 20, 30, 100]
    
    for i in range(len(size_bins) - 1):
        lower, upper = size_bins[i], size_bins[i+1]
        if i == len(size_bins) - 2:  # Last bin
            mask = (sample_sizes > lower)
            bin_label = f">{lower}"
        else:
            mask = (sample_sizes > lower) & (sample_sizes <= upper)
            bin_label = f"{lower+1}-{upper}"
        
        bin_count = mask.sum()
        bin_sig = (mask & significant_mask).sum()
        bin_sig_rate = bin_sig / bin_count if bin_count > 0 else 0
        
        print(f"   n={bin_label}: {bin_count} nodes, {bin_sig} significant ({bin_sig_rate:.1%})")
    
    # Analyze very small nodes specifically
    very_small_mask = sample_sizes <= 5
    very_small_count = very_small_mask.sum()
    very_small_sig = (very_small_mask & significant_mask).sum()
    very_small_sig_rate = very_small_sig / very_small_count if very_small_count > 0 else 0
    
    print(f"\n⚠️  Very Small Nodes (n≤5):")
    print(f"   Count: {very_small_count}")
    print(f"   Significant: {very_small_sig} ({very_small_sig_rate:.1%})")
    
    # Show specific very small significant nodes
    very_small_sig_nodes = internal_nodes[very_small_mask & significant_mask]
    if len(very_small_sig_nodes) > 0:
        print(f"\n   Details of significant very small nodes:")
        for _, row in very_small_sig_nodes.iterrows():
            print(f"     n={row['n_in_node']}: p={row['p_bayes']:.4f}, effect={row['mean_effect']:.3f}")
    
    # Create visualizations
    plt.style.use('default')
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Histogram of sample sizes by significance
    ax1.hist(nonsig_sizes, bins=20, alpha=0.7, label='Non-significant', color='lightblue')
    ax1.hist(sig_sizes, bins=20, alpha=0.7, label='Significant', color='orange')
    ax1.set_xlabel('Sample Size (n_in_node)')
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution of Sample Sizes')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Box plot comparing sample sizes
    data_for_box = [nonsig_sizes, sig_sizes]
    ax2.boxplot(data_for_box, labels=['Non-significant', 'Significant'])
    ax2.set_ylabel('Sample Size (n_in_node)')
    ax2.set_title('Sample Size Comparison')
    ax2.grid(True, alpha=0.3)
    
    # 3. Scatter plot: sample size vs p-value
    ax3.scatter(internal_nodes['n_in_node'], internal_nodes['p_bayes'], 
               c=internal_nodes['significant'], cmap='RdYlBu', alpha=0.7)
    ax3.axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='α=0.05')
    ax3.set_xlabel('Sample Size (n_in_node)')
    ax3.set_ylabel('P-value (Bayesian)')
    ax3.set_title('Sample Size vs P-value')
    ax3.set_yscale('log')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Significance rate by sample size bins
    bin_centers = []
    sig_rates = []
    bin_counts = []
    
    for i in range(len(size_bins) - 1):
        lower, upper = size_bins[i], size_bins[i+1]
        if i == len(size_bins) - 2:  # Last bin
            mask = (sample_sizes > lower)
            center = lower + 5  # Approximate center for visualization
        else:
            mask = (sample_sizes > lower) & (sample_sizes <= upper)
            center = (lower + upper) / 2
        
        bin_count = mask.sum()
        if bin_count > 0:
            bin_sig_rate = (mask & significant_mask).sum() / bin_count
            bin_centers.append(center)
            sig_rates.append(bin_sig_rate)
            bin_counts.append(bin_count)
    
    bars = ax4.bar(range(len(bin_centers)), sig_rates, alpha=0.7, color='skyblue')
    ax4.set_xlabel('Sample Size Bin')
    ax4.set_ylabel('Significance Rate')
    ax4.set_title('Significance Rate by Sample Size')
    ax4.set_xticks(range(len(bin_centers)))
    ax4.set_xticklabels([f'{int(c)}' for c in bin_centers])
    ax4.grid(True, alpha=0.3)
    
    # Add count labels on bars
    for i, (bar, count) in enumerate(zip(bars, bin_counts)):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'n={count}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('sample_size_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Visualization saved: sample_size_analysis.png")
    
    # Correlation analysis
    correlation = stats.spearmanr(internal_nodes['n_in_node'], internal_nodes['p_bayes'])
    print(f"\n🔗 Spearman correlation (sample size vs p-value):")
    print(f"   Correlation coefficient: {correlation.correlation:.4f}")
    print(f"   P-value: {correlation.pvalue:.6f}")
    
    # Effect size analysis for small vs large nodes
    small_effects = internal_nodes[internal_nodes['n_in_node'] <= 5]['mean_effect'].abs()
    large_effects = internal_nodes[internal_nodes['n_in_node'] > 20]['mean_effect'].abs()
    
    if len(small_effects) > 0 and len(large_effects) > 0:
        effect_stat, effect_p = stats.mannwhitneyu(small_effects, large_effects, alternative='two-sided')
        print(f"\n📈 Effect Size Analysis (|mean_effect|):")
        print(f"   Small nodes (n≤5): median={np.median(small_effects):.3f}")
        print(f"   Large nodes (n>20): median={np.median(large_effects):.3f}")
        print(f"   Mann-Whitney U test p-value: {effect_p:.6f}")
    
    # Final recommendations
    print(f"\n🎯 Recommendations:")
    
    if very_small_sig_rate > 0.8:  # If >80% of very small nodes are significant
        print(f"   ⚠️  HIGH CONCERN: {very_small_sig_rate:.1%} of very small nodes (n≤5) are significant")
        print(f"       This suggests potential overfitting or inflated Type I error rates")
        print(f"       Consider filtering nodes with n≤5 or n≤10")
    elif very_small_sig_rate > 0.5:  # If >50% are significant
        print(f"   ⚠️  MODERATE CONCERN: {very_small_sig_rate:.1%} of very small nodes are significant")
        print(f"       Monitor carefully, consider minimum n=5 threshold")
    else:
        print(f"   ✅ Reasonable pattern: {very_small_sig_rate:.1%} of very small nodes are significant")
    
    if correlation.pvalue < 0.05 and correlation.correlation < -0.3:
        print(f"   ⚠️  Strong negative correlation between sample size and p-values detected")
        print(f"       Phylogenetic relatedness matrix may not fully control for sample size effects")
    elif correlation.pvalue < 0.05:
        print(f"   ✅ Weak correlation detected - phylogenetic matrix appears effective")
    else:
        print(f"   ✅ No significant correlation - phylogenetic matrix controls sample size effects well")
    
    print(f"\n🎉 Analysis complete!")

if __name__ == "__main__":
    main()