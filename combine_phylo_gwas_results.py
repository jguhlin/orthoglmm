#!/usr/bin/env python3
"""
Post-hoc aggregation of phylogenetic GWAS results from Nextflow pipeline
Efficiently combines results from thousands of individual orthogroup analyses
"""

import pandas as pd
import numpy as np
import glob
import os
import sys
from pathlib import Path
import argparse
from typing import List, Tuple, Dict
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging

def setup_logging(verbose: bool = False):
    """Setup logging configuration"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    return logging.getLogger(__name__)

def read_single_result_file(file_path: str) -> Tuple[str, pd.DataFrame, str]:
    """
    Read a single result file and return orthogroup ID, data, and any error
    """
    try:
        # Extract orthogroup ID from filename
        og_id = Path(file_path).stem.replace('_results', '')
        
        # Read results
        df = pd.read_csv(file_path)
        df['orthogroup_id'] = og_id
        df['source_file'] = file_path
        
        return og_id, df, None
        
    except Exception as e:
        return None, None, f"{file_path}: {str(e)}"

def read_results_parallel(result_files: List[str], max_workers: int = 4) -> Tuple[List[pd.DataFrame], List[str]]:
    """
    Read result files in parallel for faster processing
    """
    logger = logging.getLogger(__name__)
    
    all_results = []
    failed_files = []
    
    logger.info(f"Reading {len(result_files)} result files using {max_workers} workers...")
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_file = {executor.submit(read_single_result_file, file_path): file_path 
                         for file_path in result_files}
        
        # Process completed tasks
        for i, future in enumerate(as_completed(future_to_file)):
            if (i + 1) % 1000 == 0:
                logger.info(f"Processed {i + 1}/{len(result_files)} files...")
                
            og_id, df, error = future.result()
            
            if error is None:
                all_results.append(df)
            else:
                failed_files.append(error)
    
    logger.info(f"Successfully read {len(all_results)} files, {len(failed_files)} failed")
    return all_results, failed_files

def compute_fdr_corrections(p_values: np.ndarray, alpha: float = 0.05) -> Dict:
    """
    Compute False Discovery Rate corrections
    """
    from scipy.stats import false_discovery_control
    
    # Benjamini-Hochberg FDR
    try:
        fdr_bh = false_discovery_control(p_values, alpha=alpha, method='bh')
    except:
        # Fallback manual implementation
        n = len(p_values)
        sorted_indices = np.argsort(p_values)
        sorted_pvals = p_values[sorted_indices]
        
        fdr_bh = np.zeros(n, dtype=bool)
        for i in range(n-1, -1, -1):
            threshold = (i + 1) / n * alpha
            if sorted_pvals[i] <= threshold:
                fdr_bh[sorted_indices[:i+1]] = True
                break
    
    return {
        'fdr_bh': fdr_bh,
        'n_significant_fdr': int(fdr_bh.sum()),
        'fdr_threshold': alpha
    }

def compute_summary_statistics(df: pd.DataFrame, p_threshold: float = 0.05) -> Dict:
    """
    Compute comprehensive summary statistics
    """
    logger = logging.getLogger(__name__)
    
    stats = {}
    
    # Overall statistics
    stats['total_tests'] = len(df)
    stats['total_orthogroups'] = df['orthogroup_id'].nunique()
    stats['p_threshold'] = p_threshold
    
    # Test type breakdown
    test_type_counts = df['test_type'].value_counts()
    for test_type, count in test_type_counts.items():
        stats[f'n_{test_type}_tests'] = count
    
    # Significance statistics
    significant_mask = df['p_bayes'] < p_threshold
    stats['n_significant'] = int(significant_mask.sum())
    stats['percent_significant'] = float(significant_mask.mean() * 100)
    
    # By test type
    for test_type in df['test_type'].unique():
        mask = df['test_type'] == test_type
        sig_mask = mask & significant_mask
        stats[f'n_{test_type}_significant'] = int(sig_mask.sum())
        stats[f'percent_{test_type}_significant'] = float(sig_mask.sum() / mask.sum() * 100)
    
    # Orthogroups with any significant association
    orthogroups_with_sig = df[significant_mask]['orthogroup_id'].nunique()
    stats['orthogroups_with_significance'] = orthogroups_with_sig
    stats['percent_orthogroups_significant'] = float(orthogroups_with_sig / stats['total_orthogroups'] * 100)
    
    # P-value distribution
    stats['min_p_value'] = float(df['p_bayes'].min())
    stats['median_p_value'] = float(df['p_bayes'].median())
    stats['mean_p_value'] = float(df['p_bayes'].mean())
    
    # Effect size statistics
    stats['mean_effect_size'] = float(df['mean_effect'].mean())
    stats['median_effect_size'] = float(df['mean_effect'].median())
    
    logger.info(f"Summary: {stats['n_significant']}/{stats['total_tests']} significant tests ({stats['percent_significant']:.1f}%)")
    logger.info(f"Orthogroups: {stats['orthogroups_with_significance']}/{stats['total_orthogroups']} with significance ({stats['percent_orthogroups_significant']:.1f}%)")
    
    return stats

def create_orthogroup_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create summary table with best result per orthogroup
    """
    logger = logging.getLogger(__name__)
    logger.info("Creating orthogroup summary...")
    
    # Group by orthogroup and get summary statistics
    orthogroup_summary = []
    
    for og_id, group in df.groupby('orthogroup_id'):
        # Find most significant test
        min_p_idx = group['p_bayes'].idxmin()
        best_row = group.loc[min_p_idx]
        
        summary = {
            'orthogroup_id': og_id,
            'min_p_value': group['p_bayes'].min(),
            'num_tests': len(group),
            'num_significant': (group['p_bayes'] < 0.05).sum(),
            'best_test_type': best_row['test_type'],
            'best_test_label': best_row.get('test_label', best_row.get('node_label', 'unknown')),
            'best_effect': best_row['mean_effect'],
            'best_ci_lower': best_row['ci_lower'],
            'best_ci_upper': best_row['ci_upper'],
            'test_types': list(group['test_type'].unique()),
            'has_significant_root': (group[group['test_type'] == 'root_test']['p_bayes'] < 0.05).any(),
            'has_significant_internal': (group[group['test_type'] == 'internal_node']['p_bayes'] < 0.05).any(),
            'source_files': list(group['source_file'].unique())
        }
        
        orthogroup_summary.append(summary)
    
    summary_df = pd.DataFrame(orthogroup_summary)
    summary_df['significant'] = summary_df['min_p_value'] < 0.05
    summary_df = summary_df.sort_values('min_p_value')
    
    logger.info(f"Created summary for {len(summary_df)} orthogroups")
    return summary_df

def save_results(combined_df: pd.DataFrame, orthogroup_summary: pd.DataFrame, 
                stats: Dict, failed_files: List[str], output_prefix: str, 
                p_threshold: float = 0.05):
    """
    Save all results to files
    """
    logger = logging.getLogger(__name__)
    
    # Ensure output directory exists
    output_dir = Path(output_prefix).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save complete results
    logger.info("Saving complete results...")
    combined_df.to_csv(f"{output_prefix}_all_results.csv", index=False)
    logger.info(f"✅ All results: {output_prefix}_all_results.csv")
    
    # Save significant results only
    significant_df = combined_df[combined_df['p_bayes'] < p_threshold]
    significant_df.to_csv(f"{output_prefix}_significant_results.csv", index=False)
    logger.info(f"✅ Significant results: {output_prefix}_significant_results.csv ({len(significant_df)} tests)")
    
    # Save orthogroup summary
    orthogroup_summary.to_csv(f"{output_prefix}_orthogroup_summary.csv", index=False)
    logger.info(f"✅ Orthogroup summary: {output_prefix}_orthogroup_summary.csv")
    
    # Save statistics
    stats_df = pd.DataFrame([stats])
    stats_df.to_csv(f"{output_prefix}_summary_statistics.csv", index=False)
    logger.info(f"✅ Summary statistics: {output_prefix}_summary_statistics.csv")
    
    # Save failed files log
    if failed_files:
        with open(f"{output_prefix}_failed_files.txt", 'w') as f:
            f.write("Failed files and errors:\n")
            f.write("=" * 50 + "\n")
            for error in failed_files:
                f.write(f"{error}\n")
        logger.warning(f"⚠️  Failed files: {output_prefix}_failed_files.txt ({len(failed_files)} files)")
    
    # Save a comprehensive report
    with open(f"{output_prefix}_analysis_report.txt", 'w') as f:
        f.write("PHYLOGENETIC GWAS ANALYSIS REPORT\n")
        f.write("="*50 + "\n\n")
        
        f.write("DATASET OVERVIEW:\n")
        f.write(f"  Total tests performed: {stats['total_tests']:,}\n")
        f.write(f"  Total orthogroups analyzed: {stats['total_orthogroups']:,}\n")
        f.write(f"  Failed analyses: {len(failed_files):,}\n\n")
        
        f.write("TEST TYPE BREAKDOWN:\n")
        for test_type in combined_df['test_type'].unique():
            n_tests = stats.get(f'n_{test_type}_tests', 0)
            n_sig = stats.get(f'n_{test_type}_significant', 0)
            pct_sig = stats.get(f'percent_{test_type}_significant', 0)
            f.write(f"  {test_type}: {n_tests:,} tests, {n_sig:,} significant ({pct_sig:.1f}%)\n")
        f.write("\n")
        
        f.write("SIGNIFICANCE SUMMARY:\n")
        f.write(f"  Significant tests (p < {p_threshold}): {stats['n_significant']:,} / {stats['total_tests']:,} ({stats['percent_significant']:.1f}%)\n")
        f.write(f"  Orthogroups with ANY significant test: {stats['orthogroups_with_significance']:,} / {stats['total_orthogroups']:,} ({stats['percent_orthogroups_significant']:.1f}%)\n")
        f.write(f"  Most significant p-value: {stats['min_p_value']:.2e}\n")
        f.write(f"  Median p-value: {stats['median_p_value']:.2e}\n\n")
        
        f.write("TOP 10 MOST SIGNIFICANT ASSOCIATIONS:\n")
        top_10 = combined_df.nsmallest(10, 'p_bayes')
        f.write(f"{'Orthogroup':<15} {'Type':<12} {'P-value':<12} {'Effect':<8} {'Label':<30}\n")
        f.write("-" * 80 + "\n")
        for _, row in top_10.iterrows():
            label = str(row.get('test_label', row.get('node_label', 'unknown')))[:28]
            f.write(f"{row['orthogroup_id']:<15} {row['test_type']:<12} {row['p_bayes']:<12.2e} {row['mean_effect']:<8.3f} {label:<30}\n")
    
    logger.info(f"✅ Analysis report: {output_prefix}_analysis_report.txt")

def main():
    """Main aggregation function"""
    parser = argparse.ArgumentParser(
        description="Aggregate phylogenetic GWAS results from Nextflow pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic aggregation
    python combine_phylo_gwas_results.py \\
        --results-pattern "results/*_results.csv" \\
        --output-prefix combined_results/genome_wide \\
        --verbose

    # With custom significance threshold and parallel processing
    python combine_phylo_gwas_results.py \\
        --results-pattern "phylo_gwas_output/*/OG*_results.csv" \\
        --output-prefix final_results/phylo_gwas_combined \\
        --p-threshold 0.01 \\
        --max-workers 8 \\
        --compute-fdr \\
        --verbose

    # From directory of results
    python combine_phylo_gwas_results.py \\
        --results-dir results_directory \\
        --output-prefix combined/genome_wide_analysis
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--results-pattern', 
                           help='Glob pattern for result files (e.g., "results/*_results.csv")')
    input_group.add_argument('--results-dir', 
                           help='Directory containing result files (will search for *_results.csv)')
    
    # Output options
    parser.add_argument('--output-prefix', required=True,
                       help='Output file prefix (directory will be created if needed)')
    
    # Analysis options
    parser.add_argument('--p-threshold', type=float, default=0.05,
                       help='P-value threshold for significance (default: 0.05)')
    parser.add_argument('--compute-fdr', action='store_true',
                       help='Compute FDR corrections (slower for large datasets)')
    
    # Performance options
    parser.add_argument('--max-workers', type=int, default=4,
                       help='Maximum number of parallel workers (default: 4)')
    parser.add_argument('--verbose', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.verbose)
    
    # Find result files
    if args.results_pattern:
        result_files = glob.glob(args.results_pattern)
        logger.info(f"Found {len(result_files)} files matching pattern: {args.results_pattern}")
    else:
        result_files = glob.glob(os.path.join(args.results_dir, "*_results.csv"))
        logger.info(f"Found {len(result_files)} result files in: {args.results_dir}")
    
    if len(result_files) == 0:
        logger.error("No result files found!")
        sys.exit(1)
    
    # Read all results
    all_results, failed_files = read_results_parallel(result_files, args.max_workers)
    
    if len(all_results) == 0:
        logger.error("No valid result files could be read!")
        sys.exit(1)
    
    # Combine results
    logger.info("Combining all results...")
    combined_df = pd.concat(all_results, ignore_index=True)
    logger.info(f"Combined dataset: {len(combined_df):,} total tests from {combined_df['orthogroup_id'].nunique():,} orthogroups")
    
    # Add FDR corrections if requested
    if args.compute_fdr:
        logger.info("Computing FDR corrections...")
        fdr_results = compute_fdr_corrections(combined_df['p_bayes'].values, args.p_threshold)
        combined_df['fdr_significant'] = fdr_results['fdr_bh']
        logger.info(f"FDR significant tests: {fdr_results['n_significant_fdr']}")
    
    # Compute summary statistics
    stats = compute_summary_statistics(combined_df, args.p_threshold)
    if args.compute_fdr:
        stats.update(fdr_results)
    
    # Create orthogroup summary
    orthogroup_summary = create_orthogroup_summary(combined_df)
    
    # Save all results
    save_results(combined_df, orthogroup_summary, stats, failed_files, 
                args.output_prefix, args.p_threshold)
    
    # Final summary
    logger.info("\n" + "="*60)
    logger.info("PHYLOGENETIC GWAS AGGREGATION COMPLETE")
    logger.info("="*60)
    logger.info(f"📊 Total tests: {stats['total_tests']:,}")
    logger.info(f"🧬 Total orthogroups: {stats['total_orthogroups']:,}")
    logger.info(f"✅ Significant tests: {stats['n_significant']:,} ({stats['percent_significant']:.1f}%)")
    logger.info(f"🏆 Orthogroups with significance: {stats['orthogroups_with_significance']:,} ({stats['percent_orthogroups_significant']:.1f}%)")
    if failed_files:
        logger.warning(f"⚠️  Failed files: {len(failed_files)}")
    logger.info(f"💾 Results saved with prefix: {args.output_prefix}")

if __name__ == "__main__":
    main()