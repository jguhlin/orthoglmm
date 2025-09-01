
import argparse
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd
from tqdm import tqdm

def run_all_analyses(gene_tree_dir: str, output_csv: str):
    """
    Runs the orthoglmm pipeline for all orthogroups found in a directory
    and compiles the results into a single CSV file.

    Args:
        gene_tree_dir: Directory containing the orthogroup gene tree files.
        output_csv: Path to save the final aggregated results CSV.
    """
    print(f"--- Running Full Analysis --- ")
    print(f"Searching for orthogroup trees in: {gene_tree_dir}")

    # 1. Find all orthogroup tree files
    orthogroup_files = glob.glob(f"{gene_tree_dir}/OG*.txt")
    if not orthogroup_files:
        print(f"Error: No orthogroup files found in '{gene_tree_dir}'. Exiting.")
        return

    print(f"Found {len(orthogroup_files)} orthogroups to analyze.")

    all_results = []
    # 2. Loop through each orthogroup and run the pipeline
    for tree_file in tqdm(orthogroup_files, desc="Analyzing Orthogroups"):
        orthogroup_id = os.path.basename(tree_file).replace("_tree.txt", "")
        
        command = [
            'python',
            'orthoglmm/pipeline.py',
            '--orthogroup_id',
            orthogroup_id,
            '--gene_tree_dir',
            gene_tree_dir
        ]

        try:
            process = subprocess.run(
                command, check=True, capture_output=True, text=True
            )
            # The last line of stdout should be our JSON result
            result_line = process.stdout.strip().split('\n')[-1]
            result = json.loads(result_line)
            all_results.append(result)
        except (subprocess.CalledProcessError, json.JSONDecodeError, IndexError) as e:
            print(f"\nError processing {orthogroup_id}: {e}")
            print(f"   STDOUT: {process.stdout}")
            print(f"   STDERR: {process.stderr}")
            all_results.append({"orthogroup_id": orthogroup_id, "error": str(e)})

    # 3. Compile results into a DataFrame and save
    print(f"\n--- Analysis Complete --- ")
    if not all_results:
        print("No results were generated.")
        return

    results_df = pd.DataFrame(all_results)

    # --- Multiple testing correction ---
    def normal_cdf(x: np.ndarray) -> np.ndarray:
        return 0.5 * np.erfc(-x / np.sqrt(2))

    def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
        n = len(pvals)
        order = np.argsort(pvals)
        ranked = pvals[order]
        adj = ranked * n / (np.arange(1, n + 1))
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        out = np.empty_like(adj)
        out[order] = np.clip(adj, 0, 1)
        return out

    effect_cols = [c for c in results_df.columns if c.endswith("_effect")]
    for eff_col in effect_cols:
        ci_low = eff_col.replace("_effect", "_ci_low")
        ci_high = eff_col.replace("_effect", "_ci_high")
        if ci_low not in results_df.columns or ci_high not in results_df.columns:
            continue
        se = (results_df[ci_high] - results_df[ci_low]) / (2 * 1.96)
        se = se.replace(0, np.nan)
        z = results_df[eff_col] / se
        pvals = 2 * (1 - normal_cdf(np.abs(z)))
        pval_col = eff_col.replace("_effect", "_pval")
        fdr_col = eff_col.replace("_effect", "_fdr")
        results_df[pval_col] = pvals
        valid = results_df[pval_col].notna()
        if valid.any():
            results_df.loc[valid, fdr_col] = benjamini_hochberg(results_df.loc[valid, pval_col].values)

    print(f"Saving {len(results_df)} results to {output_csv}")
    results_df.to_csv(output_csv, index=False)
    print("\nDone.")

def main():
    parser = argparse.ArgumentParser(
        description="Run the full orthoglmm analysis pipeline on all orthogroups.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--gene_tree_dir", default="./data", 
                        help="Directory containing the orthogroup gene tree files.")
    parser.add_argument("--output_csv", default="orthogroup_results.csv", 
                        help="Path to save the final aggregated results CSV.")
    
    args = parser.parse_args()

    run_all_analyses(args.gene_tree_dir, args.output_csv)

if __name__ == "__main__":
    main()
