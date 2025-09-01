
import argparse
import glob
import subprocess
import json
import pandas as pd
from tqdm import tqdm
import os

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
