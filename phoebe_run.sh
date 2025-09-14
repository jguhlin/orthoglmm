#!/usr/bin/env bash
set -euo pipefail

# Quick 10-OG calibration test for students.
# - Runs main tests only (no node tests) to keep runtime predictable.
# - Uses clade-blocked canary permutations for empirical p-values.
# - Aggregates results, computes lambda GC, and generates QQ plots.
# - Writes per-OG text summaries with gating and PPCs.

OG_LIST_FILE=${1:-test_ogs.txt}
GENE_TREE_DIR=${2:-.}
SPECIES_LIST=${3:-species_names_new.txt}
COV_MATRIX=${4:-covariance_matrix_new_regularized.txt}
PHENO_FILE=${5:-GC_master.csv}
PHENO_COL=${6:-Eusocial}
SPECIES_TREE=${7:-SpeciesTree.tre}

if [[ ! -f "$OG_LIST_FILE" ]]; then
  echo "OG list file not found: $OG_LIST_FILE" >&2
  exit 2
fi

mkdir -p results

echo "Running OGs from: $OG_LIST_FILE" >&2
while read -r OG; do
  [[ -z "$OG" || "$OG" =~ ^# ]] && continue
  TREE_PATH="$GENE_TREE_DIR/${OG}_tree.txt"
  if [[ ! -f "$TREE_PATH" ]]; then
    echo "[skip] $OG: missing gene tree $TREE_PATH" >&2
    continue
  fi
  echo "[run] $OG" >&2
  pixi run python orthoglmm/pipeline.py \
    --orthogroup_id "$OG" \
    --gene_tree_dir "$GENE_TREE_DIR" \
    --species_list "$SPECIES_LIST" \
    --cov_matrix "$COV_MATRIX" \
    --phenotype_file "$PHENO_FILE" \
    --phenotype_column "$PHENO_COL" \
    --species_tree "$SPECIES_TREE" \
    --master-seed 324726990 \
    --no-run-node-tests \
    --posterior-samples 2000 \
    --svi-steps 2000 \
    --svi-early-stop --svi-early-window 50 --svi-early-tol 1e-3 --svi-min-steps 200 \
    --count-family zinb \
    --run-canary-null --canary-repeats 50 --perm-scheme clade --perm-target-blocks 16 --perm-block-sweep 8,16,32 \
    --threads 2 \
    --output_file "results/${OG}.json"
done < "$OG_LIST_FILE"

# Aggregate and generate calibration outputs
pixi run python orthoglmm/concat_results.py \
  --results_glob 'results/OG*.json' \
  --summary_csv results/summary_main_tests.csv \
  --nodes_csv results/summary_node_tests.csv \
  --metrics_csv results/summary_metrics.csv

# QQ plots for Bayesian and empirical p-values
pixi run python -m orthoglmm.qq_plots \
  --summary_csv results/summary_main_tests.csv \
  --nodes_csv results/summary_node_tests.csv \
  --outdir results/qq_plots

# Per-OG text summaries with gating and PPCs
for jf in results/OG*.json; do
  [[ -f "$jf" ]] || continue
  pixi run python summarize_result.py "$jf" --alpha 0.05 --emp-alpha 0.10 --metrics_csv results/summary_metrics.csv > "${jf%.json}.summary.txt" || true
done

echo "Done. Outputs in ./results" >&2
