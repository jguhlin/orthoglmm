#!/usr/bin/env bash
set -euo pipefail

# Bulk runner.
#
# Usage options (1000‑OG calibration ready):
#   1) Directory scan (recommended):
#        bash phoebe_run.sh /path/to/trees [species_list] [cov_matrix] [phenotype.tsv] [phenotype_col] [species_tree]
#      Scans for all files matching *_tree.txt and runs each orthogroup.
#   2) Legacy list + dir:
#        bash phoebe_run.sh og_list.txt /path/to/trees [species_list] [cov_matrix] [phenotype.tsv] [phenotype_col] [species_tree]
#
# Defaults for calibration:
#   - Permutations: parametric phenotype null (--perm-scheme param) with 200 repeats
#   - Count model: ZINB; node tests disabled for speed

# Parse arguments
if [[ $# -ge 1 && -d "${1}" ]]; then
  OG_LIST_FILE=""
  GENE_TREE_DIR="$1"; shift || true
else
  OG_LIST_FILE="${1:-}"
  [[ -n "${OG_LIST_FILE}" ]] && shift || true
  GENE_TREE_DIR="${1:-.}"; shift || true
fi

SPECIES_LIST=${1:-species_names_new.txt}; shift || true
COV_MATRIX=${1:-covariance_matrix_new_regularized.txt}; shift || true
PHENO_FILE=${1:-GC_master.csv}; shift || true
PHENO_COL=${1:-Eusocial}; shift || true
SPECIES_TREE=${1:-SpeciesTree.tre}; shift || true

CANARY_REPEATS=${CANARY_REPEATS:-200}
PERM_SCHEME=${PERM_SCHEME:-param}
PERM_TARGET_BLOCKS=${PERM_TARGET_BLOCKS:-32}
PERM_BLOCK_SWEEP=${PERM_BLOCK_SWEEP:-""}
THREADS=${THREADS:-2}

run_one() {
  local og="$1" tree_dir="$2"
  shift 2 || true
  local extra_opts=("$@")

  cmd=(
    pixi run python orthoglmm/pipeline.py
    --orthogroup_id "$og"
    --gene_tree_dir "$tree_dir"
    --species_list "$SPECIES_LIST"
    --cov_matrix "$COV_MATRIX"
    --phenotype_file "$PHENO_FILE"
    --phenotype_column "$PHENO_COL"
    --species_tree "$SPECIES_TREE"
    --master-seed 324726990
    --no-run-node-tests
    --posterior-samples 2000
    --svi-steps 2000
    --svi-early-stop
    --svi-early-window 50
    --svi-early-tol 1e-3
    --svi-min-steps 200
    --count-family zinb
    --run-canary-null
    --canary-repeats "$CANARY_REPEATS"
    --perm-scheme "$PERM_SCHEME"
    --threads "$THREADS"
    --output_file "results/${og}.json"
  )

  if [[ "$PERM_SCHEME" == "clade" ]]; then
    cmd+=(--perm-target-blocks "$PERM_TARGET_BLOCKS")
    [[ -n "$PERM_BLOCK_SWEEP" ]] && cmd+=(--perm-block-sweep "$PERM_BLOCK_SWEEP")
  fi

  cmd+=("${extra_opts[@]}")

  "${cmd[@]}"
}

mkdir -p results

if [[ -n "${OG_LIST_FILE}" ]]; then
  # Legacy: run OGs from list file
  if [[ ! -f "$OG_LIST_FILE" ]]; then
    echo "OG list file not found: $OG_LIST_FILE" >&2
    exit 2
  fi
  echo "Running OGs from list: $OG_LIST_FILE (trees in $GENE_TREE_DIR)" >&2
  while read -r OG; do
    [[ -z "$OG" || "$OG" =~ ^# ]] && continue
    TREE_PATH="$GENE_TREE_DIR/${OG}_tree.txt"
    if [[ ! -f "$TREE_PATH" ]]; then
      echo "[skip] $OG: missing gene tree $TREE_PATH" >&2
      continue
    fi
    echo "[run] $OG" >&2
    run_one "$OG" "$GENE_TREE_DIR"
  done < "$OG_LIST_FILE"
else
  # Scan directory for *_tree.txt and run each OG
  echo "Scanning $GENE_TREE_DIR for *_tree.txt files" >&2
  shopt -s nullglob
  TREE_FILES=("$GENE_TREE_DIR"/*_tree.txt)
  if [[ ${#TREE_FILES[@]} -eq 0 ]]; then
    echo "No *_tree.txt files found in $GENE_TREE_DIR" >&2
    exit 2
  fi
  IFS=$'\n' TREE_FILES=($(printf '%s\n' "${TREE_FILES[@]}" | sort))
  unset IFS
  for TREE_PATH in "${TREE_FILES[@]}"; do
    OG=$(basename "$TREE_PATH" | sed 's/_tree.txt$//')
    echo "[run] $OG" >&2
    run_one "$OG" "$GENE_TREE_DIR"
  done
  shopt -u nullglob
fi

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
