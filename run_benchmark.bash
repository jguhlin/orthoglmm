#!/usr/bin/env bash
set -euo pipefail

# OrthoGLMM benchmark orchestrator.
# This script simulates phenotypes/gene predictors and runs the
# parity wrappers (phyloglm/phylolm, brms, MCMCglmm) in manageable chunks.
#
# Environment overrides (all declared below before use):
#   ROOT_DIR, BENCH_DIR, RESULTS_DIR, SPECIES_LIST, COV_MATRIX,
#   TREE_RAW, TREE_JITTER      – Paths to repo, benchmark module, inputs, outputs.
#   TOTAL_REPS                 – Number of simulated orthogroups/replicates (default 200).
#   SIM_LAMBDA                 – Pagel λ used when simulating traits (default 0.8).
#   SIM_PREVALENCE             – Trait prevalence for simulation (default 0.3).
#   SIM_EFFECT                 – True β used for presence/copy (default 1.2).
#   BENCH_CLEAN                – If 1, delete previous benchmark artifacts (default 1).
#   BRMS_CHUNK / BRMS_START    – Chunk sizing for brms wrappers (default 1 / 0).
#   BRMS_ADAPT_DELTA           – Stan target acceptance for brms (default 0.99).
#   BRMS_MAX_TREEDEPTH         – Stan tree depth cap (default 15).
#   MCMC_CHUNK / MCMC_START    – Chunk sizing for MCMCglmm wrappers (default 1 / 0).

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH_DIR="$ROOT_DIR/benchmarks"
RESULTS_DIR="$BENCH_DIR/results"
SPECIES_LIST="$ROOT_DIR/species_names.txt"
COV_MATRIX="$ROOT_DIR/covariance_matrix_new_regularized.txt"
TREE_RAW="$ROOT_DIR/SpeciesTree.tre"
TREE_JITTER="$RESULTS_DIR/SpeciesTree_jittered.tre"

# Editable knobs (tweak as needed, no external env overrides required)
TOTAL_REPS=200
SIM_LAMBDA=0.8
SIM_PREVALENCE=0.3
SIM_EFFECT=1.2
BENCH_CLEAN=1

# External tool scheduling (overnight full parity run)
BRMS_CHUNK=5
BRMS_START=0
BRMS_ADAPT_DELTA=0.99
BRMS_MAX_TREEDEPTH=15
MCMC_CHUNK=5
MCMC_START=0

# Calibrator settings (runs/test_tarball by default)
CALIB_GENOME_WIDE=${CALIB_GENOME_WIDE:-$ROOT_DIR/runs/test_tarball/genome_wide_stats.csv}
CALIB_PREP_NPZ=${CALIB_PREP_NPZ:-$ROOT_DIR/runs/test_tarball/prep.npz}
CALIB_OUT_PREFIX=${CALIB_OUT_PREFIX:-$ROOT_DIR/runs/test_tarball/calibrated_permode}
CALIB_N_NULL=${CALIB_N_NULL:-200000}
CALIB_NULL_BATCH=${CALIB_NULL_BATCH:-10000}
CALIB_SEED=${CALIB_SEED:-1337}

SIM_BASE="$RESULTS_DIR/sim_benchmark"
SIM_CSV_REL="results/$(basename "$SIM_BASE").csv"
SIM_SUMMARY="results/$(basename "$SIM_BASE")_summary.csv"
SIM_META="results/$(basename "$SIM_BASE")_meta.json"
SIM_CSV_ABS="$SIM_BASE.csv"
SIM_PRES_FILTER="$SIM_BASE"_presence_filtered.csv
SIM_COPY_FILTER="$SIM_BASE"_copy_filtered.csv
SIM_PRES_REL="results/$(basename "$SIM_PRES_FILTER")"
SIM_COPY_REL="results/$(basename "$SIM_COPY_FILTER")"
TREE_REL="results/$(basename "$TREE_JITTER")"

mkdir -p "$RESULTS_DIR"

bench_pixircmd() {
  (cd "$BENCH_DIR" && PIXI_CACHE_DIR=../.pixi/rattler-cache pixi run "$@")
}

if [[ "${BENCH_CLEAN}" == "1" ]]; then
  echo "[0/8] Cleaning previous benchmark artifacts under $RESULTS_DIR"
  rm -f "$RESULTS_DIR"/sim_* "$RESULTS_DIR"/benchmark_comparison_summary*.csv || true
fi

echo "[1/8] Building jittered species tree"
if [[ ! -f "$TREE_RAW" ]]; then
  echo "Species tree not found at $TREE_RAW" >&2
  exit 1
fi
TREE_RAW_ENV="$TREE_RAW" TREE_JITTER_ENV="$TREE_JITTER" pixi run python - <<'PY'
import os
import pathlib
import dendropy
root = pathlib.Path(os.environ['TREE_RAW_ENV'])
out = pathlib.Path(os.environ['TREE_JITTER_ENV'])
tree = dendropy.Tree.get(path=str(root), schema="newick")
tree.deroot()
tree.reroot_at_midpoint()
tree.seed_node.edge.length = 0.0
for edge in tree.postorder_edge_iter():
    if edge.length is None or edge.length <= 0:
        edge.length = 1e-6
tree.seed_node.edge.length = 0.0
out.parent.mkdir(parents=True, exist_ok=True)
tree.write(path=str(out), schema="newick")
print(f"Wrote jittered tree to {out}")
PY

echo "[2/8] Simulating benchmark dataset"
pixi run python "$BENCH_DIR/simulate_traits.py" \
  --species-list "$SPECIES_LIST" \
  --cov-matrix "$COV_MATRIX" \
  --n-replicates "$TOTAL_REPS" \
  --lambda "$SIM_LAMBDA" \
  --trait-prevalence "$SIM_PREVALENCE" \
  --effect-size "$SIM_EFFECT" \
  --mode both \
  --output-csv "$SIM_BASE.csv" \
  --summary-csv "$SIM_BASE"_summary.csv \
  --meta-json "$SIM_BASE"_meta.json

echo "[2.5/8] Filtering degenerate replicates for phyloglm/phylolm"
pixi run python "$BENCH_DIR/filter_degenerate.py" \
  --input-csv "$SIM_BASE.csv" \
  --mode presence \
  --output-csv "$SIM_PRES_FILTER" \
  --summary-json "$SIM_BASE"_presence_filtered_meta.json
if [[ -f "$SIM_BASE"_presence_filtered_meta.json ]]; then
  echo "Presence filter summary:"
  cat "$SIM_BASE"_presence_filtered_meta.json
fi

pixi run python "$BENCH_DIR/filter_degenerate.py" \
  --input-csv "$SIM_BASE.csv" \
  --mode copy \
  --output-csv "$SIM_COPY_FILTER" \
  --summary-json "$SIM_BASE"_copy_filtered_meta.json
if [[ -f "$SIM_BASE"_copy_filtered_meta.json ]]; then
  echo "Copy filter summary:"
  cat "$SIM_BASE"_copy_filtered_meta.json
fi

echo "[3/8] Running phyloglm/phylolm on all replicates"
bench_pixircmd Rscript run_phyloglm.R \
  --input-csv "$SIM_PRES_REL" \
  --tree "$TREE_REL" \
  --mode presence \
  --output-csv "$SIM_CSV_REL"_phyloglm_presence.csv

bench_pixircmd Rscript run_phyloglm.R \
  --input-csv "$SIM_COPY_REL" \
  --tree "$TREE_REL" \
  --mode copy \
  --output-csv "$SIM_CSV_REL"_phylolm_copy.csv

run_chunked_brms() {
  local mode=$1
  local chunk=$BRMS_CHUNK
  if (( chunk <= 0 )); then
    echo "Skipping brms $mode (BRMS_CHUNK <= 0)"
    return
  fi
  local start=$BRMS_START
  while (( start < TOTAL_REPS )); do
    local end=$((start + chunk - 1))
    if (( end >= TOTAL_REPS )); then end=$((TOTAL_REPS - 1)); fi
    local out="results/sim_brms_${mode}_chunk_${start}_${end}.csv"
    if [[ -f "$BENCH_DIR/$out" ]]; then
      echo "Skipping brms $mode chunk $start-$end (exists)"
      start=$((end + 1))
      continue
    fi
    echo "Running brms $mode chunk $start-$end"
    bench_pixircmd Rscript run_brms.R \
      --input-csv "$SIM_CSV_REL" \
      --tree "$TREE_REL" \
      --mode "$mode" \
      --output-csv "$out" \
      --iter 1000 --warmup 250 --chains 2 \
      --adapt-delta "$BRMS_ADAPT_DELTA" \
      --max-treedepth "$BRMS_MAX_TREEDEPTH" \
      --rep-start "$start" --rep-end "$end"
    start=$((end + 1))
  done
}

run_chunked_mcmc() {
  local mode=$1
  local chunk=$MCMC_CHUNK
  if (( chunk <= 0 )); then
    echo "Skipping MCMCglmm $mode (MCMC_CHUNK <= 0)"
    return
  fi
  local start=$MCMC_START
  while (( start < TOTAL_REPS )); do
    local end=$((start + chunk - 1))
    if (( end >= TOTAL_REPS )); then end=$((TOTAL_REPS - 1)); fi
    local out="results/sim_mcmcglmm_${mode}_chunk_${start}_${end}.csv"
    if [[ -f "$BENCH_DIR/$out" ]]; then
      echo "Skipping MCMCglmm $mode chunk $start-$end (exists)"
      start=$((end + 1))
      continue
    fi
    echo "Running MCMCglmm $mode chunk $start-$end"
    bench_pixircmd Rscript run_mcmcglmm.R \
      --input-csv "$SIM_CSV_REL" \
      --tree "$TREE_REL" \
      --mode "$mode" \
      --output-csv "$out" \
      --nitt 1500 --burnin 300 --thin 3 \
      --rep-start "$start" --rep-end "$end"
    start=$((end + 1))
  done
}

echo "[4/8] Running brms chunks (presence & copy)"
run_chunked_brms presence
run_chunked_brms copy

echo "[5/8] Running MCMCglmm chunks (presence & copy)"
run_chunked_mcmc presence || true
run_chunked_mcmc copy || true

echo "[6/8] Running OrthoGLMM Laplace baseline (presence & copy)"
pixi run python "$ROOT_DIR/benchmarks/run_orthoglmm_benchmark.py" \
  --input-csv "$SIM_CSV_ABS" \
  --species-list "$SPECIES_LIST" \
  --cov-matrix "$COV_MATRIX" \
  --output-prefix "$SIM_BASE"_orthoglmm \
  --mode both \
  --engine laplace

echo "[7/9] Summarizing benchmark accuracy metrics"
pixi run python "$ROOT_DIR/benchmarks/summarize_benchmarks.py" \
  --results-dir "$RESULTS_DIR" \
  --meta-json "$SIM_BASE"_meta.json \
  --output-csv "$RESULTS_DIR/benchmark_comparison_summary.csv" \
  --output-latest "$RESULTS_DIR/benchmark_comparison_summary_latest.csv"

echo "[8/9] Rebuilding per-mode calibrator"
if [[ -f "$CALIB_GENOME_WIDE" && -f "$CALIB_PREP_NPZ" ]]; then
  pixi run python "$ROOT_DIR/scripts/calibrate.py" \
    --genome-wide "$CALIB_GENOME_WIDE" \
    --prep-npz "$CALIB_PREP_NPZ" \
    --n-null "$CALIB_N_NULL" \
    --null-batch-size "$CALIB_NULL_BATCH" \
    --seed "$CALIB_SEED" \
    --out-prefix "$CALIB_OUT_PREFIX"
else
  echo "Calibrator inputs missing; skipping (expected $CALIB_GENOME_WIDE and $CALIB_PREP_NPZ)"
fi

echo "[9/9] Benchmark pipeline complete"
echo "Outputs stored under $RESULTS_DIR"
