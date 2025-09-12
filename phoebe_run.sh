#!/usr/bin/env bash
set -euo pipefail

pixi run python orthoglmm/pipeline.py \
  --orthogroup_id OG0002002 \
  --gene_tree_dir . \
  --species_list species_names_new.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --master-seed 324726990 \
  # Add per-OG phenotype permutations for empirical p-values when sanity-checking random OGs
  --run-canary-null --canary-repeats 20 \
  --node-min-balance 0.3 \
  --posterior-samples 2000 \
  --count-family nb \
  --svi-steps 1500 \
  --svi-early-stop --svi-early-window 50 --svi-early-tol 1e-3 --svi-min-steps 200 \
  --node-svi-steps 1000 \
  --node-posterior-samples 250 \
  --node-prefilter --node-prefilter-topk 300 --node-prefilter-min-abs-z 1.0 \
  --node-second-pass laplace --node-second-pass-topk 100 --node-second-pass-min-abs-z 1.5 \
  --node-order score \
  --min_clade_size 20 \
  # Recommended stricter node settings during random OG checks to avoid degenerate splits
  --node-require-both-classes --node-min-pos-per-side 2 \
  --node-min-balance 0.35 \
  --node-early-stop --node-early-stop-p 0.05 --node-early-stop-patience 50 \
  --node-parallel-workers 2 --node-parallel-mode by_depth --node-batch-size 32 \
  --progress-every 50 --threads 2 \
  --oom-recovery --oom-recovery-factor 0.5 --clear-caches-every 25 \
  --output_file OG0002002.json --verbose
