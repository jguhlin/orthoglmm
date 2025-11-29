#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then
  echo "Usage: $0 species_tree gene_family_matrix lambda output_dir" >&2
  exit 1
fi
TREE=$1
MATRIX=$2
LAMBDA=$3
OUTDIR=$4
mkdir -p "$OUTDIR"
cafe5 --tree "$TREE" --infile "$MATRIX" --fixed_lambda "$LAMBDA" --output_prefix "$OUTDIR"
