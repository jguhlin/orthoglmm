pixi run python analysis/null_suite.py \
  --replicates 100 \
  --threads 8 \
  --jobs 1 \
  --count-family auto \
  --canary-stat z_beta \
  --run-canary-null \
  --canary-repeats 100 \
  --perm-scheme param \
  --posterior-samples 600 \
  --svi-steps 600 \
  --mvn-jitter 1e-2 \
  --calibration-file calibrator_zbeta.json \
  --pipeline-extra \
  --vi-guide-presence meanfield \
  --vi-guide-counts meanfield \
  --no-laplace-refine

# Rebuild calibrator from the latest nulls
pixi run python analysis/build_isotonic_calibrator.py \
  --null-dir null_suite \
  --out calibrator_zbeta.json

# Quick calibration report including calibrated columns
pixi run python analysis/evaluate_null_suite.py \
  --summary null_suite/null_suite_summary.csv \
  --columns presence_empirical copynumber_empirical presence_iso copynumber_iso
