# Performance & Scaling

## Null suite sizing
- Legacy `parametric` runs with `--n-null 200000` can complete in minutes on modern CPUs thanks to streaming JAX batch draws, but this is not the target inferential backend. Solver-statistic calibration will be slower because it reruns the deterministic solver under the null.
- Solver-permutation calibration scales with actual solver calls: representative OGs × null phenotypes × modes. On the 400-species bacteria/diazotrophy benchmark, matched calibration with ~80 representative mode-OGs × 25 null phenotypes ran at roughly 0.3-0.5 solver calls/sec on one CPU node.
- Use `--solver-null-task fit` with `--solver-null-n-chunks` for larger budgets. Each fit shard writes null z statistics; a final `--solver-null-task apply` job combines shards and emits calibrated outputs.

## Chunked output
- Solver: use `--out-format both` and merge shards with `orthoglmm-merge-parquet`.
- Calibrator: write solver-null shards as `.parquet` when PyArrow is installed, or `.csv` for dependency-light runs. Keep chunks small enough that the final apply step can load all null z rows comfortably.

## Benchmark harness
`pixi run bench-laplace --n 200 --reps 5` reports iterations/sec and memory usage for synthetic OG batches. Use it to tune `--ridge-lambda` and `--rho-blend` defaults per dataset.

## Nextflow tips
- Set `NXF_OPTS="-Xms2g -Xmx6g"` for tarball-scale runs.
- Use `-resume` + cached `prep.npz` to skip repeated prep steps.

The legacy SVI path is not the genome-wide performance target; benchmark and tune the deterministic solver/calibration path first.
