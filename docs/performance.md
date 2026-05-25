# Performance & Scaling

## Null suite sizing
- Legacy `parametric` runs with `--n-null 200000` can complete in minutes on modern CPUs thanks to streaming JAX batch draws, but this is not the target inferential backend. Solver-statistic calibration will be slower because it reruns the deterministic solver under the null.
- Increase `--null-batch-size` if you have >64 GB RAM; decrease for laptops.

## Chunked Parquet writing
- Solver: use `--out-format both` and merge shards with `orthoglmm-merge-parquet`.
- Calibrator: inspect `_null_chunks.parquet` to audit z-score dispersion. Keep chunk counts ≤ 10k to bound RAM.

## Benchmark harness
`pixi run bench-laplace --n 200 --reps 5` reports iterations/sec and memory usage for synthetic OG batches. Use it to tune `--ridge-lambda` and `--rho-blend` defaults per dataset.

## Nextflow tips
- Set `NXF_OPTS="-Xms2g -Xmx6g"` for tarball-scale runs.
- Use `-resume` + cached `prep.npz` to skip repeated prep steps.

Future work: GPU-backed SVI configuration examples, multi-node Nextflow queue templates.
