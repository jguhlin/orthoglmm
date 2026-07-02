# Performance & Scaling

## Null suite sizing
- Legacy `parametric` runs with `--n-null 200000` can complete in minutes on modern CPUs thanks to streaming JAX batch draws, but this is not the target inferential backend. Solver-statistic calibration will be slower because it reruns the deterministic solver under the null.
- Solver-permutation calibration scales with actual solver calls: representative OGs × null phenotypes × modes. On the 400-species bacteria/diazotrophy benchmark, matched calibration with ~80 representative mode-OGs × 25 null phenotypes ran at roughly 0.3-0.5 solver calls/sec on one CPU node.
- Use `--solver-null-task fit` with `--solver-null-n-chunks` for larger budgets. Each fit shard writes null z statistics; a final `--solver-null-task apply` job combines shards and emits calibrated outputs.

## Chunked output
- Solver: use `--out-format both` and merge shards with `pixi run orthoglmm-merge-parquet`.
- Calibrator: write solver-null shards as `.parquet` when PyArrow is installed, or `.csv` for dependency-light runs. Keep chunks small enough that the final apply step can load all null z rows comfortably.
- Matrix scans now stream result rows for count/feature-matrix input instead of retaining the full result table in memory. Checkpoints remain separate CSV snapshots for resume.

## Matrix caches for 10k-genome runs
- Build a MatrixStore cache once, outside SLURM array tasks: `--matrix-cache cache/features.sparse.cache --build-matrix-cache --matrix-cache-layout sparse`.
- Reuse the same `--matrix-cache` for observed scan chunks and solver-permutation calibration fit/apply tasks. Do not let many array tasks build the same cache concurrently.
- Use sparse layout for mostly-zero feature/count matrices; dense layout remains compatible and can be faster for genuinely dense matrices.
- Start with `--matrix-read-batch-size 20000` and lower to `5000` if MaxRSS is still high. Keep array concurrency low until one representative chunk has acceptable MaxRSS and wall time.
- For 10k genomes, leave `--solver-backend auto --max-pql-dim 512` unless deliberately validating exact dense PQL on a small subset.

## Fast tier-1 screen backend
- `--solver-backend reverse_score` and its alias `pc_score` run a fast trait-as-response score screen: `trait ~ feature + BUSCO/covariates/phylogenetic PCs`.
- This is intended for high-throughput tier-1 scans and solver-permutation calibration, not as a silent replacement for exact feature-as-response PQL. Output rows record `solver_model=reverse_score`, `screen_backend=reverse_score`, and the screen trait/feature families.
- Use the same backend for observed scans and `scripts/calibrate.py --calibration-backend solver_permutation`; calibration accepts the same `--solver-backend reverse_score` setting.
- Direction is the sign of the standardized reverse score coefficient: positive means the feature is associated with larger or positive trait values after nuisance adjustment.
- For publication tables, use the screen to prioritize candidates, then exact-refit shortlisted features where the dense PQL guard allows it or where a later sparse tree-state refit backend is available.

## Exact PQL/Firth confirmation
- Exact dense PQL is still the right path for shortlist confirmation when species count is below the dense guard. It is not the intended all-feature backend for 10k-genome scans.
- `--pql-iterations`, `--solver-maxiter`, `--firth-policy`, `--firth-max-iter`, and `--firth-tol` are exposed on solver, calibrator, pipeline, and `orthoglmm scan` commands. Defaults preserve the legacy exact path: three PQL outer iterations and Firth refit for every Bernoulli exact model.
- `--firth-policy auto` skips the Firth refit for easy Bernoulli rows and keeps it for sparse, separated, nonfinite, or poorly converged rows. Treat this as a statistical setting: observed scans and solver-permutation null shards must use the same value.
- Duplicate exact responses within a scan process are memoized, which helps packed meta-family and null workloads where many rows collapse to the same species response vector.
- The PQL Newton step reuses the same dense Hessian while trying damping values, avoiding repeated Hessian construction during line search without changing the solved objective.

## JAX shape stability
- Prefer `--pad-length` for full-size production runs when species count is fixed across OGs. Padding to the full species count keeps the solver input shape stable and avoids repeated XLA compilation as carrier counts vary across orthogroups.
- For node scans, set `--node-screen-pad-nodes` to a fixed value near the expected upper node count, or let the default round to powers of two. This reduces JAX screen recompilation while keeping memory bounded.
- Use `--worker-threads 1` when running process-level parallel node scans or calibration shards. Multiple processes each starting multi-threaded JAX workers can oversubscribe CPU cores and inflate memory.
- Keep solver-permutation calibration in fit/apply shards for final runs. The fit step is embarrassingly parallel, while the apply step loads null z shards once and avoids refitting the observed scan.
- For expensive node scans, use `--node-null-task fit-nulls` with a separate observed-only run (`--node-null-perms 0`) and a final `--node-null-task apply`. This avoids recomputing observed node fits in every null shard.
- Treat `--node-prefilter-topk`, `--node-screen-topk`, and `--node-screen-backend` as statistical settings, not just speed knobs. The observed scan and all null-only shards must use the same values because the null is calibrated to the searched candidate set.
- On the 400-species bacteria/diazotrophy stress run, a top-5 observed node scan with `--node-prefilter-topk 128 --node-screen-topk 8 --no-run-stepwise` completed in about 12 seconds on one worker, and two null-only shards with two permutations each completed in about 16 seconds per shard. The exact top-20, top-64-screened null run was intentionally stopped after several minutes, so large bacteria node-null scans should be treated as batch jobs.

## v1 mammal scale reference
The May 30, 2026 mammal v1 count-matrix run processed 52,155 orthogroups in two modes. The one-command shallow run completed in about 38.6 minutes with peak RSS below 1 GB; a deeper fixed-trait/clade calibration used eight fit shards and an apply step, with the apply step peaking near 630 MB. Use these figures as rough CPU-node expectations, not hard guarantees.

## Benchmark harness
`pixi run bench-solver --n 200 --reps 5` reports iterations/sec and memory usage for synthetic OG batches. Use it to tune `--ridge-lambda` and `--rho-blend` defaults per dataset.

## Nextflow tips
- Set `NXF_OPTS="-Xms2g -Xmx6g"` for tarball-scale runs.
- Use `-resume` + cached `prep.npz` to skip repeated prep steps.

The legacy SVI path is not the genome-wide performance target; benchmark and tune the deterministic solver/calibration path first.
