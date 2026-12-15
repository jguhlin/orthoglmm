# Interpret Outputs

This tutorial explains the files written by OrthoGLMM production runs and how
to decide whether an analysis is ready to interpret biologically.

## Directory Shape

A one-command pipeline run writes:

```text
RUN_ROOT/
  pipeline_summary.json
  summary_files.txt
  TraitA/
    work/
      prep.npz
      prep_meta.json
    output/
      genome_wide_stats.csv
      genome_wide_stats.parquet
      solver_meta.json
      solver_summary.json
      calibrated_genome_wide_stats.csv
      calibrated_genome_wide_stats.parquet
      calibrated_top_candidates.csv
      calibrated_calibrator.json
      calibrated_summary.json
      qq/
      summary_files.txt
```

A sharded SLURM or Nextflow run usually has separate observed chunks and
calibration tasks:

```text
RUN_ROOT/
  og/
    chunks/chunk_*/genome_wide_stats.parquet
    chunks/chunk_*/solver_summary.json
    genome_wide_stats.parquet
    tasks/manifest.json
    tasks/chunks/chunk*.parquet
    merged_nulls.parquet
    calibrated_genome_wide_stats.csv
    calibrated_genome_wide_stats.parquet
    calibrated_top_candidates.csv
    calibrated_calibrator.json
    calibrated_summary.json
```

## Raw Solver Results

`genome_wide_stats.*` contains uncalibrated association statistics. Use it for
debugging, ranking, and calibration input, not final claims.

Useful columns:

- `orthogroup_id` or `feature_id`: tested feature;
- `test_mode`: presence/absence, copy number, duplication, xenolog, or
  feature-specific mode;
- `model_family`: Bernoulli, Gaussian, score, or backend-specific family;
- `effect`, `beta`, `z_score`: direction and effect-size diagnostics;
- `p_value` or `p_val`: raw Wald/score p-value;
- `solver_backend`: exact PQL, reverse score, or fallback backend;
- `convergence_status`, `solver_failed`, `convergence_warning`: model health.

Raw p-values are not comparable across solver settings as final evidence. Use
calibrated empirical p/q values for inference.

## Calibrated Results

`calibrated_genome_wide_stats.*` is the primary inference table.

Use these columns first:

- `empirical_p`: empirical calibrated p-value from matched solver nulls;
- `empirical_q`: FDR-adjusted empirical p-value;
- `calibration_status`: whether calibration was applied successfully;
- `calibration_mode`: pooled, matched, hybrid, or fallback mode;
- `calibration_null_pool_size`: number of null statistics used for the row or
  bin;
- `empirical_p_floor`: smallest possible p-value for that null pool;
- `empirical_p_floor_censored`: whether the row is at the floor;
- `effect` and `direction`: sign and biological direction;
- `testable`, `too_rare`, `nearly_fixed`, `low_effective_sample`,
  `high_missingness`: QC flags.

Interpretation rule:

```text
final hit = empirical_q passes your threshold
            + calibration_status is acceptable
            + solver/convergence flags are acceptable
            + the feature is biologically and technically interpretable
```

Do not treat a row at the empirical p-value floor as infinitely strong. It means
the null depth was not high enough to distinguish that row from other floor
rows. Use the adaptive null-depth tools if the floor changes interpretation.

## Candidate Tables

`calibrated_top_candidates.csv` is a ranked convenience table. It is useful for
review and annotation, but it is not a separate statistical result. If a row in
the top-candidates table disagrees with `calibrated_genome_wide_stats.csv`, use
the genome-wide table as the source of truth.

## Calibration Summaries

Open:

```bash
pixi run python -m json.tool RUN_ROOT/og/calibrated_summary.json | less
pixi run python -m json.tool RUN_ROOT/og/calibrated_calibrator.json | less
```

Check:

- row counts by `test_mode`;
- count of rows with finite `empirical_p` and `empirical_q`;
- count of calibration failures;
- null-pool sizes by mode/bin;
- p-value floor occupancy;
- KS distance and QQ diagnostics;
- tail lambda descriptors.

For structured binary traits, do not use presence/absence median
`lambda_gc` as the only pass/fail metric. Follow
[Calibration QC Standards](../calibration-qc-standards.md).

## Runtime And RAM

`solver_summary.json` records:

- `runtime.elapsed_seconds`;
- `runtime.user_cpu_seconds`;
- `runtime.system_cpu_seconds`;
- `runtime.rss_mb` when Linux `/proc` is available;
- `runtime.max_rss_mb`;
- input chunk window and assigned feature counts;
- output row counts and backend counts.

`pipeline_summary.json` records:

- pipeline driver runtime;
- one `step_records[]` entry for each prepare, solver, calibrate, QQ, and
  summarize subprocess;
- child-process CPU deltas;
- cumulative child max-RSS counters.

For SLURM and Nextflow runs, scheduler accounting is more authoritative than
Python process accounting:

```bash
sacct -j "$JOB_ID" --format=JobID,JobName%32,State,ExitCode,Elapsed,MaxRSS
```

Nextflow users should archive `trace.tsv`, `timeline.html`, and `report.html`.

## Chunk Completeness

Observed scan chunks are complete when every expected chunk has:

```text
genome_wide_stats.csv or genome_wide_stats.parquet
solver_meta.json
solver_summary.json
```

Solver-null chunks are complete when:

```text
tasks/manifest.json exists
tasks/chunks/chunk*.parquet or chunk*.csv covers all manifest chunks
merged_nulls.parquet exists
calibrated_genome_wide_stats.csv exists
```

Quick check:

```bash
pixi run python - <<'PY'
import json
from pathlib import Path

root = Path("RUN_ROOT/og")
manifest = json.loads((root / "tasks/manifest.json").read_text())
expected = manifest["n_chunks"]
chunks = list((root / "tasks/chunks").glob("chunk*.parquet"))
print("null chunks", len(chunks), "/", expected)
print("merged", (root / "merged_nulls.parquet").exists())
print("calibrated", (root / "calibrated_genome_wide_stats.csv").exists())
PY
```

## When To Run More Nulls

Run more null depth when:

- many candidate rows are at `empirical_p_floor`;
- `empirical_q` is dominated by the floor rather than observed rank;
- bins near your discovery threshold have small `calibration_null_pool_size`;
- QQ/tail diagnostics show the tail is under-resolved.

Plan depth:

```bash
pixi run orthoglmm predict-null-depth \
  --results RUN_ROOT/og/calibrated_genome_wide_stats.parquet \
  --target-q 0.10 0.05 0.01 \
  --reps-per-bin 10 \
  --safety-margin 0.05 \
  --out RUN_ROOT/provenance/null_depth_projection.csv
```

Then create additional tasks:

```bash
pixi run orthoglmm plan-adaptive-nulls \
  --results RUN_ROOT/og/calibrated_genome_wide_stats.parquet \
  --task-manifest RUN_ROOT/og/tasks/manifest.json \
  --task-output-dir RUN_ROOT/og/tasks_adaptive
```

Apply the same merge/apply pattern after those chunks finish.

## GPU Interpretation

A GPU does not change the interpretation of results. If you use one
experimentally, record:

- CPU and GPU software environment;
- observed and null backend settings;
- wall time and peak memory for the same representative subset;
- numerical agreement of effect signs, z-scores, p-values, and calibrated
  ranks.

Do not mix CPU observed scans with GPU null scans unless you have validated
that the backend and numerical behavior are equivalent for the statistic being
calibrated.

## Exploratory shortlists

Each trait has top 100 and top 1,000 tables for both feature–mode pairs and
families. The tables rank eligible rows by absolute z-score, breaking ties
by feature ID and mode. Check `tie_min` and `tie_max` for ties that cross
the cutoff. The family table keeps the strongest row per parent family,
using the feature ID when no parent is recorded. A high-ranking sibling
alone does not establish recovery of a specific gene.

Read the signed score alongside the test mode. Carrier counts measure
presence in each phenotype group, even for copy-number tests. Inspect the
count distribution before interpreting dosage. The standard pipeline leaves
origin coverage and gain coincidence as `NA`. These fields require input
scores with reconstruction evidence. Missing evidence is unknown.

Shortlist rank is exploratory. Use the calibrated results and their
diagnostics for significance claims.
