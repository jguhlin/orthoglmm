# Run With Nextflow

Nextflow is useful when you want a portable DAG, automatic retries, publish
directories, and resource traces. In OrthoGLMM, Nextflow should wrap the same
CLI primitives used by local and SLURM runs:

```text
prepare_data_cli
orthoglmm-solver
orthoglmm make-tasks
orthoglmm run-tasks
orthoglmm merge-null
orthoglmm apply-null
orthoglmm summarize
```

The repository's historical `main.nf` currently covers an older
`filter_verify` workflow. Treat it as a compatibility example. For production
calibrated runs, prefer a project-specific Nextflow workflow using the pattern
below.

## 1. Enable Trace And Timeline

In `nextflow.config`:

```groovy
trace {
  enabled = true
  file = "${params.output_dir}/provenance/nextflow_trace.tsv"
  overwrite = true
}

timeline {
  enabled = true
  file = "${params.output_dir}/provenance/nextflow_timeline.html"
}

report {
  enabled = true
  file = "${params.output_dir}/provenance/nextflow_report.html"
}

process {
  executor = 'slurm'
  cpus = 1
  memory = '8 GB'
  time = '4h'
  errorStrategy = 'retry'
  maxRetries = 1
}
```

Nextflow trace fields such as `realtime`, `%cpu`, `rss`, `peak_rss`, and
`exit` are the primary workflow-level time/RAM audit. Keep OrthoGLMM
`solver_summary.json` and null chunk metadata too; they explain row counts and
statistical settings.

## 2. Prepare Process

```groovy
process PREPARE {
  publishDir "${params.output_dir}/work", mode: 'copy'

  output:
  path "prep.npz"
  path "prep_meta.json"

  script:
  """
  pixi run python -m orthoglmm.prepare_data_cli \
    --species-list ${params.species_list} \
    --cov-matrix ${params.cov_matrix} \
    --phenotype-file ${params.phenotype_file} \
    --phenotype-column ${params.trait} \
    --out-prefix prep
  """
}
```

## 3. Observed Scan Chunks

Use a channel of chunk indices:

```groovy
Channel
  .from(0..<params.scan_chunks)
  .set { scan_chunk_ids }
```

Process:

```groovy
process SOLVE_CHUNK {
  tag "scan_${chunk_id}"
  cpus 1
  memory { params.scan_memory ?: '8 GB' }
  time { params.scan_time ?: '4h' }
  publishDir "${params.output_dir}/og/chunks/chunk_${chunk_id}", mode: 'copy'

  input:
  path prep_npz
  val chunk_id

  output:
  tuple val(chunk_id),
        path("genome_wide_stats.parquet"),
        path("genome_wide_stats.csv"),
        path("solver_meta.json"),
        path("solver_summary.json")

  script:
  """
  pixi run orthoglmm-solver \
    --prep-npz ${prep_npz} \
    --count-matrix ${params.count_matrix} \
    --matrix-cache ${params.matrix_cache} \
    --matrix-read-batch-size ${params.matrix_read_batch_size ?: 20000} \
    --solver-backend ${params.solver_backend ?: 'reverse_score'} \
    --output-dir . \
    --chunk-index ${chunk_id} \
    --n-chunks ${params.scan_chunks} \
    --out-format both \
    --auto-rho \
    --resume
  """
}
```

The `solver_summary.json` output is important. It records assigned feature
counts, result rows, backend counts, wall time, and process max RSS.

## 4. Merge Observed Chunks

```groovy
process MERGE_SCAN {
  publishDir "${params.output_dir}/og", mode: 'copy'

  input:
  path parquet_files

  output:
  path "genome_wide_stats.parquet"

  script:
  """
  pixi run orthoglmm-merge-parquet \
    ${parquet_files.join(' ')} \
    --output genome_wide_stats.parquet \
    --source-column shard
  """
}
```

Depending on your workflow shape, collect chunk Parquet files with
`collect()` before `MERGE_SCAN`.

## 5. Create And Run Null Tasks

Build the manifest once:

```groovy
process MAKE_NULL_TASKS {
  publishDir "${params.output_dir}/og/tasks", mode: 'copy'

  input:
  path prep_npz
  path genome_wide

  output:
  path "manifest.json"
  path "chunks"

  script:
  """
  pixi run orthoglmm make-tasks \
    --task-output-dir . \
    -- \
    --genome-wide ${genome_wide} \
    --prep-npz ${prep_npz} \
    --count-matrix ${params.count_matrix} \
    --matrix-cache ${params.matrix_cache} \
    --calibration-backend solver_permutation \
    --species-tree ${params.species_tree} \
    --trait-name ${params.trait} \
    --solver-backend ${params.solver_backend ?: 'reverse_score'} \
    --solver-null-scheme ${params.solver_null_scheme ?: 'auto'} \
    --solver-null-binning ${params.solver_null_binning ?: 'auto'} \
    --solver-null-n-chunks ${params.null_chunks} \
    --solver-null-ogs ${params.solver_null_ogs ?: 400} \
    --solver-reps-per-bin ${params.solver_reps_per_bin ?: 10} \
    --solver-null-perms ${params.solver_null_perms ?: 1000} \
    --solver-null-min-pool ${params.solver_null_min_pool ?: 1000} \
    --out-prefix calibrated
  """
}
```

The `auto` values are resolved when `make-tasks` builds the manifest. With
`params.species_tree`, they become `fixed_trait_clade` plus `hybrid` binning;
without it, they become `phylo_matched` plus `matched` binning. Nextflow owns
the scheduling and retry policy. OrthoGLMM owns deterministic task assignment,
settings hashes, and null-shard validation through the manifest.

Then run chunks with another index channel:

```groovy
Channel
  .from(0..<params.null_chunks)
  .set { null_chunk_ids }
```

```groovy
process RUN_NULL_CHUNK {
  tag "null_${chunk_id}"
  cpus 1
  memory { params.null_memory ?: '8 GB' }
  time { params.null_time ?: '8h' }
  publishDir "${params.output_dir}/og/tasks/chunks", mode: 'copy'

  input:
  path manifest
  val chunk_id

  output:
  path "chunks/chunk*"

  script:
  """
  pixi run orthoglmm run-tasks \
    --task-manifest ${manifest} \
    --chunk-indices ${chunk_id} \
    --workers 1 \
    --resume
  """
}
```

## 6. Merge And Apply

```groovy
process APPLY_NULLS {
  publishDir "${params.output_dir}/og", mode: 'copy'

  input:
  path manifest
  path null_chunks

  output:
  path "merged_nulls.parquet"
  path "calibrated_genome_wide_stats.csv"
  path "calibrated_genome_wide_stats.parquet"
  path "calibrated_top_candidates.csv"
  path "calibrated_calibrator.json"
  path "calibrated_summary.json"

  script:
  """
  pixi run orthoglmm merge-null \
    --task-manifest ${manifest} \
    --out merged_nulls.parquet

  pixi run orthoglmm apply-null \
    --task-manifest ${manifest} \
    --null-input merged_nulls.parquet \
    --out-prefix calibrated

  pixi run orthoglmm summarize \
    --results calibrated_genome_wide_stats.csv \
    --out calibrated_summary.json
  """
}
```

## 7. GPU Guidance

Do not request GPUs by default. Current production workloads are dominated by
CPU-friendly row-wise solver calls, sparse matrix streaming, file I/O, and many
small independent chunks. A GPU often sits idle or loses time to transfer and
compilation overhead.

Request a GPU only for an explicit benchmark showing improvement on your
cluster, and only when:

- the environment has a GPU-enabled JAX/JAXLIB build;
- the process is dominated by large batched dense linear algebra;
- observed and null jobs use the same backend and numerical settings;
- CPU and GPU results have been compared on a representative subset.

There is no maintained GPU Nextflow profile in this repository. Treat GPU use as
experimental performance tuning, not as the recommended production path.

## 8. What To Archive

Archive:

- `nextflow_trace.tsv`, `nextflow_timeline.html`, and `nextflow_report.html`;
- every `solver_summary.json`;
- every null chunk sidecar JSON;
- `manifest.json`;
- `merged_nulls.parquet`;
- calibrated CSV/Parquet outputs;
- `calibrated_summary.json` and `calibrated_calibrator.json`;
- the exact Nextflow config and params file used for the run.
