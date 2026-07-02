# Run On SLURM

This tutorial shows the scheduler-friendly production pattern. The key rule is
that SLURM only orchestrates chunks; the statistical work is still done by the
same OrthoGLMM CLIs used locally.

Use one unique run root per launch:

```bash
export RUN_ROOT=/path/to/runs/trait_a_20260702
export TRAIT=TraitA
export SPECIES_LIST=/path/to/inputs/species.txt
export PRM=/path/to/inputs/phylo_relatedness_matrix.tsv
export PHENOTYPES=/path/to/inputs/traits.tsv
export SPECIES_TREE=/path/to/inputs/species_tree.nwk
export COUNT_MATRIX=/path/to/inputs/orthogroup_counts.tsv
export MATRIX_CACHE="$RUN_ROOT/cache/features.sparse.cache"
mkdir -p "$RUN_ROOT"/{work,og/chunks,logs,slurm,provenance}
```

## 1. Prepare Once

Run this as a normal batch job or an interactive allocation:

```bash
pixi run python -m orthoglmm.prepare_data_cli \
  --species-list "$SPECIES_LIST" \
  --cov-matrix "$PRM" \
  --phenotype-file "$PHENOTYPES" \
  --phenotype-column "$TRAIT" \
  --out-prefix "$RUN_ROOT/work/prep"
```

Outputs:

```text
work/prep.npz
work/prep_meta.json
```

Do not rebuild `prep.npz` inside every array task.

## 2. Run A Small Observed-Scan Pilot

Before a large array, run one chunk:

```bash
pixi run solver \
  --prep-npz "$RUN_ROOT/work/prep.npz" \
  --count-matrix "$COUNT_MATRIX" \
  --matrix-cache "$MATRIX_CACHE" \
  --build-matrix-cache \
  --matrix-cache-layout sparse \
  --matrix-read-batch-size 20000 \
  --solver-backend reverse_score \
  --output-dir "$RUN_ROOT/og/chunks/pilot_0" \
  --chunk-index 0 \
  --n-chunks 100 \
  --out-format both \
  --auto-rho
```

Inspect:

```bash
pixi run python -m json.tool "$RUN_ROOT/og/chunks/pilot_0/solver_summary.json" | less
```

Check `runtime.max_rss_mb`, `input.features_assigned_to_chunk`, and
`results.row_count`. Use that pilot to choose `--mem`, `--time`, and
`--array` limits.

## 3. Submit Observed Scan Chunks

Example `scan_array.slurm`:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=og-scan
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/scan_%A_%a.out
#SBATCH --error=slurm/scan_%A_%a.err

set -euo pipefail

: "${RUN_ROOT:?}"
: "${COUNT_MATRIX:?}"
: "${MATRIX_CACHE:?}"
: "${OG_SCAN_N_CHUNKS:?}"

pixi run solver \
  --prep-npz "$RUN_ROOT/work/prep.npz" \
  --count-matrix "$COUNT_MATRIX" \
  --matrix-cache "$MATRIX_CACHE" \
  --matrix-read-batch-size 20000 \
  --solver-backend reverse_score \
  --output-dir "$RUN_ROOT/og/chunks/chunk_${SLURM_ARRAY_TASK_ID}" \
  --chunk-index "$SLURM_ARRAY_TASK_ID" \
  --n-chunks "$OG_SCAN_N_CHUNKS" \
  --out-format both \
  --auto-rho \
  --resume
```

Submit:

```bash
export OG_SCAN_N_CHUNKS=100
sbatch --array=0-$((OG_SCAN_N_CHUNKS - 1))%10 scan_array.slurm
```

The `%10` cap limits concurrent tasks. Increase it only after pilot memory and
I/O look stable.

## 4. Merge Observed Chunks

After all scan chunks finish:

```bash
pixi run orthoglmm-merge-parquet \
  "$RUN_ROOT"/og/chunks/chunk_*/genome_wide_stats.parquet \
  --output "$RUN_ROOT/og/genome_wide_stats.parquet" \
  --source-column shard
```

If you need CSV too:

```bash
pixi run python - <<'PY'
import os
import pandas as pd
from pathlib import Path

root = Path(os.environ["RUN_ROOT"])
df = pd.read_parquet(root / "og/genome_wide_stats.parquet")
df.to_csv(root / "og/genome_wide_stats.csv", index=False)
PY
```

Keep every chunk `solver_summary.json`; those files are the per-chunk row,
backend, time, and RAM audit trail.

## 5. Build Solver-Null Tasks

Create a calibration task manifest from the merged observed scan:

```bash
pixi run orthoglmm make-tasks \
  --task-output-dir "$RUN_ROOT/og/tasks" \
  -- \
  --genome-wide "$RUN_ROOT/og/genome_wide_stats.parquet" \
  --prep-npz "$RUN_ROOT/work/prep.npz" \
  --count-matrix "$COUNT_MATRIX" \
  --matrix-cache "$MATRIX_CACHE" \
  --calibration-backend solver_permutation \
  --species-tree "$SPECIES_TREE" \
  --trait-name "$TRAIT" \
  --solver-backend reverse_score \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --solver-null-n-chunks 400 \
  --solver-null-ogs 400 \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-min-pool 1000 \
  --out-prefix "$RUN_ROOT/og/calibrated"
```

The `auto` values resolve inside the calibrator before the manifest is written.
With `--species-tree`, auto becomes `fixed_trait_clade` plus `hybrid` binning.
Without a species tree, auto becomes `phylo_matched` plus `matched` binning.
Override these only when you are deliberately comparing null definitions, and
keep the same resolved settings across all null tasks.

The manifest is the scheduler boundary. `orthoglmm make-tasks` writes
`manifest.json`, `tasks.parquet`, and deterministic chunk output paths; it does
not submit SLURM jobs. The array job below maps each SLURM task ID to one
manifest chunk.

## 6. Submit Solver-Null Chunks

Example `null_array.slurm`:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=og-null
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=slurm/null_%A_%a.out
#SBATCH --error=slurm/null_%A_%a.err

set -euo pipefail

: "${RUN_ROOT:?}"

pixi run orthoglmm run-tasks \
  --task-manifest "$RUN_ROOT/og/tasks/manifest.json" \
  --chunk-indices "$SLURM_ARRAY_TASK_ID" \
  --workers 1 \
  --resume
```

Submit:

```bash
export OG_NULL_N_CHUNKS=400
sbatch --array=0-$((OG_NULL_N_CHUNKS - 1))%20 null_array.slurm
```

Each completed chunk writes a Parquet or CSV null shard plus a JSON sidecar with
task counts, finite row counts, settings hashes, and output hashes.

## 7. Merge And Apply Calibration

```bash
pixi run orthoglmm merge-null \
  --task-manifest "$RUN_ROOT/og/tasks/manifest.json" \
  --out "$RUN_ROOT/og/merged_nulls.parquet"

pixi run orthoglmm apply-null \
  --task-manifest "$RUN_ROOT/og/tasks/manifest.json" \
  --null-input "$RUN_ROOT/og/merged_nulls.parquet" \
  --out-prefix "$RUN_ROOT/og/calibrated"

pixi run orthoglmm summarize \
  --results "$RUN_ROOT/og/calibrated_genome_wide_stats.csv" \
  --out "$RUN_ROOT/og/calibrated_summary.json"
```

Outputs:

```text
og/calibrated_genome_wide_stats.csv
og/calibrated_genome_wide_stats.parquet
og/calibrated_top_candidates.csv
og/calibrated_calibrator.json
og/calibrated_summary.json
```

## 8. Audit Time And RAM

Use SLURM for authoritative per-job resource accounting:

```bash
sacct -j "$SCAN_JOB_ID" \
  --format=JobID,JobName%32,State,ExitCode,Elapsed,MaxRSS,ReqMem,AllocCPUS

sacct -j "$NULL_JOB_ID" \
  --format=JobID,JobName%32,State,ExitCode,Elapsed,MaxRSS,ReqMem,AllocCPUS
```

Write the results into the run provenance directory:

```bash
sacct -j "$SCAN_JOB_ID" \
  --format=JobID,JobName%32,State,ExitCode,Elapsed,MaxRSS,ReqMem,AllocCPUS \
  > "$RUN_ROOT/provenance/scan_sacct.tsv"

sacct -j "$NULL_JOB_ID" \
  --format=JobID,JobName%32,State,ExitCode,Elapsed,MaxRSS,ReqMem,AllocCPUS \
  > "$RUN_ROOT/provenance/null_sacct.tsv"
```

Also keep OrthoGLMM local summaries:

```bash
find "$RUN_ROOT/og/chunks" -name solver_summary.json -print \
  > "$RUN_ROOT/provenance/solver_summary_files.txt"
```

Use both sources:

- `sacct MaxRSS`: authoritative scheduler peak memory per job step;
- `solver_summary.json.runtime.max_rss_mb`: process-level solver peak from
  Python;
- null chunk sidecars: task counts and hash compatibility;
- SLURM `.out` / `.err`: tracebacks and progress logs.

## 9. Rerun Safely

- Use `--resume` on observed scan chunks and null chunks.
- Do not change solver backend, null scheme, Firth policy, species universe, or
  feature matrix in the same output directory.
- If you change statistical settings, create a new run root.
- If only a few null chunks failed, resubmit only those array indices.
