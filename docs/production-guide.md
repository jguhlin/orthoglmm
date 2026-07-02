# OrthoGLMM Production Guide

This guide is the practical path for running OrthoGLMM well on real data. It
assumes the current supported architecture:

```text
prepare -> observed scan -> solver-rerun nulls -> apply calibration -> report
        -> optional meta-family / annotation / node / sequence follow-up
```

Use this page for production runs. Use [V1 Quickstart](v1-quickstart.md) for a
tiny command wiring test, and [Mathematical Methods](mathematical-methods.md)
for equations.

For step-by-step execution examples, see the tutorials:

- [Run A Local Analysis](tutorials/run-local.md)
- [Run On SLURM](tutorials/slurm.md)
- [Run With Nextflow](tutorials/nextflow.md)
- [Interpret Outputs](tutorials/outputs.md)

For AI-assisted operations, use the repo-local Codex skill at
`.codex/skills/orthoglmm-production/SKILL.md`. It is an operational checklist
for launching, monitoring, validating, and documenting runs; the guide below
remains the canonical human-readable reference.

## Operating Principles

- Use `pixi run ...` for all OrthoGLMM commands. Avoid ad hoc environment
  variables except the runbook-level `RUN_CONFIG`.
- Prefer TOML configs and runbook scripts for production. They make runs
  reproducible and keep observed/null settings matched.
- Treat raw Wald p-values as diagnostics. Final inference is from empirical
  calibration columns such as `empirical_p` and `empirical_q`.
- For large feature matrices, use MatrixStore caches and streaming scans. Do
  not load a full matrix in every array job.
- Use the same solver backend and tuning settings for observed scans and
  solver-null calibration.
- Keep primary OG/HOG content results, meta-family sensitivity results,
  node-localization results, and sequence-triage results as separate evidence
  layers.

## Before You Run

Install and check the environment:

```bash
pixi install
pixi run orthoglmm-tools doctor
```

If you have configs already:

```bash
pixi run orthoglmm-tools doctor \
  --pipeline-config run.toml \
  --sequence-config sequence_followup.toml \
  --node-config node_scan.toml
```

Inputs you should have before production:

- species list in the exact PRM/feature order;
- phylogenetic relatedness matrix aligned to the species list;
- phenotype table with the focal trait and covariates;
- species tree for fixed-trait clade calibration;
- OrthoFinder results or a prebuilt feature/count matrix;
- optional protein FASTA for meta-family, Pfam, Swiss-Prot, and sequence
  follow-up layers.

Run a small smoke test first. Use fewer scan chunks and shallow null settings
until the command chain, file paths, and species alignment are correct.

## Build The Phylogenetic Relatedness Matrix

Avoid calling this a GRM in OrthoGLMM runbooks. A GRM usually means a genomic
relationship matrix estimated from marker genotypes. Here the matrix is derived
from the species tree, so use **phylogenetic relatedness matrix** or **PRM** in
notes and directory names. The current TOML/CLI key remains `COV_MATRIX` for
backward compatibility.

Start from a species tree whose tip labels match the names used by the
phenotype table and feature matrix. If needed, first normalize the tree:

```bash
pixi run python -m orthoglmm.tools prep-tree \
  --species-list species_names.txt \
  --tree SpeciesTree.tre \
  --alias-map species_aliases.csv \
  --out-tree SpeciesTree.prep.tre \
  --out-species-list species_names.prep.txt \
  --report tree_prep_report.csv
```

Then build the PRM once per species universe:

```bash
pixi run python create_phylo_relatedness_matrix.py \
  --species_tree SpeciesTree.prep.tre \
  --output_matrix phylo_relatedness_matrix.tsv \
  --output_species species_names.prep.txt
```

Use those exact files in TOML:

```toml
[inputs]
SPECIES_LIST = "/path/species_names.prep.txt"
COV_MATRIX = "/path/phylo_relatedness_matrix.tsv"
SPECIES_TREE = "/path/SpeciesTree.prep.tre"
```

Operational checks:

- build one PRM per species universe, for example no-alt and with-alt need
  separate matrices;
- keep `SPECIES_LIST` in the same order as the PRM rows and columns;
- do not reuse a PRM after adding, removing, renaming, or reordering species;
- keep the species tree too, because fixed-trait clade calibration, node scans,
  and sequence triage need topology in addition to the matrix;
- prefer names like `prm/`, `phylo_relatedness/`, or
  `phylo_relatedness_matrix.tsv` for new runs. Existing `grm/` paths are legacy.

## Recommended Production Interface

For end-to-end production, use a runbook with a TOML config. Keep runbook
templates with the active analysis project or generated run directory, not in
this package repo. If no template exists, generate a starter config:

```bash
pixi run pipeline --write-config-template run.toml
```

Copy the closest project template and edit it:

```bash
cp project_runbooks/example/run.template.toml run.toml
$EDITOR run.toml
```

Submit the full SLURM dependency chain:

```bash
RUN_CONFIG=run.toml \
  bash project_runbooks/example/scripts/10_submit_all_slurm.sh
```

For non-SLURM environments, follow the same stage order manually:

```bash
bash scripts/00_prepare.sh
sbatch --array=0-$((OG_SCAN_N_CHUNKS - 1)) scripts/01_scan_og_array.slurm
bash scripts/02_merge_og_scan.sh
bash scripts/03_make_null_tasks.sh og
sbatch --array=0-$((OG_NULL_N_CHUNKS - 1)) --export=ALL,LAYER=og scripts/04_run_null_array.slurm
bash scripts/05_apply_null.sh og
bash scripts/06_build_meta_families.sh
bash scripts/07_scan_meta.sh
bash scripts/03_make_null_tasks.sh meta_presence
bash scripts/05_apply_null.sh meta_presence
bash scripts/03_make_null_tasks.sh meta_copy_burden
bash scripts/05_apply_null.sh meta_copy_burden
bash scripts/09_collect_report.sh
```

The runbook scripts write:

- `logs/commands.log`
- `logs/*.time.txt`
- `slurm/*.out` and `slurm/*.err`
- `provenance/run_context.txt`
- `provenance/input_hashes.sha256`
- `provenance/file_hashes.sha256`
- `provenance/runtime_report.tsv`

For direct CLI runs, OrthoGLMM also records local wall time and process memory
in `solver_summary.json` and `pipeline_summary.json`. Scheduler accounting
(`sacct MaxRSS`, Nextflow trace `peak_rss`) remains the best source for
per-job memory on a cluster.

## TOML Settings That Matter

Use a unique `RUN_LABEL` for every production rerun:

```toml
[identity]
REPO_ROOT = "/path/to/orthoglmm"
RUN_LABEL = "my_trait_pqlspeed_YYYYMMDD"
RUN_ROOT = "/path/to/results/${RUN_LABEL}"
TRAIT = "my_trait"
```

Point inputs at immutable files:

```toml
[inputs]
SPECIES_LIST = "/path/species.txt"
COV_MATRIX = "/path/phylo_relatedness_matrix.tsv"
PHENOTYPE_FILE = "/path/phenotypes.tsv"
SPECIES_TREE = "/path/species_tree.nwk"
BUSCO_COLUMN = "BUSCO"
COVARIATE_COLUMNS = "GC"
ORTHOFINDER_RESULTS = "/path/OrthoFinder/Results"
ORTHOFINDER_FEATURE_MATRIX = "/path/features/orthofinder_features_matrix.tsv"
ORTHOFINDER_FEATURE_METADATA = "/path/features/orthofinder_features_metadata.tsv"
PROTEINS_FASTA = "/path/all_proteins.faa"
```

For 300 to 500 genomes, the production screen backend is usually efficient:

```toml
[matrix]
MATRIX_CACHE_LAYOUT = "sparse"
MATRIX_READ_BATCH_SIZE = 20000
FEATURE_MATRIX_READ_CHUNKSIZE = 20000
SOLVER_BACKEND = "reverse_score"
MAX_PQL_DIM = 512
SCREEN_BATCH_SIZE = 200
PQL_ITERATIONS = 3
SOLVER_MAXITER = 1000
FIRTH_POLICY = "auto"
FIRTH_MAX_ITER = 25
FIRTH_TOL = 1e-5
```

For 10k-genome scale:

- keep `MATRIX_CACHE_LAYOUT = "sparse"` for mostly-zero orthogroup matrices;
- build matrix caches once, not inside every array task;
- reduce `MATRIX_READ_BATCH_SIZE` and `FEATURE_MATRIX_READ_CHUNKSIZE` to
  `5000` if memory rises;
- use low array concurrency until a representative chunk has acceptable
  `MaxRSS`;
- keep exact dense PQL only for shortlist confirmation or small subsets.

Chunk settings should match scheduler capacity:

```toml
[scan]
OG_SCAN_N_CHUNKS = 100
META_SCAN_N_CHUNKS = 8
OG_SCAN_CONCURRENCY = 10
META_SCAN_CONCURRENCY = 4
OG_NULL_CONCURRENCY = 4
META_NULL_CONCURRENCY = 4
RIDGE_LAMBDA = 0.25
NEFF_THRESHOLD = 15
PAD_LENGTH = 0
CHECKPOINT_EVERY = 500
```

Deep calibration settings for final structured binary traits:

```toml
[nulls]
CALIBRATION_TIER = "deep"
OG_NULL_N_CHUNKS = 400
OG_NULL_OGS = 400
OG_REPS_PER_BIN = 10
OG_NULL_PERMS = 1000
OG_NULL_MIN_POOL = 1000
META_NULL_N_CHUNKS = 200
META_NULL_OGS = 200
META_REPS_PER_BIN = 10
META_NULL_PERMS = 1000
META_NULL_MIN_POOL = 1000
NULL_WORKERS_PER_TASK = 1
```

For smoke tests, use fewer representatives and permutations, but do not make
biological claims from shallow nulls.

## Solver Backend Choices

`SOLVER_BACKEND = "reverse_score"` is the recommended high-throughput screen.
It fits the trait as response and tests features as predictors. It is fast,
calibrated through the same solver-null machinery, and appropriate for
production triage.

`SOLVER_BACKEND = "auto"` or `exact_pql` uses the dense feature-as-response
PQL path when the problem size is under `MAX_PQL_DIM`. Use this for:

- small datasets;
- final exact confirmation of shortlisted candidates;
- diagnostics where exact PQL/Firth behavior matters.

Exact-fit controls:

- `PQL_ITERATIONS`: outer PQL working-response iterations.
- `SOLVER_MAXITER`: Newton iterations inside a PQL fit.
- `FIRTH_POLICY = "always"`: legacy Firth refit for every Bernoulli exact row.
- `FIRTH_POLICY = "auto"`: Firth only for sparse, separated, nonfinite, or
  poorly converged Bernoulli rows.
- `FIRTH_POLICY = "never"`: skip Firth; only use for diagnostics or matched
  approximate workflows.

Changing solver backend or Firth policy changes the null distribution. Rerun
solver-null calibration after changing these settings.

## Observed Scan

The observed scan writes raw solver statistics. In runbook form, scan chunks
write:

```text
og/chunks/genome_wide_stats_chunk*.csv
og/chunks/genome_wide_stats_chunk*.parquet
og/chunks/solver_meta_chunk*.json
```

The merge stage writes:

```text
og/genome_wide_stats.csv
og/genome_wide_stats.parquet
og/solver_meta.json
```

Use `--resume` and checkpoint paths for long scans. Chunking happens before row
materialization in matrix mode, so adding chunks really does reduce per-task
memory.

## Solver-Null Calibration

Use solver-rerun calibration for production:

```bash
pixi run orthoglmm make-tasks \
  --task-output-dir "$RUN_ROOT/og/tasks" \
  -- \
  --genome-wide "$RUN_ROOT/og/genome_wide_stats.parquet" \
  --prep-npz "$RUN_ROOT/prep.npz" \
  --feature-matrix "$ORTHOFINDER_FEATURE_MATRIX" \
  --feature-metadata "$ORTHOFINDER_FEATURE_METADATA" \
  --matrix-cache "$ORTHOFINDER_MATRIX_CACHE" \
  --calibration-backend solver_permutation \
  --solver-meta "$RUN_ROOT/og/solver_meta.json" \
  --species-tree "$SPECIES_TREE" \
  --trait-name "$TRAIT" \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --solver-null-n-chunks 400 \
  --solver-null-ogs 400 \
  --solver-reps-per-bin 10 \
  --solver-null-perms 1000 \
  --solver-null-min-pool 1000 \
  --out-prefix "$RUN_ROOT/og/calibrated"
```

**Use automatic null selection unless you are comparing null definitions.**
With `--species-tree`, `--solver-null-scheme auto --solver-null-binning auto`
resolves to `fixed_trait_clade` plus `hybrid`, preserving the observed trait
geometry for singular or near-singular origins where simulated phenotypes are
not plausible. Without a species tree, auto resolves to `phylo_matched` plus
`matched`. Override the null scheme deliberately when the inferential question
requires a different null, and record that override in the runbook.

If calibration diagnostics fail or a positive-control signal loses its expected
direction, rerun the calibration chain with the alternate scheme and keep both
outputs as separate run directories. The scan output is scheme-independent, so
only the calibration chain (make-tasks -> null -> apply) needs rerunning. See
[Nulls & Calibration](nulls-and-calibration.md) and
[Calibration QC Standards](calibration-qc-standards.md).

**If a known candidate family returns zero per-feature hits, do not keep escalating
null depth by default.** The signal may be distributed across many
moderately-associated features. In that case, add an explicitly documented
family-level enrichment analysis alongside the per-feature FDR results, and treat
it as a complementary follow-up rather than a replacement for calibrated
per-feature inference.

Run chunks:

```bash
pixi run orthoglmm run-tasks \
  --task-manifest "$RUN_ROOT/og/tasks/manifest.json" \
  --chunk-indices "$SLURM_ARRAY_TASK_ID" \
  --workers 1 \
  --resume
```

Merge and apply:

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

The calibrated outputs are:

```text
og/calibrated_genome_wide_stats.csv
og/calibrated_genome_wide_stats.parquet
og/calibrated_top_candidates.csv
og/calibrated_calibrator.json
og/calibrated_summary.json
```

For final inference, use:

- `empirical_p`
- `empirical_q`
- `calibration_status`
- `calibration_null_pool_size`
- `solver_failed`
- `convergence_warning`

## Calibration QC

Use [Calibration QC Standards](calibration-qc-standards.md) as the policy.
Short version:

- For structured binary traits, do not use presence/absence median
  `lambda_gc` as the pass/fail metric.
- Inspect KS D, QQ morphology, p-value floor occupancy, null-pool sizes, and
  copy-number lambda as the continuous-mode control.
- Report `lambda90` as a tail-load descriptor. A heavy calibrated tail can be
  biology for whole-genome transitions.
- Overshoot required null depth by about 5% when scheduling if the target pool
  size is strict; it protects against empty bins, skipped representatives, and
  scheduler retries.

A complete layer should have:

```text
tasks/manifest.json
tasks/chunks/chunk*.parquet
merged_nulls.parquet
calibrated_genome_wide_stats.csv
calibrated_genome_wide_stats.parquet
calibrated_summary.json
```

Quick completeness check:

```bash
pixi run python - <<'PY'
from pathlib import Path
import json

for layer in ["og", "meta_family/presence", "meta_family/copy_burden"]:
    root = Path("RUN_ROOT") / layer
    manifest = json.loads((root / "tasks/manifest.json").read_text())
    expected = manifest["n_chunks"]
    got = len(list((root / "tasks/chunks").glob("*.parquet")))
    print(layer, got, "/", expected, "merged", (root / "merged_nulls.parquet").exists())
PY
```

Replace `RUN_ROOT` with your actual run root.

## Meta-Family Sensitivity Layer

Meta-families test whether broader similarity-derived groups support the same
biology as the primary OG scan. They are secondary evidence, not a replacement
for primary OG/HOG results.

Runbook stage:

```bash
bash scripts/06_build_meta_families.sh
bash scripts/07_scan_meta.sh
bash scripts/03_make_null_tasks.sh meta_presence
bash scripts/05_apply_null.sh meta_presence
bash scripts/03_make_null_tasks.sh meta_copy_burden
bash scripts/05_apply_null.sh meta_copy_burden
```

Outputs:

```text
meta_family/meta_features/meta_family_presence.tsv
meta_family/meta_features/meta_family_presence_metadata.tsv
meta_family/meta_features/meta_family_copy_burden.tsv
meta_family/meta_features/meta_family_copy_burden_metadata.tsv
meta_family/presence/calibrated_genome_wide_stats.csv
meta_family/copy_burden/calibrated_genome_wide_stats.csv
```

If the meta-family representative FASTA is empty, fix the input protein FASTA
or OrthoFinder protein paths before resubmitting the branch. Do not treat an
empty representative set as a valid negative result.

## Annotation Layers

Pfam:

```bash
pixi run orthoglmm annotate-pfam \
  --results "$RUN_ROOT/og/calibrated_genome_wide_stats.csv" \
  --orthofinder "$ORTHOFINDER_RESULTS" \
  --pfam-domtblout pfam.domtblout \
  --pfam-hmm-dat Pfam-A.hmm.dat \
  --out "$RUN_ROOT/annotations/pfam"
```

Pfam is an overlay. It does not change statistical columns.

Swiss-Prot tracing is useful for biology checks and stable mapping tables:

```bash
pixi run python scripts/trace_swissprot_candidates.py \
  --run-root "$RUN_ROOT" \
  --feature-metadata "$ORTHOFINDER_FEATURE_METADATA" \
  --feature-matrix "$ORTHOFINDER_FEATURE_MATRIX" \
  --phenotype-file "$PHENOTYPE_FILE" \
  --swissprot-dir ../AnnoQC \
  --outdir "$RUN_ROOT/annotations/swissprot_trace"
```

Keep these mapping files:

```text
annotations/swissprot_trace/orthogroup_uniprot_mapping.csv
annotations/swissprot_trace/meta_family_uniprot_mapping.csv
annotations/swissprot_trace/uniprot_mapping_manifest.json
```

For positive-control systems, verify known biology. In the bacteria
diazotrophy benchmark, Nif-related mappings are the sanity check.

## Follow-Up: Node Scan

Use node scans after the calibrated genome-content run. They localize content
signals to gene-tree clades and can test candidate convergence targets.

```bash
pixi run node-scan --write-config-template node_scan.toml
pixi run node-scan --config node_scan.toml --dry-run
pixi run node-scan --config node_scan.toml
```

For expensive runs, use observed-only plus sharded nulls:

```bash
pixi run orthoglmm-tools node-scan ... --node-null-perms 0
pixi run orthoglmm-tools node-scan ... --node-null-task fit-nulls --node-null-shard-index "$i"
pixi run orthoglmm-tools node-scan ... --node-null-task apply --node-null-input 'node_null_*.csv'
```

Practical settings for high-priority follow-up:

- prefilter top calibrated OGs first;
- use `--node-screen-topk` to limit candidate nodes;
- use `--worker-threads 1` under process-level parallelism;
- for fast calibrated follow-up, `NODE_SOLVER_BACKEND = "ridge"` can be used
  if observed and null jobs share the same backend;
- confirm final per-node claims with exact PQL/Firth where feasible.

See [Follow-Up Scans](node-scan-sequence-triage.md).

## Follow-Up: Sequence Triage

Sequence triage routes top content hits to external sequence-evolution tools.
It is not itself a positive-selection test.

```bash
pixi run sequence-triage --write-config-template sequence_followup.toml
pixi run sequence-triage --config sequence_followup.toml --dry-run
pixi run sequence-triage --config sequence_followup.toml
```

Use the triage output to decide which genes should go to HyPhy, PAML,
BUSTED/aBSREL, RER-style tests, codon models, or convergent-substitution
analyses.

## What A Complete Production Run Contains

For every primary run root:

```text
prep.npz
prep_meta.json

og/genome_wide_stats.csv
og/genome_wide_stats.parquet
og/solver_meta.json
og/tasks/manifest.json
og/tasks/chunks/chunk*.parquet
og/merged_nulls.parquet
og/calibrated_genome_wide_stats.csv
og/calibrated_genome_wide_stats.parquet
og/calibrated_summary.json

meta_family/presence/calibrated_genome_wide_stats.csv
meta_family/copy_burden/calibrated_genome_wide_stats.csv

provenance/run_context.txt
provenance/runtime_report.tsv
provenance/file_hashes.sha256
provenance/summary_files.txt
logs/commands.log
slurm/*.out
slurm/*.err
```

For historical relaunches, discover completed run roots from project-specific
runbook notes, provenance archives, or the run's TOML config. The main
completed files in each run root are:

```text
og/calibrated_genome_wide_stats.csv
og/calibrated_genome_wide_stats.parquet
meta_family/presence/calibrated_genome_wide_stats.csv
meta_family/copy_burden/calibrated_genome_wide_stats.csv
provenance/runtime_report.tsv
provenance/file_hashes.sha256
```

## Post-Run Validation Checklist

Check scheduler state:

```bash
squeue -u "$USER"
sacct -j "$FINAL_REPORT_JOB" --format=JobID,JobName%28,State,ExitCode,Elapsed,MaxRSS
```

Check output row counts:

```bash
pixi run python - <<'PY'
from pathlib import Path

for path in [
    "og/calibrated_genome_wide_stats.csv",
    "meta_family/presence/calibrated_genome_wide_stats.csv",
    "meta_family/copy_burden/calibrated_genome_wide_stats.csv",
]:
    p = Path("RUN_ROOT") / path
    print(path, "exists", p.exists(), "rows", sum(1 for _ in p.open()) - 1 if p.exists() else None)
PY
```

Check null completion:

```bash
pixi run python - <<'PY'
from pathlib import Path
import json

for layer in ["og", "meta_family/presence", "meta_family/copy_burden"]:
    root = Path("RUN_ROOT") / layer
    manifest = json.loads((root / "tasks/manifest.json").read_text())
    expected = manifest["n_chunks"]
    got = len(list((root / "tasks/chunks").glob("chunk*.parquet")))
    assert got == expected, (layer, got, expected)
    assert (root / "merged_nulls.parquet").exists(), layer
    assert (root / "calibrated_genome_wide_stats.csv").exists(), layer
print("nulls complete")
PY
```

Inspect calibration summaries:

```bash
pixi run python -m json.tool "$RUN_ROOT/og/calibrated_summary.json" | less
pixi run python -m json.tool "$RUN_ROOT/og/calibrated_calibrator.json" | less
```

Record:

- run root;
- TOML config path;
- final report job ID;
- row counts for OG, meta presence, and meta copy-burden;
- null chunk counts and merged null paths;
- known-positive annotations or Swiss-Prot mappings;
- any failed/skipped bins or convergence warnings.

## Common Failure Modes

`ValueError: Input X contains NaN`:

- check phenotype/covariate matrix construction;
- check fallback solver input rows;
- do not relaunch unchanged arrays until the NaN source is fixed.

Meta-family representative FASTA is empty:

- verify `PROTEINS_FASTA`;
- verify OrthoFinder working protein files;
- rebuild meta-family inputs before scanning.

Meta scans time out:

- split presence and copy-burden scans;
- use chunked meta scans and resume;
- use matrix caches;
- keep `META_SCAN_CONCURRENCY` low until wall time is known.

Submit quota hit:

- record accepted job IDs;
- continue the tail after quota frees;
- if a dependency is already completed, submit the next branch without
  `afterok` on the completed job, then resume normal dependencies.

High memory:

- lower matrix read chunk sizes to `5000`;
- use sparse MatrixStore caches;
- reduce array concurrency;
- confirm chunks stream rows instead of loading full matrices.

Slow exact fits:

- use `reverse_score` for broad screen;
- reserve exact PQL/Firth for shortlist confirmation;
- use `FIRTH_POLICY = "auto"` only with matched observed/null settings.

## What Not To Do

- Do not compare raw p-values across reruns as final inference.
- Do not mix no-alt and with-alt universes, feature matrices, or calibrated
  outputs.
- Do not change solver backend, Firth policy, null scheme, binning, or
  representative selection between observed and null jobs.
- Do not call a shallow-null exploratory run final.
- Do not treat sequence triage, Pfam, Swiss-Prot, or meta-family annotations as
  replacements for calibrated OG evidence.
