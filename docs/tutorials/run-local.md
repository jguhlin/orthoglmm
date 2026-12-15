# Run A Local Analysis

This tutorial is for a workstation, login-node smoke test, or small CPU server.
It uses the one-command pipeline first, then shows the lower-level commands you
will need before moving to SLURM or Nextflow.

## 1. Install And Check

```bash
pixi install
pixi run orthoglmm-tools doctor
```

If you already have a TOML config:

```bash
pixi run orthoglmm-tools doctor --pipeline-config run.toml
```

Fix input alignment warnings before running a large analysis. The species list,
PRM rows/columns, phenotype table, and feature matrix must refer to the same
species identifiers.

## 2. Create A TOML Config

Generate a starter:

```bash
pixi run pipeline --write-config-template run.toml
```

Edit the core fields:

```toml
[inputs]
species_list = "inputs/species.txt"
cov_matrix = "inputs/phylo_relatedness_matrix.tsv"
phenotype_file = "inputs/traits.tsv"
phenotype_columns = ["TraitA"]
species_tree = "inputs/species_tree.nwk"

[gene_data]
count_matrix = "inputs/orthogroup_counts.tsv"
matrix_cache = "runs/trait_a/cache/features.sparse.cache"
matrix_cache_layout = "sparse"
matrix_read_batch_size = 20000

[calibration]
preset = "smoke"
solver_null_scheme = "auto"

[output]
outdir = "runs/trait_a"
out_format = "both"
```

Use `preset = "smoke"` until paths and outputs are correct. Change to
`standard` or `deep` only after the smoke run succeeds.

## 3. Dry Run

```bash
pixi run pipeline --config run.toml --dry-run
```

The dry run prints the exact prepare, solver, calibration, QQ, summary, and shortlist
commands. Check that:

- the intended trait column appears;
- the intended gene data source appears;
- `--species-tree` is present when clade-aware calibration is required;
- the output directory is unique for this run.

## 4. Run The Pipeline

```bash
pixi run pipeline --config run.toml
```

The pipeline writes one directory per trait:

```text
runs/trait_a/TraitA/work/
runs/trait_a/TraitA/output/
runs/trait_a/pipeline_summary.json
runs/trait_a/summary_files.txt
```

The most important files are:

```text
TraitA/output/genome_wide_stats.csv
TraitA/output/genome_wide_stats.parquet
TraitA/output/solver_meta.json
TraitA/output/solver_summary.json
TraitA/output/calibrated_genome_wide_stats.csv
TraitA/output/calibrated_genome_wide_stats.parquet
TraitA/output/calibrated_top_candidates.csv
TraitA/output/calibrated_summary.json
TraitA/output/calibrated_calibrator.json
TraitA/output/shortlist_features_top100.tsv
TraitA/output/shortlist_features_top1000.tsv
TraitA/output/shortlist_families_top100.tsv
TraitA/output/shortlist_families_top1000.tsv
TraitA/output/qq/
```

## 5. Inspect Runtime And Memory

The pipeline records local runtime fields in `pipeline_summary.json`:

```bash
pixi run python -m json.tool runs/trait_a/pipeline_summary.json | less
```

Look for:

- `runtime.elapsed_seconds`: wall time for the pipeline driver;
- `runtime.max_rss_mb`: peak RSS of the pipeline Python process;
- `step_records[].elapsed_seconds`: wall time for each subprocess;
- `step_records[].resources.child_user_cpu_seconds`;
- `step_records[].resources.child_system_cpu_seconds`;
- `step_records[].resources.child_max_rss_mb_cumulative`;
- `step_records[].resources.child_max_rss_mb_increase`.

Each solver run or chunk also writes `solver_summary.json` with a `runtime`
block. That is the best local record for observed solver work:

```bash
pixi run python -m json.tool \
  runs/trait_a/TraitA/output/solver_summary.json | less
```

On Linux, `rss_mb` is the current RSS at summary time and `max_rss_mb` is the
process peak reported by `resource.getrusage`. On clusters, prefer scheduler
accounting such as SLURM `MaxRSS` for per-job memory.

## 6. Scale Up

When the smoke run is valid:

1. Change `preset` to `standard`.
2. Increase null depth only if calibration summaries show the p-value floor is
   limiting inference.
3. For large matrices, move to [SLURM](slurm.md) or [Nextflow](nextflow.md)
   chunking instead of running one large local process.

## Explore observed scores without calibration

To rank candidates without drawing null phenotypes, run the solver and
shortlist directly. This example uses the bundled binary trait and counts.

```bash
data=examples/v1_tiny_orthofinder
run=runs/trait_observed
mkdir -p "$run"
pixi run python -m orthoglmm.prepare_data_cli \
  --species-list "$data/species.txt" --cov-matrix "$data/covariance.tsv" \
  --phenotype-file "$data/traits.csv" --phenotype-column Trait \
  --busco-column BUSCO --covariate-columns GC --out-prefix "$run/prep"

pixi run solver --prep-npz "$run/prep.npz" \
  --count-matrix "$data/count_matrix.tsv" \
  --solver-backend reverse_score --out-format parquet --output-dir "$run/solver"

pixi run orthoglmm shortlist --results "$run/solver/genome_wide_stats.parquet" \
  --prep-npz "$run/prep.npz" \
  --feature-matrix "$data/count_matrix.tsv" \
  --outdir "$run/shortlist"
```

Use a fresh directory per trait and feature layer. For an OrthoFinder scan,
pass the solver's exported feature matrix to the shortlist. Keep the matching
prep file so the carrier counts use the taxa and labels from the scan.
See [Interpreting shortlists](outputs.md#exploratory-shortlists).
