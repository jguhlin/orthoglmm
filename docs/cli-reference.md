# CLI Reference

Run commands through Pixi tasks after `pixi install`. Use `--help` for the authoritative flag list; this page summarizes the most common switches.
For full command examples, see [Examples](examples.md).

Preferred deterministic discovery path:
`orthoglmm.prepare_data_cli -> pixi run solver -> orthoglmm.calibrate_results_cli --calibration-backend solver_permutation -> pixi run orthoglmm-filter-verify`

For a tiny end-to-end command check:

```bash
pixi run smoke-v1
# or
pixi run orthoglmm smoke
```

## `pixi run pipeline` / `pixi run orthoglmm pipeline` (one-command pipeline)

Runs all steps (prepare → solve → calibrate → QQ) for one or more phenotypes with recommended defaults.
For a complete walkthrough of TOML configs and output interpretation, see
[Run A Local Analysis](tutorials/run-local.md) and
[Interpret Outputs](tutorials/outputs.md).

| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic relatedness matrix (PRM); historical option name retained. |
| `--phenotype-file` | Trait CSV/TSV. |
| `--phenotype-columns` | One or more phenotype column names (space-separated). |
| `--gene-tree-glob` / `--gene-tree-list` / `--count-matrix` | Gene data source (pick one). |
| `--config` | Optional TOML/JSON/YAML config file. Keys match CLI option names; CLI flags override config values. |
| `--write-config-template` | Write a starter TOML/YAML config and exit. Does not require the normal pipeline inputs. |
| `--preset` | Calibration budget preset: `smoke`, `standard`, or `deep`. |
| `--dry-run` | Print the exact step commands without executing them. |
| `--outdir` | Output directory (default: `runs/`). |
| `--out-format` | Solver output format: `csv`, `parquet`, or `both` (default `both`). |
| `--matrix-cache`, `--build-matrix-cache` | Optional MatrixStore cache directory and one-time cache build flag for count/feature matrix scans. |
| `--matrix-cache-layout` | Cache storage layout: `dense` or `sparse`. Use `sparse` for large mostly-zero 10k-genome matrices. |
| `--matrix-read-batch-size`, `--feature-matrix-read-chunksize` | Bounded row batch sizes for TSV streaming and cache construction. |
| `--solver-backend`, `--max-pql-dim` | Select scalable solver behavior; `auto` switches away from dense PQL above the dimension threshold. |
| `--covariate-columns` | Extra covariates from phenotype file. |
| `--busco-column` | BUSCO completeness column. |
| `--species-tree` | Species tree (Newick) for clade-block calibration. |
| `--ridge-lambda` | L2 penalty (default: 0.05). |
| `--solver-null-ogs` | OGs for null pool (default from preset). |
| `--solver-null-perms` | Permutations per OG (default from preset). |
| `--solver-null-scheme` | Null scheme. The one-command default is `auto`, which uses `fixed_trait_clade` when `--species-tree` is present and `phylo_matched` otherwise. |
| `--solver-null-binning` | Default is `auto`, resolving to hybrid for `fixed_trait_clade`, matched for `phylo_matched`, and global for iid/clade. |
| `--top-n` | Top candidates to report (default from preset). |
| `--seed` | Random seed (default: 42). |

Auto-rho and solver-permutation calibration are enabled by default. For structured binary traits, pass `--species-tree` so automatic calibration selects `fixed_trait_clade` plus hybrid binning. Without a species tree, automatic calibration falls back to `phylo_matched` rather than failing.

Preset budgets:

- `smoke`: fast command and wiring checks; 40 null OGs, 25 permutations, 1 rep/bin, min pool 10.
- `standard`: routine exploratory runs; 400 null OGs, 200 permutations, 3 reps/bin, min pool 10.
- `deep`: production validation depth; 400 null OGs, 1000 permutations, 10 reps/bin, min pool 1000.

Config files can be flat or grouped by section; leaf keys are normal CLI option names. TOML is recommended for reproducible runs:

```toml
[inputs]
species_list = "species.txt"
cov_matrix = "phylo_relatedness_matrix.tsv"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA", "TraitB"]
species_tree = "species_tree.nwk"

[gene_data]
# Pick one:
# count_matrix = "gene_counts.tsv"
orthofinder_results = "Results_May11"
matrix_cache = "runs/mammals/cache/features.sparse.cache"
matrix_cache_layout = "sparse"
matrix_read_batch_size = 20000

[features]
include_hogs = true
include_orthogroups = true
include_duplications = true
include_xenologs = true
hog_prune_similarity = 0.95
hog_levels = "auto"

[calibration]
preset = "deep"
solver_null_scheme = "auto"

[output]
outdir = "runs/mammals"
out_format = "both"
```

Generate a template with:

```bash
pixi run pipeline --write-config-template run.toml
```

Preview the planned commands with:

```bash
pixi run pipeline --config run.toml --dry-run
```

## `scripts/prepare_data.py`
Prefer `pixi run python -m orthoglmm.prepare_data_cli`; the script path remains
as a checkout compatibility shim.

| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic relatedness matrix (PRM); historical option name retained. |
| `--phenotype-file` / `--phenotype-column` | Trait CSV + column name. |
| `--covariate-columns` | Comma-separated covariates (standardized). |
| `--busco-column` | BUSCO completeness in percent (0–100). |
| `--bridge-scale`, `--bridge-r2-disable` | Tuning for bridge weighting fallback. |
| `--pc-covariates` | Optional PCA covariates for low-\(n_{eff}\) fallback. |

## `pixi run solver` / `pixi run orthoglmm-solver`
Runs the supported deterministic solver. Production scans may use exact PQL,
ridge, PC-score, or reverse-score backends depending on scale, so the public
command is intentionally backend-neutral.

Key options:
- Shared: `--prep-npz`, `--output-dir`, `--ridge-lambda`, `--rho-blend`, `--auto-rho`, `--neff-threshold`, `--out-format`.
- `--output-dir`: writes a self-contained solver bundle: `genome_wide_stats.*`,
  `solver_meta.json`, `solver_summary.json`, and provenance. Use this for
  direct CLI runs, SLURM array shards, and Nextflow process outputs.
- `--auto-rho`: auto-tune rho_blend to achieve target n_eff (recommended; ignores `--rho-blend`).
- Tree mode: `--gene-tree-glob` or `--gene-tree-list`.
- Matrix mode (no trees): `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`.
- Feature-matrix mode: `--feature-matrix` plus optional `--feature-metadata`.
- Matrix caching: add `--matrix-cache path --build-matrix-cache --matrix-cache-layout sparse` once to build a row cache, then reuse `--matrix-cache path` for scan chunks and solver-null calibration.
- Large genome counts: prefer `--solver-backend auto --max-pql-dim 512`, `--matrix-read-batch-size 5000-20000`, and chunked SLURM arrays with low concurrency.
- Exact-solver tuning: `--pql-iterations`, `--solver-maxiter`, `--firth-policy {always,auto,never}`, `--firth-max-iter`, and `--firth-tol`. Keep the same settings for observed scans and solver-permutation calibration.
- OrthoFinder mode: `--orthofinder-results` discovers HOGs, duplication events,
  and putative xenologs; use `--no-include-hogs`,
  `--no-include-orthogroups`, `--no-include-duplications`, or
  `--no-include-xenologs` to disable a class. `--hog-levels auto` keeps the
  default HOG scan bounded; use `all` only for deliberate exhaustive scans.
- Checkpointing: `--checkpoint-every` writes to `checkpoints/<out_stem>.checkpoint.csv` by default; use `--checkpoint-path` to override. `--resume` can still read the older sibling `<out>.checkpoint.csv` path with a warning.

Scheduler-friendly observed chunks use the same command with deterministic
row splits:

```bash
pixi run solver \
  --prep-npz runs/trait/work/prep.npz \
  --count-matrix Orthogroups.GeneCount.tsv \
  --output-dir "runs/trait/chunks/chunk_${SLURM_ARRAY_TASK_ID}" \
  --chunk-index "${SLURM_ARRAY_TASK_ID}" \
  --n-chunks 200 \
  --out-format both \
  --resume
```

Nextflow should map each process output directory to `--output-dir` and publish
the resulting `solver_summary.json` alongside `genome_wide_stats.*`. A later
merge/calibration process can glob chunk stats files and continue with the
existing solver-null `fit`/`apply` chunk commands.

`solver_summary.json` includes `runtime.elapsed_seconds`,
`runtime.max_rss_mb`, row counts, feature counts, backend counts, and chunk
window metadata. For scheduler examples, see [Run On SLURM](tutorials/slurm.md)
and [Run With Nextflow](tutorials/nextflow.md).

## `python -m orthoglmm.calibrate_results_cli`
The script path remains as a checkout compatibility shim.

| Flag | Purpose |
| --- | --- |
| `--genome-wide` | Solver CSV/Parquet. |
| `--prep-npz` | Same prep bundle used by the solver. |
| `--trait-name` | Optional label written to the result-table `trait` column when the input table lacks one. |
| `--calibration-backend` | Calibration backend. Preferred current value is `solver_permutation`; always pass it explicitly because the CLI default remains legacy `parametric`. |
| `--n-null` | Number of Pagel-null phenotypes (default 200k). |
| `--null-batch-size` | Chunk size for streaming draws (default 10k). |
| `--null-mode` | `pagel` (default), `iid`, `clade`, or `mix`. |
| `--species-tree` | Required for `clade` nulls. |
| `--solver-null-ogs`, `--solver-null-perms`, `--solver-null-scheme` | Controls solver-statistic calibration via null reruns. Use `fixed_trait_clade` for highly structured binary traits; `phylo_matched` remains available for liability-threshold or rank-matched diagnostic runs. |
| `--solver-null-task` | `full` runs end-to-end; `fit` writes null z shards; `apply` loads precomputed null z shards and emits calibrated outputs. |
| `--solver-null-chunk-index`, `--solver-null-n-chunks` | Deterministically split null solver tasks for SLURM arrays when using `--solver-null-task fit`. |
| `--solver-null-output`, `--solver-null-input` | Null z shard output/input. Use `.parquet` when PyArrow is available or `.csv` for a dependency-light path. |
| `--solver-null-binning` | `auto`, `global`, `matched`, or `hybrid`; hybrid uses matched representative bins for presence/absence and global pooling for copy-number. |
| `--solver-presence-bins`, `--solver-copy-bins`, `--solver-reps-per-bin` | Controls representative OG bins for matched solver calibration. |
| `--solver-null-min-pool` | Minimum null z count required for bin-specific empirical calibration or legacy global isotonic fitting. |
| `--auto-rho` | Auto-tune rho to match solver (reads from `--solver-meta` or recomputes from prep). |
| `--solver-meta` | Path to `solver_meta.json` written by `run_ridge_solver.py` (default: `solver_meta.json`). |

Estimate the next null depth from calibrated outputs before scheduling a deeper run:

```bash
pixi run python -m orthoglmm.tools predict-null-depth \
  --results run/og/calibrated_genome_wide_stats.parquet \
  --target-q 0.10 0.05 0.01 \
  --reps-per-bin 10 \
  --safety-margin 0.05 \
  --out run/provenance/null_depth_projection.csv
```

This command reads `empirical_q` and `calibration_null_pool_size`, groups by
`test_mode` and `calibration_bin`, and reports the null pool size and
permutations needed to move the projected empirical q-floor below each target.
It also reports whether the current pool already meets the target and how many
additional null draws/permutations would need to be scheduled. The
`recommended_*` columns apply a 5% safety margin by default; use
`required_*` columns when you need the exact mathematical threshold.
| `--out-prefix` | Prefix for genome-wide/top/calibrator outputs. |
| `--skip-null-parquet` | Disable writing `_null_chunks.parquet`. |

This is the calibration entry point used by the deterministic DAG and Nextflow. The preferred current operational path is explicit `--calibration-backend solver_permutation` plus `--solver-null-scheme auto --solver-null-binning auto`. With a species tree, auto resolves to `fixed_trait_clade` / `hybrid`, which is the production path for highly structured binary traits. Without a species tree, auto resolves to `phylo_matched` / `matched`. For large datasets, run `fit` as an array job, then run one `apply` job over the generated shards. The legacy `parametric` backend remains available for diagnostics only.

Calibrated genome-wide outputs keep legacy columns such as `wald_p`, `p_val_calibrated`, and `fdr`, and also add v1 aliases and diagnostics: `feature_id`, `feature_type`, `trait`, `model_family`, `effect`, `direction`, `empirical_p`, `empirical_q`, `empirical_p_floor`, `empirical_p_floor_censored`, `n_null_replicates`, `calibration_mode`, `calibration_status`, `convergence_status`, `species_mask_id`, `settings_hash`, `tree_hash`, `trait_hash`, `covariate_hash`, `feature_matrix_hash`, `dedup_enabled`, and minimal QC flags such as `testable`, `too_rare`, `nearly_fixed`, `low_effective_sample`, `high_missingness`, `calibration_failed`, `solver_failed`, `convergence_warning`, and `dedup_signature`.

For whole-genome transitions, target about 10,000 nulls per populated presence bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`. This keeps the empirical p-value floor near \(10^{-4}\) and prevents `lambda90` from saturating at shallow null depth.

## Top-level null task wrappers

The `orthoglmm` console script exposes scheduler-agnostic wrappers around the
same trusted solver-null calibration path used by `scripts/calibrate.py`.
These wrappers split work into manifest chunks for SLURM arrays, Nextflow
processes, or local workers. They do not submit scheduler jobs by themselves.
Keep `--solver-null-scheme auto --solver-null-binning auto` in the forwarded
calibration args unless you are deliberately comparing null definitions.

| Command | Purpose |
| --- | --- |
| `orthoglmm make-tasks --task-output-dir DIR -- ...` | Build a solver-null task manifest and chunk table from normal `scripts/calibrate.py` flags. |
| `orthoglmm run-tasks --task-manifest DIR/manifest.json` | Run packed solver-null fit chunks from the manifest. Supports `--chunk-indices`, `--workers`, `--resume`, and `--dry-run`. |
| `orthoglmm merge-null --task-manifest DIR/manifest.json --out merged.parquet` | Validate and merge manifest chunk outputs into one null shard. |
| `orthoglmm apply-null --task-manifest DIR/manifest.json --out-prefix PREFIX` | Apply manifest null chunks, or one or more `--null-input` shards/globs, to observed results. |
| `orthoglmm plan-adaptive-nulls --results calibrated.csv --task-manifest DIR/manifest.json --task-output-dir EXTRA_DIR` | Inspect a pilot calibration and write an additional task manifest for under-resolved null pools. |
| `orthoglmm summarize --results calibrated_genome_wide_stats.csv --out summary.json` | Summarize modes, calibration status, empirical p/q completeness, null pool sizes, and provenance hashes. |
| `orthoglmm merge-parquet shard*.parquet --output merged.parquet` | Package-backed Parquet shard merge helper. |
| `orthoglmm smoke` | Run the tiny V1 prepare → solve → fit nulls → apply → summarize smoke workflow. |
| `orthoglmm version` / `orthoglmm --version` | Report package version and, for `version`, git state when available. |

Example:

```bash
orthoglmm make-tasks \
  --task-output-dir runs/test/tasks \
  -- \
  --genome-wide runs/test/genome_wide_stats.csv \
  --prep-npz runs/test/prep.npz \
  --calibration-backend solver_permutation \
  --solver-meta runs/test/solver_meta.json \
  --species-tree species_tree.nwk \
  --solver-null-scheme auto \
  --solver-null-binning auto \
  --solver-null-n-chunks 64 \
  --solver-null-perms 1000 \
  --solver-reps-per-bin 10 \
  --out-prefix runs/test/calibrated

orthoglmm run-tasks \
  --task-manifest runs/test/tasks/manifest.json \
  --chunk-indices 0-63 \
  --workers 8 \
  --resume

orthoglmm apply-null \
  --task-manifest runs/test/tasks/manifest.json \
  --out-prefix runs/test/calibrated
```

For large analyses where many calibrated rows hit the empirical p-value floor,
use an adaptive second pass. The planner uses raw score/Wald evidence only to
allocate more null depth; final inference still comes from combined calibrated
`empirical_p` and `empirical_q` values.

```bash
orthoglmm plan-adaptive-nulls \
  --results runs/test/calibrated_genome_wide_stats.parquet \
  --task-manifest runs/test/tasks/manifest.json \
  --task-output-dir runs/test/tasks_adaptive \
  --target-fdr 0.05 \
  --target-resolved-hits 1000 \
  --max-null-pool-size 50000

orthoglmm run-tasks \
  --task-manifest runs/test/tasks_adaptive/manifest.json \
  --resume

orthoglmm apply-null \
  --task-manifest runs/test/tasks_adaptive/manifest.json \
  --null-input 'runs/test/tasks/chunks/*.parquet' \
  --null-input 'runs/test/tasks_adaptive/chunks/*.parquet' \
  --out-prefix runs/test/calibrated_adaptive
```

Adaptive null shards carry a compatibility hash so pilot and deeper shards can
be pooled only when solver backend, feature bins, representatives, covariates,
and calibration settings match. Calibrated outputs include
`empirical_p_floor` and `empirical_p_floor_censored` for plotting plateaued
points honestly.

These commands do not introduce a new statistical method. They are manifest and
execution wrappers over the existing solver-null fit/apply calibration logic.
The automatic null selection happens inside that existing calibration logic:
`auto` chooses `fixed_trait_clade` / `hybrid` when `--species-tree` is present
and `phylo_matched` / `matched` otherwise.

## Optional Meta-Family Feature Layer

The `orthoglmm` console script can build similarity-derived OG meta-family
feature matrices as a secondary analysis layer. These commands do not add a new
association model; they generate feature matrices that are scanned and
calibrated with the same solver/null path as ordinary OG features.

| Command | Purpose |
| --- | --- |
| `orthoglmm make-og-reps --orthofinder Results --proteins proteins.faa --out og_reps.faa` | Select representative proteins per OG. Small OGs use the longest protein; larger OGs keep several longest representatives. |
| `orthoglmm build-og-links --og-reps og_reps.faa --engine mmseqs2 --out og_links.tsv` | Run MMseqs2 all-vs-all representative search and aggregate representative hits into weighted OG-OG edges. |
| `orthoglmm cluster-og-links --links og_links.tsv --engine mcl --out og_meta_families.tsv` | Cluster the OG-OG graph with MCL. |
| `orthoglmm make-meta-features --orthofinder Results --meta-families og_meta_families.tsv --out meta_features/` | Build `meta_family_presence`, `meta_family_copy_burden`, and `meta_family_diversity` matrices plus metadata. |
| `orthoglmm scan --prep-npz prep.npz --feature-matrix meta_features/meta_family_presence.tsv --feature-metadata meta_features/meta_family_presence_metadata.tsv --out-csv meta_presence_stats.csv --out-meta meta_presence_solver_meta.json` | Run the deterministic solver on an existing feature matrix. |

Default OG-link filters are conservative: `evalue <= 1e-5`, `bitscore >= 50`,
and both query and target coverage at least `0.4`. The OG-OG edge weight is the
maximum normalized bitscore across representative pairs. Meta-family matrices
carry metadata such as `meta_family_id`, `member_ogs`, edge counts, edge
weights, MCL inflation, and QC flags. If a Pfam feature summary is supplied to
`make-meta-features`, metadata also includes dominant Pfam and Pfam consistency
columns.

## `pixi run orthoglmm-filter-verify`
Consumes calibrated stats and emits verification metrics (`specificity`, `dosage_z`, `temporal_concordance`, etc.). Accepts `--species-tree`, `--target-branches`, `--top-n`, `--output`.

## `orthoglmm annotate-pfam` / `pixi run orthoglmm-tools annotate-pfam`
Append Pfam/HMMER domain summaries to OrthoGLMM result CSVs. This is annotation-only and preserves statistical result columns.

| Flag | Purpose |
| --- | --- |
| `--results` | Result CSV or directory of result CSVs with `feature_id`, `orthogroup_id`, or `parent_orthogroup_id`. |
| `--orthofinder` | OrthoFinder `Results_*` directory used to map genes to OG/HOG features. |
| `--pfam-domtblout` | HMMER `hmmscan --domtblout` output, preferably generated with `--cut_ga`. |
| `--pfam-hmm-dat` | `Pfam-A.hmm.dat` metadata file for names, accessions, descriptions, and clans. |
| `--out` | Output directory for annotated CSVs, Pfam summaries, and provenance. |

## Retired Bayesian pipeline
The `orthoglmm-pipeline` console script, wrapper shims, and runnable `python -m orthoglmm.pipeline` candidate workflow have been removed. `orthoglmm.pipeline` remains only as a small compatibility module that re-exports selected IO and predictor helpers for old imports, and its CLI exits with a migration message. Use `pixi run pipeline` or the explicit deterministic DAG instead.

## `orthoglmm merge-parquet` / `pixi run orthoglmm-merge-parquet`
Merge Parquet shards:

```bash
pixi run orthoglmm merge-parquet runs/*/*.parquet \
  --output merged.parquet \
  --source-column shard
```

The Pixi task `pixi run orthoglmm-merge-parquet ...` calls the same
package-backed implementation.

## `orthoglmm smoke` / `pixi run smoke-v1`
Run the synthetic V1 smoke workflow from `examples/v1_tiny_orthofinder`:

```bash
pixi run smoke-v1
pixi run orthoglmm smoke --output-dir /tmp/orthoglmm_smoke --overwrite
```

The smoke command validates that prepare, solver output bundles, packed
solver-null chunks, calibration apply, and `orthoglmm summarize` all produce the
expected files and columns. It writes `smoke_summary.json` in the output
directory.

## Utility commands
- `pixi run orthoglmm-tools doctor ...` – check the local environment and validate TOML/YAML/JSON configs before launching runs.
- `pixi run orthoglmm-tools evaluate-null ...` – summarize null suite uniformity.
- `pixi run orthoglmm-tools summarize-og ...` – pretty-print per-OG JSON.
- `pixi run orthoglmm-tools annotate-pfam ...` – append Pfam/HMMER domain summaries to result CSVs without changing statistical columns.
- `pixi run orthoglmm-tools build-node-calibrator ...` – pool node-level null z-scores and build isotonic calibrators.
- `pixi run orthoglmm-tools node-scan ...` – run internal-node max-stat scans. Use `--node-null-task fit-nulls` plus a separate observed-only run and `--node-null-task apply` for large sharded primary-node nulls.
- `pixi run orthoglmm-tools prep-tree ...` – alias/prune/graft species trees to match a species list.
- `pixi run orthoglmm-tools tree-batch-rename ...` – batch rename/prune tips across gene/species trees.
- `pixi run orthoglmm-tools tree-sweep-run ...` – run deterministic sweeps across alternative species trees.
- `pixi run orthoglmm-tools tree-sweep-summary ...` – summarize concordance across tree/covariance runs.
- `pixi run orthoglmm-tools trait-evolution ...` – fit continuous trait evolution models (BM/OU/EB/etc) via R.
- `pixi run orthoglmm-tools residualize-trait ...` – regress or SMA-residualize phenotypes against covariates.
- `pixi run orthoglmm-tools flag-sequence-targets ...` – route near-single-copy, alignment-safe OGs to sequence-model follow-up using terminal/path RER tests and optional stem-clade RER scans. The default allows minor duplicate annotation artifacts; use `--strict-single-copy` for a pure 1:1-only funnel.
- `pixi run sequence-triage --config sequence_followup.toml` – recommended sequence follow-up interface via a reproducible TOML file. Generate a starter with `pixi run sequence-triage --write-config-template sequence_followup.toml`; inspect it with `--dry-run`.
- `pixi run node-scan --config node_scan.toml` – recommended internal-node scan interface via TOML. Generate a starter with `pixi run node-scan --write-config-template node_scan.toml`; inspect it with `--dry-run`.
- `pixi run bench-solver` – micro-benchmark deterministic solver speed.
- `python -m orthoglmm.qq_plots --input ...` – generate QQ plots and λGC tables.
- `python scripts/summarize_candidates.py` – render PDF/Markdown summaries per candidate list.
