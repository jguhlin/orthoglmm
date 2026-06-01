# CLI Reference

Run commands through Pixi tasks after `pixi install`. Use `--help` for the authoritative flag list; this page summarizes the most common switches.
For full command examples, see [Examples](examples.md).

Preferred deterministic discovery path:
`scripts/prepare_data.py -> scripts/run_ridge_solver.py -> scripts/calibrate.py --calibration-backend solver_permutation -> pixi run orthoglmm-filter-verify`

## `pixi run pipeline` / `scripts/run_pipeline.py` (one-command pipeline)

Runs all steps (prepare → solve → calibrate → QQ) for one or more phenotypes with recommended defaults.

| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic covariance matrix. |
| `--phenotype-file` | Trait CSV/TSV. |
| `--phenotype-columns` | One or more phenotype column names (space-separated). |
| `--gene-tree-glob` / `--gene-tree-list` / `--count-matrix` | Gene data source (pick one). |
| `--config` | Optional TOML/JSON/YAML config file. Keys match CLI option names; CLI flags override config values. |
| `--write-config-template` | Write a starter TOML/YAML config and exit. Does not require the normal pipeline inputs. |
| `--preset` | Calibration budget preset: `smoke`, `standard`, or `deep`. |
| `--dry-run` | Print the exact step commands without executing them. |
| `--outdir` | Output directory (default: `runs/`). |
| `--out-format` | Solver output format: `csv`, `parquet`, or `both` (default `both`). |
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
cov_matrix = "cov.txt"
phenotype_file = "traits.tsv"
phenotype_columns = ["TraitA", "TraitB"]
species_tree = "species_tree.nwk"

[gene_data]
# Pick one:
# count_matrix = "gene_counts.tsv"
orthofinder_results = "Results_May11"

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
| Flag | Purpose |
| --- | --- |
| `--species-list` | Text file of species IDs. |
| `--cov-matrix` | Phylogenetic covariance matrix. |
| `--phenotype-file` / `--phenotype-column` | Trait CSV + column name. |
| `--covariate-columns` | Comma-separated covariates (standardized). |
| `--busco-column` | BUSCO completeness in percent (0–100). |
| `--bridge-scale`, `--bridge-r2-disable` | Tuning for bridge weighting fallback. |
| `--pc-covariates` | Optional PCA covariates for low-\(n_{eff}\) fallback. |

## `pixi run orthoglmm-laplace` / `scripts/run_ridge_solver.py`
Key options:
- Shared: `--prep-npz`, `--ridge-lambda`, `--rho-blend`, `--auto-rho`, `--neff-threshold`, `--out-format`.
- `--auto-rho`: auto-tune rho_blend to achieve target n_eff (recommended; ignores `--rho-blend`).
- Tree mode: `--gene-tree-glob` or `--gene-tree-list`.
- Matrix mode (no trees): `--count-matrix` (first column IDs, other columns species) and optional `--count-matrix-sep`.
- Feature-matrix mode: `--feature-matrix` plus optional `--feature-metadata`.
- OrthoFinder mode: `--orthofinder-results` discovers HOGs, duplication events,
  and putative xenologs; use `--no-include-hogs`,
  `--no-include-orthogroups`, `--no-include-duplications`, or
  `--no-include-xenologs` to disable a class. `--hog-levels auto` keeps the
  default HOG scan bounded; use `all` only for deliberate exhaustive scans.
- Checkpointing: `--checkpoint-every` writes to `checkpoints/<out_stem>.checkpoint.csv` by default; use `--checkpoint-path` to override. `--resume` can still read the older sibling `<out>.checkpoint.csv` path with a warning.

## `scripts/calibrate.py`
| Flag | Purpose |
| --- | --- |
| `--genome-wide` | Solver CSV/Parquet. |
| `--prep-npz` | Same prep bundle used by the solver. |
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
| `--out-prefix` | Prefix for genome-wide/top/calibrator outputs. |
| `--skip-null-parquet` | Disable writing `_null_chunks.parquet`. |

This is the calibration entry point used by the deterministic DAG and Nextflow. The preferred current operational path is explicit `--calibration-backend solver_permutation` plus `fixed_trait_clade` / `hybrid` null reruns for highly structured binary traits. For large datasets, run `fit` as an array job, then run one `apply` job over the generated shards. The legacy `parametric` backend remains available for diagnostics only.

For whole-genome transitions, target about 10,000 nulls per populated presence bin, for example `--solver-reps-per-bin 10 --solver-null-perms 1000`. This keeps the empirical p-value floor near \(10^{-4}\) and prevents `lambda90` from saturating at shallow null depth.

## `pixi run orthoglmm-filter-verify`
Consumes calibrated stats and emits verification metrics (`specificity`, `dosage_z`, `temporal_concordance`, etc.). Accepts `--species-tree`, `--target-branches`, `--top-n`, `--output`.

## Retired Bayesian pipeline
The `orthoglmm-pipeline` console script, wrapper shims, and runnable `python -m orthoglmm.pipeline` candidate workflow have been removed. `orthoglmm.pipeline` remains only as a small compatibility module that re-exports selected IO and predictor helpers for old imports, and its CLI exits with a migration message. Use `pixi run pipeline` or the explicit deterministic DAG instead.

## `pixi run orthoglmm-merge-parquet`
Merge Parquet shards: `pixi run orthoglmm-merge-parquet runs/*/*.parquet --output merged.parquet --source-column shard`.

## Utility commands
- `pixi run orthoglmm-tools doctor ...` – check the local environment and validate TOML/YAML/JSON configs before launching runs.
- `pixi run orthoglmm-tools evaluate-null ...` – summarize null suite uniformity.
- `pixi run orthoglmm-tools summarize-og ...` – pretty-print per-OG JSON.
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
- `pixi run bench-laplace` – micro-benchmark deterministic solver speed.
- `python -m orthoglmm.qq_plots --input ...` – generate QQ plots and λGC tables.
- `python scripts/summarize_candidates.py` – render PDF/Markdown summaries per candidate list.
