# Inputs & File Schemas

## Phenotypes & Covariates {#phenotypes-covariates}
| Column | Description | Notes |
| --- | --- | --- |
| `Species` | Matches the species list and tree tips | Required |
| Trait column(s) | Referenced via `--phenotype-column` or manifest `traits_csv` | Numeric or binary |
| `BUSCO` | Completeness scores in percent (0–100) | Optional; scaled and centered |
| Covariates | e.g., GC content columns | Standardized internally |

BUSCO handling uses:

\[
\tilde{b}_i = \frac{b_i}{100}
\]

\[
z_i =
\frac{\tilde{b}_i - \mu_{\tilde{b}}}
{\sigma_{\tilde{b}} + 10^{-8}},
\]

dropping species where `BUSCO` is missing and removing the entire column if \(\sigma_{\tilde{b}} = 0\) or every entry is NA.

- Provide covariate names via `--covariate-columns`; each column \(x\) is standardized as \((x - \bar{x})/(\mathrm{sd}(x)+10^{-8})\).
- The deterministic and Bayesian pipelines share this prep step, so trait alignment stays consistent.

## Species List And Tree
- A species-list file lists one species per line; ordering defines the phenotype vector order.
- The species tree must contain all species; optional for deterministic solver but required for clade nulls / Nextflow.

## Phylogenetic Relatedness Matrix

The solver input named `--cov-matrix` / `COV_MATRIX` is a phylogenetic
relatedness matrix, not a genomic relationship matrix. Prefer **PRM** or
**phylogenetic relatedness matrix** in runbooks and directory names. Existing
paths named `grm/` are legacy.

- Symmetric positive-definite matrix exported by
  `create_phylo_relatedness_matrix.py`.
- Derived from the species tree under the project convention for phylogenetic
  covariance.
- Uses the same ordering as the species-list file.
- Must be regenerated whenever species are added, removed, renamed, or
  reordered.
- Keep the source species tree alongside the PRM because calibration and
  follow-up scans need topology, not only the dense matrix.

## Orthogroup trees
- Files like `OG0000123_tree.txt` (Newick). Deterministic solver expects duplicates/losses encoded via branch labels.

## OrthoFinder feature inputs
`pixi run pipeline` and `scripts/run_ridge_solver.py` can use an OrthoFinder
`Results_*` directory directly via `orthofinder_results` in TOML or
`--orthofinder-results` on the CLI. The runner normalizes OrthoFinder outputs
into `orthofinder_features_matrix.tsv`,
`orthofinder_features_metadata.tsv`, and
`orthofinder_features_manifest.json` beside the solver output; calibration
then reuses those exact normalized files through `solver_meta.json`.

Supported feature classes:

- Flat orthogroups from `Orthogroups/Orthogroups.GeneCount.tsv`.
- HOGs from `Phylogenetic_Hierarchical_Orthogroups/N*.tsv`. Nested HOGs are
  pruned by default with a phenotype-blind Jaccard mask threshold of `0.95`.
  Large datasets can also set `hog_max_per_parent` /
  `--hog-max-per-parent` to cap representatives per parent orthogroup.
  `hog_levels = "auto"` scans the first representative HOG level; set
  `hog_levels = "all"` or a comma-separated list such as `"N1,N25"` for
  broader scans.
- Duplication events from `Gene_Duplication_Events/Duplications.tsv`. The
  solver emits both event-level features and parent-orthogroup aggregate
  duplication burden features.
- Putative xenolog burdens from `Putative_Xenologs/`. These are exploratory
  burden tests and are labelled as putative in metadata.

The resulting solver modes are:

- `presence_absence` and `copy_number` for OG/HOG count rows.
- `duplication_presence` and `duplication_count` for duplication features.
- `xenolog_presence` and `xenolog_count` for putative xenolog features.

These are not GWAS tests. They are hierarchical orthology, duplication-retention,
and putative-xenolog burden tests under the same phylogenetic GLMM and
solver-rerun calibration framework.

## Null suites / calibration artifacts
- Stored under `null_suite*/` directories as JSON or parquet; this legacy null-suite format is no longer consumed by an installed package CLI. Production calibration uses solver-rerun nulls through `scripts/calibrate.py --calibration-backend solver_permutation`.

For concrete file examples, inspect `tests/data/` fixtures or the tarball smoke runs under `runs/test_tarball/`.
