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

## Species list & tree
- `species_names.txt` lists one species per line; ordering defines the phenotype vector order.
- `SpeciesTree.tre` must contain all species; optional for deterministic solver but required for clade nulls / Nextflow.

## Covariance matrix
- Symmetric positive-definite matrix exported by `create_phylo_relatedness_matrix.py`.
- Use the same ordering as `species_names.txt`.

## Orthogroup trees
- Files like `OG0000123_tree.txt` (Newick). Deterministic solver expects duplicates/losses encoded via branch labels.

## Null suites / calibration artifacts
- Stored under `null_suite*/` directories as JSON or parquet; this legacy null-suite format is no longer consumed by an installed package CLI. Production calibration uses solver-rerun nulls through `scripts/calibrate.py --calibration-backend solver_permutation`.

For concrete file examples, inspect `tests/data/` fixtures or the tarball smoke runs under `runs/test_tarball/`.
