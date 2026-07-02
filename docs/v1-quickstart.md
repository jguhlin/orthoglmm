# V1 Quickstart

This quickstart uses the synthetic files in
`examples/v1_tiny_orthofinder/`. The dataset is intentionally tiny and is only
for checking command wiring, output schemas, packed calibration, resume, and
Pfam annotation.

To run the core smoke workflow in one command:

```bash
pixi run smoke-v1
# or choose an output directory
pixi run orthoglmm smoke --output-dir runs/v1_tiny_smoke --overwrite
```

## Prepare Trait Inputs

```bash
mkdir -p runs/v1_tiny

pixi run python scripts/prepare_data.py \
  --species-list examples/v1_tiny_orthofinder/species.txt \
  --cov-matrix examples/v1_tiny_orthofinder/covariance.tsv \
  --phenotype-file examples/v1_tiny_orthofinder/traits.csv \
  --phenotype-column Trait \
  --busco-column BUSCO \
  --covariate-columns GC \
  --out-prefix runs/v1_tiny/prep
```

This writes `runs/v1_tiny/prep.npz`, plus metadata and provenance files. The
species list, phylogenetic relatedness matrix, phenotype vector, covariates,
and bridge weights are then reused by the scan and calibration steps.

## Run The Observed Scan

Use the tiny OrthoFinder-like directory as the feature source:

```bash
pixi run python scripts/run_ridge_solver.py \
  --prep-npz runs/v1_tiny/prep.npz \
  --orthofinder-results examples/v1_tiny_orthofinder/OrthoFinder/Results \
  --auto-rho \
  --ridge-lambda 0.05 \
  --out-csv runs/v1_tiny/genome_wide_stats.csv \
  --out-format both \
  --out-meta runs/v1_tiny/solver_meta.json
```

The observed scan writes raw Wald statistics. These are useful diagnostics, but
they are not the final inference columns for v1.

## Fit Packed Solver Nulls

For a real production run, increase the number of representatives and
permutations. For this tiny fixture, keep the null depth small:

```bash
pixi run python scripts/calibrate.py \
  --genome-wide runs/v1_tiny/genome_wide_stats.csv \
  --prep-npz runs/v1_tiny/prep.npz \
  --calibration-backend solver_permutation \
  --solver-meta runs/v1_tiny/solver_meta.json \
  --species-tree examples/v1_tiny_orthofinder/species_tree.nwk \
  --trait-name Trait \
  --solver-null-task fit \
  --solver-null-n-chunks 2 \
  --solver-null-chunk-indices 0-1 \
  --solver-null-workers 2 \
  --solver-null-output-dir runs/v1_tiny/null_chunks \
  --resume \
  --solver-null-scheme fixed_trait_clade \
  --solver-null-binning hybrid \
  --solver-null-ogs 4 \
  --solver-reps-per-bin 1 \
  --solver-null-perms 4 \
  --solver-null-min-pool 1 \
  --out-prefix runs/v1_tiny/null_fit
```

The packed fit writes deterministic `chunk{index}.parquet` files and metadata
under `runs/v1_tiny/null_chunks/`. Re-running the same command with `--resume`
skips valid completed chunks after checking settings and output hashes.

## Apply Nulls

```bash
pixi run python scripts/calibrate.py \
  --genome-wide runs/v1_tiny/genome_wide_stats.csv \
  --prep-npz runs/v1_tiny/prep.npz \
  --calibration-backend solver_permutation \
  --solver-meta runs/v1_tiny/solver_meta.json \
  --species-tree examples/v1_tiny_orthofinder/species_tree.nwk \
  --trait-name Trait \
  --solver-null-task apply \
  --solver-null-input 'runs/v1_tiny/null_chunks/chunk*.parquet' \
  --solver-null-scheme fixed_trait_clade \
  --solver-null-binning hybrid \
  --solver-null-ogs 4 \
  --solver-reps-per-bin 1 \
  --solver-null-perms 4 \
  --solver-null-min-pool 1 \
  --out-prefix runs/v1_tiny/calibrated
```

The calibrated table is `runs/v1_tiny/calibrated_genome_wide_stats.csv`. For
v1, use `empirical_p` and `empirical_q` as the final reported inference
columns. The legacy `p_val_calibrated` and `fdr` columns remain for
compatibility.

Write a compact run summary:

```bash
pixi run orthoglmm summarize \
  --results runs/v1_tiny/calibrated_genome_wide_stats.csv \
  --out runs/v1_tiny/calibrated_summary.json
```

## Optional Pfam Annotation

The example includes a tiny synthetic `domtblout` and Pfam metadata file. In a
real run, generate `domtblout` with HMMER:

```bash
hmmscan --cut_ga \
  --domtblout pfam.domtblout \
  Pfam-A.hmm \
  proteins.faa
```

Then annotate the calibrated results:

```bash
pixi run orthoglmm annotate-pfam \
  --results runs/v1_tiny/calibrated_genome_wide_stats.csv \
  --orthofinder examples/v1_tiny_orthofinder/OrthoFinder/Results \
  --pfam-domtblout examples/v1_tiny_orthofinder/pfam.domtblout \
  --pfam-hmm-dat examples/v1_tiny_orthofinder/Pfam-A.hmm.dat \
  --out runs/v1_tiny/pfam
```

Pfam columns are appended as annotation only. They do not change Wald p-values,
empirical p-values, empirical q-values, calibration bins, or QC flags.

## Optional Meta-Family Sensitivity Layer

Meta-families are a secondary feature layer for asking whether broader
similarity-derived groups of related OGs support the same biology. They do not
replace the primary OG scan.

```bash
pixi run orthoglmm make-og-reps \
  --orthofinder examples/v1_tiny_orthofinder/OrthoFinder/Results \
  --proteins examples/v1_tiny_orthofinder/proteins.faa \
  --out runs/v1_tiny/og_reps.faa

pixi run orthoglmm build-og-links \
  --og-reps runs/v1_tiny/og_reps.faa \
  --engine mmseqs2 \
  --out runs/v1_tiny/og_links.tsv

pixi run orthoglmm cluster-og-links \
  --links runs/v1_tiny/og_links.tsv \
  --engine mcl \
  --out runs/v1_tiny/og_meta_families.tsv

pixi run orthoglmm make-meta-features \
  --orthofinder examples/v1_tiny_orthofinder/OrthoFinder/Results \
  --meta-families runs/v1_tiny/og_meta_families.tsv \
  --out runs/v1_tiny/meta_features
```

Then scan a generated matrix with the same deterministic solver:

```bash
pixi run orthoglmm scan \
  --prep-npz runs/v1_tiny/prep.npz \
  --feature-matrix runs/v1_tiny/meta_features/meta_family_presence.tsv \
  --feature-metadata runs/v1_tiny/meta_features/meta_family_presence_metadata.tsv \
  --auto-rho \
  --out-csv runs/v1_tiny/meta_presence_stats.csv \
  --out-meta runs/v1_tiny/meta_presence_solver_meta.json
```

Calibrate meta-family scans with the same packed null commands shown above,
using the meta-family observed scan and solver metadata as inputs.

## What To Check

For this tiny fixture, the point is not statistical depth. Check that:

- observed scan outputs are produced;
- packed null chunks and metadata are written;
- `--resume` skips valid completed chunks;
- apply mode writes `empirical_p`, `empirical_q`, calibration status, provenance
  hashes, and QC flags;
- Pfam annotation preserves all statistical columns and appends domain columns;
- optional meta-family matrices can be generated and scanned as a secondary
  feature layer.
