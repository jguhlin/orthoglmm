# Similarity-Derived Meta-Families

The meta-family layer is an optional secondary analysis. It does not replace
the primary OG/HOG scan. Instead, it asks whether related OrthoFinder
orthogroups support the same trait association after being joined into broader
similarity-derived feature units.

Use this layer when ancient duplication or deeper homology may split a
biologically coherent family across multiple OGs. Report it as a sensitivity or
biology interpretation layer, not as the core OrthoGLMM test.

## Build Representatives

Create representative proteins from OrthoFinder OG membership and a protein
FASTA whose first header token matches OrthoFinder gene IDs:

```bash
orthoglmm make-og-reps \
  --orthofinder Results/ \
  --proteins proteins.faa \
  --out og_reps.faa
```

Defaults are conservative:

- OGs with fewer than 20 genes use the longest protein.
- Larger OGs use the top 5 longest proteins.
- Proteins shorter than 30 amino acids are ignored.

The command also writes `og_reps.tsv` and `og_reps.missing.tsv`.

## Build OG Links

Run MMseqs2 all-vs-all on representatives:

```bash
orthoglmm build-og-links \
  --og-reps og_reps.faa \
  --engine mmseqs2 \
  --out og_links.tsv
```

Default filters are:

- `evalue <= 1e-5`
- `bitscore >= 50`
- query and target coverage at least `0.4`
- same-OG and self hits excluded

The OG-OG edge weight is the maximum normalized bitscore across representative
pairs.

## Cluster Links

Cluster the OG-OG graph with MCL:

```bash
orthoglmm cluster-og-links \
  --links og_links.tsv \
  --engine mcl \
  --out og_meta_families.tsv
```

The default MCL inflation is `2.0`. Singleton clusters are excluded by default
because they duplicate the primary OG scan.

## Make Feature Matrices

Create feature matrices from the clustered OG sets:

```bash
orthoglmm make-meta-features \
  --orthofinder Results/ \
  --meta-families og_meta_families.tsv \
  --out meta_features/
```

Outputs:

- `meta_family_presence.tsv`: any member OG is present.
- `meta_family_copy_burden.tsv`: summed copy number across member OGs.
- `meta_family_diversity.tsv`: number of member OGs present.
- matching `*_metadata.tsv` files and `meta_features_manifest.json`.

For paper-facing analyses, start with `meta_family_presence` and
`meta_family_copy_burden`. Diversity is useful but more interpretive.

## Scan And Calibrate

Run the normal solver on a generated matrix:

```bash
orthoglmm scan \
  --prep-npz prep.npz \
  --feature-matrix meta_features/meta_family_presence.tsv \
  --feature-metadata meta_features/meta_family_presence_metadata.tsv \
  --out-csv meta_presence_stats.csv \
  --out-meta meta_presence_solver_meta.json
```

Then calibrate with the same solver-permutation workflow used for OG/HOG
features. The meta-family layer adds feature matrices only; it does not add a
new statistical null.

## Metadata And QC

Meta-family metadata includes member OGs, edge counts, edge weights, MCL
inflation, representative settings, and conservative warning flags such as
`large_cluster`, `low_coverage_edges`, `single_domain_driven`, and
`many_multidomain_members`.

If Pfam feature summaries are supplied to `make-meta-features`, metadata also
includes `dominant_pfam` and `pfam_consistency`.
