# Pfam Annotation Overlay

Pfam annotation in v1 is a post-scan interpretation layer. It annotates
orthogroup or HOG result rows with domain summaries from HMMER/Pfam output; it
does not change Wald p-values, empirical p-values, FDR values, calibration bins,
or any other statistical inference column.

## Run HMMER

Run `hmmscan` outside OrthoGLMM against the Pfam HMM database:

```bash
hmmscan --cut_ga \
  --domtblout pfam.domtblout \
  Pfam-A.hmm \
  proteins.faa
```

Use `--cut_ga` for v1 Pfam annotation. Pfam HMMs include curated gathering
thresholds, and this keeps OrthoGLMM's annotation step simple: it trusts the
domain rows already reported in `domtblout`.

## Annotate Results

```bash
orthoglmm annotate-pfam \
  --results results/ \
  --orthofinder path/to/OrthoFinder/Results/ \
  --pfam-domtblout pfam.domtblout \
  --pfam-hmm-dat Pfam-A.hmm.dat \
  --out results_pfam/
```

The same command is also available as:

```bash
orthoglmm-tools annotate-pfam ...
```

`--results` may be a single CSV or a directory of CSVs. CSV rows must contain
`feature_id`, `orthogroup_id`, or `parent_orthogroup_id`. Original result rows
and statistical columns are preserved in order, and Pfam columns are appended.

## Output Columns

The annotated result CSVs add:

- `pfam_coverage`: fraction of mapped feature genes with at least one Pfam hit.
- `n_genes_with_pfam`: number of mapped feature genes with a Pfam hit.
- `top_pfam_ids`: semicolon-separated Pfam IDs ordered by frequency.
- `top_pfam_names`: names corresponding to `top_pfam_ids`.
- `top_pfam_descriptions`: descriptions from `Pfam-A.hmm.dat`.
- `top_pfam_accessions`: Pfam accessions.
- `domain_architecture_consensus`: most common ordered Pfam architecture across
  hit-bearing genes.
- `n_domain_architectures`: number of distinct architectures in the feature.
- `domain_architecture_entropy`: Shannon entropy of architecture frequencies.
- `top_pfam_clans` and `top_pfam_clan_names`: clan IDs where present in the
  Pfam metadata.

The output directory also contains:

- `pfam_feature_summary.csv`: one row per mapped OG/HOG feature.
- `pfam_domain_hits.csv`: parsed HMMER domain hits with Pfam metadata.
- `pfam_annotation_provenance.json`: input paths, input hashes, outputs, package
  version, and git commit when available.

## Interpretation

Pfam domains and clans help interpret candidate biology, especially when an
orthogroup name is uninformative. They are not association features in v1. Do
not interpret repeated Pfam domains or clans as burden tests unless a future
method explicitly implements and validates that analysis.
