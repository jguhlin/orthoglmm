# Recommended Research Workflow

This is the production research path for a trait analysis. The intended user
interface is TOML-first: generate a config, inspect it with `--dry-run`, then
execute the run.

For operational details, scheduler runbooks, matrix-cache settings, calibration
depth, and post-run validation, see [OrthoGLMM Production Guide](production-guide.md).

For the equations behind each stage, see [Mathematical Methods](mathematical-methods.md).

## 1. Environment Check

```bash
pixi install
pixi run orthoglmm-tools doctor
```

Optional config validation:

```bash
pixi run orthoglmm-tools doctor \
  --pipeline-config run.toml \
  --sequence-config sequence_followup.toml \
  --node-config node_scan.toml
```

`doctor` checks core Python modules, optional external commands such as
`diamond` and `mafft`, and config syntax/keys. Missing optional external
commands are warnings unless `--strict` is used.
It also catches cluster runtime issues, including stale inherited
`LD_PRELOAD` settings that can make compiled packages such as `pyarrow` bind to
the system C++ runtime instead of Pixi's conda-forge runtime.

## 2. Genome-Content Scan

```bash
pixi run pipeline --write-config-template run.toml
pixi run pipeline --config run.toml --dry-run
pixi run pipeline --config run.toml
```

This is the primary discovery analysis. It tests orthogroup presence/absence
and copy number against the phenotype, then calibrates the genome-wide results
with solver-rerun null statistics.

When the config uses `orthofinder_results = "Results_*"`, the same pipeline
also runs the default hierarchical feature set:

- HOG presence/copy-number features, with near-identical nested HOG masks
  pruned before solving.
- Duplication event and duplication-burden features.
- Putative xenolog burden features.

Those additional modes are prioritization and localization layers for genome
content evolution. They are useful for supplemental candidate lists and
follow-up hypotheses, but they should be described as HOG, duplication-retention,
and putative-xenolog burden tests rather than GWAS.

For structured binary traits, include a species tree in the TOML. With
`solver_null_scheme = "auto"` and `solver_null_binning = "auto"`, this selects
`fixed_trait_clade` plus `hybrid`; without a species tree the pipeline falls
back to `phylo_matched` plus `matched`.

Claim supported: genome-content association after phylogenetic calibration.

Claim not supported: amino-acid convergence or codon-level positive selection.

## 3. Sequence Follow-up Prioritization

```bash
pixi run sequence-triage --write-config-template sequence_followup.toml
pixi run sequence-triage --config sequence_followup.toml --dry-run
pixi run sequence-triage --config sequence_followup.toml
```

This is a routing layer for sequence-evolution follow-up. The default is
near-single-copy rather than strict 1:1, so useful candidates with minor
annotation or transcript noise are retained and marked with
`relaxed_orthology_flag`.

Claim supported: prioritized candidate list for external sequence models such
as HyPhy, PAML, BUSTED/aBSREL-style tests, BayesPhylogenies-style tests, or
convergent-substitution analyses.

Claim not supported: final positive-selection or convergent-substitution
inference.

## 4. Internal-Node Follow-up

```bash
pixi run node-scan --write-config-template node_scan.toml
pixi run node-scan --config node_scan.toml --dry-run
pixi run node-scan --config node_scan.toml
```

This localizes content associations to clades inside each orthogroup gene tree.
It is a follow-up layer, not the first-line genome-wide discovery test.

Claim supported: scan-adjusted evidence that a tested gene-tree internal node
is phenotype-enriched.

Claim not supported: artificial combinations of unrelated clades. Stepwise
convergence only adds disjoint nodes that exist in the gene tree.

## 5. Reporting

For manuscripts and supplements, report these separately:

- Calibrated genome-content results from `pipeline`.
- Sequence-prioritization targets from `sequence-triage`.
- Node-localized content signals from `node-scan`.

Keep the full audit files for denominators and failure modes. Target tables are
for review; audit tables are for reproducibility.
