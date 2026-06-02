# Comparator Positioning

OrthoGLMM v1 is a calibrated genome-content association workflow for
OrthoFinder-derived features. It is designed for orthogroups, HOGs,
duplication-derived features, and putative xenolog burdens, with phylogenetic
covariance and empirical solver-null calibration.

## What OrthoGLMM Is For

OrthoGLMM tests whether genome-content features are associated with a trait
after accounting for phylogenetic covariance and optional covariates. The
preferred v1 inference path is:

```text
observed scan -> fixed-trait clade empirical null -> empirical p/q values
```

The final inference columns are `empirical_p` and `empirical_q`. Raw Wald
p-values are diagnostic inputs, not final claims.

## Neighboring Tools

CALANGO focuses on comparative genomics over annotation terms. It is closest
when the scientific question is already expressed as functional categories or
ontology terms. OrthoGLMM instead starts from OrthoFinder-derived genome-content
features and optionally overlays annotations afterward.

Scoary2, treeWAS, and pyseer are microbial pan-GWAS relatives. They are useful
when variants, genes, or k-mers are defined across microbial samples and the
trait/genotype orientation fits pan-GWAS assumptions. OrthoGLMM keeps the
primary model oriented around gene-content responses with phylogenetic
covariance and calibrated clade-shuffled nulls.

SimPhyNI is a useful methodological neighbor for simulation-calibrated binary
trait association. OrthoGLMM v1 does not replace its fixed-trait clade null with
simulation-only calibration; simulation-style nulls are a later method track.

CAFE, BadiRate, COUNT, and GLOOME model gene-family gain/loss or copy-number
evolution. They are useful background models for family evolution. OrthoGLMM is
the association layer: it asks whether feature presence or copy number is
associated with a trait under calibrated empirical nulls.

## V1 Boundaries

Pfam is annotation-only in v1. Pfam domains, clans, and domain architectures
help interpret hits, but they are not scanned or tested as association
features.

The v1 release should not add score tests, SPA, adaptive Monte Carlo,
simulation-only replacements for fixed-trait clade calibration, Pfam burden
tests, all-against-all OG modes, or required workflow engines. Those are later
method or infrastructure tracks after parity and validation.
