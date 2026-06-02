# V1 Tiny OrthoFinder-Style Example

This is a synthetic workflow fixture for documentation and smoke checks. It is
not biological data and should not be used to evaluate statistical power or
biological interpretation.

Contents:

- `species.txt`: four species IDs.
- `traits.csv`: one binary trait plus simple BUSCO and GC covariates.
- `covariance.tsv`: small positive-definite phylogenetic covariance matrix.
- `species_tree.nwk`: species tree for fixed-trait clade calibration.
- `count_matrix.tsv`: orthogroup-by-species counts.
- `OrthoFinder/Results`: minimal OrthoFinder-like orthogroup and HOG tables.
- `proteins.faa`: synthetic proteins matching the OrthoFinder gene IDs.
- `pfam.domtblout` and `Pfam-A.hmm.dat`: tiny synthetic Pfam/HMMER fixtures for
  annotation command examples.

See `docs/v1-quickstart.md` for the commands that use these files.
