# Retired Bayesian / Variational Workflow

The NumPyro/SVI candidate runner has been removed from the supported workflow surface. `python -m orthoglmm.pipeline` now exits with a retirement message, and Nextflow no longer supports `--mode legacy` or `--mode legacy_matrix`.

Use the deterministic workflow for production scans:

```bash
pixi run pipeline \
  --species-list species_list.txt \
  --cov-matrix phylo_relatedness_matrix.tsv \
  --phenotype-file phenotypes.tsv \
  --phenotype-columns Eusocial \
  --gene-tree-glob 'data/OG*_tree.txt' \
  --species-tree species_tree.nwk \
  --outdir runs/eusocial
```

Reusable pieces from the old monolith were kept in focused modules:

- `orthoglmm.pipeline_io`: trait/covariate loading, BUSCO scaling, count-matrix helpers.
- `orthoglmm.predictors`: gene-tree predictor construction and reconciliation counts.
- `orthoglmm.node_scan`: supported internal-node scan and convergence follow-up.
