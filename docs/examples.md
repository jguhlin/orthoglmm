# Examples

## 1) Prep a species tree with aliasing and genus grafting
```bash
pixi run python -m orthoglmm.tools prep-tree \
  --species-list examples/v1_tiny_orthofinder/species.txt \
  --tree examples/v1_tiny_orthofinder/species_tree.nwk \
  --alias-map species_aliases.csv \
  --genus-map species_to_genus.csv \
  --out-tree SpeciesTree.prep.tre \
  --out-species-list species_names.prep.txt \
  --report tree_prep_report.csv
```

Then build the phylogenetic relatedness matrix (PRM):
```bash
pixi run python create_phylo_relatedness_matrix.py \
  --species_tree SpeciesTree.prep.tre \
  --output_matrix phylo_relatedness_matrix.tsv \
  --output_species species_names.prep.txt
```

## 2) Batch-rename/prune many trees
```bash
pixi run python -m orthoglmm.tools tree-batch-rename \
  --tree-glob "gene_trees/*_tree.txt" \
  --alias-map species_aliases.csv \
  --species-list species_names.prep.txt \
  --out-dir gene_trees_renamed \
  --suffix _renamed \
  --report gene_tree_rename_report.csv
```

## 3) Sensitivity sweep across multiple species trees
Run the deterministic sweep:
```bash
pixi run python -m orthoglmm.tools tree-sweep-run \
  --trees TreeA.tre TreeB.tre TreeC.tre \
  --labels A B C \
  --phenotype-file phenotypes.csv \
  --phenotype-column Trait \
  --gene-tree-glob "gene_trees/*_tree.txt" \
  --out-dir sweep_runs
```

Summarize concordance:
```bash
pixi run python -m orthoglmm.tools tree-sweep-summary \
  --stats sweep_runs/A/genome_wide_stats.csv sweep_runs/B/genome_wide_stats.csv \
  --test presence_absence \
  --top-k 500 \
  --out sweep_summary.csv
```

## 4) Residualize a trait against size covariates
```bash
pixi run python -m orthoglmm.tools residualize-trait \
  --input-csv phenotypes.csv \
  --trait-column CuticleVolume \
  --covariate-columns BodyVolume \
  --method sma \
  --out-csv phenotypes_resid.csv \
  --out-column CuticleVolume_resid
```

## 5) Trait evolution diagnostics (BM/OU/EB/etc.)
Requires R with `ape`, `phytools`, and `geiger` installed.
```bash
pixi run python -m orthoglmm.tools trait-evolution \
  --tree examples/v1_tiny_orthofinder/species_tree.nwk \
  --phenotype-csv phenotypes.csv \
  --trait-column Trait \
  --out-csv trait_evolution_models.csv
```
