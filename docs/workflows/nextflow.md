# Nextflow Integration

`main.nf` wraps an older deterministic filter/verify path so you can launch HPC jobs with consistent environments. It relies on the Pixi environment by default (`-profile pixi`). On the cluster, load Java first, for example `module load java/17`.

For current production runs with chunked observed scans and solver-rerun
calibration, use the pattern in [Run With Nextflow](../tutorials/nextflow.md).
That tutorial wraps `orthoglmm-solver` plus `orthoglmm make-tasks`,
`run-tasks`, `merge-null`, and `apply-null`.

## Mode
Only `filter_verify` is supported by the repository `main.nf`. The retired
Bayesian/SVI `legacy` and `legacy_matrix` modes now fail fast with a migration
error.

## Common parameters
- `--gene_trees` glob of OG trees.
- `--count_matrix` optional gene-family-by-species count table; when set, the solver uses matrix mode instead of gene trees.
- `--phenotype_file`, `--phenotype_column`, `--species_list`, `--cov_matrix`, `--species_tree`.
- `--traits_csv` lets you batch multiple phenotypes; otherwise specify a single `--phenotype_column`.
- `--n_null`, `--top_n`, `--output_dir` control calibration/summary stages in `filter_verify`.

## Example
```bash
nextflow run main.nf -profile pixi \
  --mode filter_verify \
  --gene_trees "data/OG*_tree.txt" \
  --traits_csv traits_manifest.csv \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --phenotype_file GC_master.csv \
  --species_tree SpeciesTree.tre \
  --n_null 200000 \
  --top_n 2000 \
  --output_dir nextflow_results
```

Set `NXF_VER=23.10.0`+ for best results. The workflow delegates to `pixi run` commands, so testing with the bare CLIs first is recommended.
