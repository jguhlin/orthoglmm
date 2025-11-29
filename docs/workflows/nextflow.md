# Nextflow Integration

`main.nf` wraps the CLI building blocks so you can launch HPC jobs with consistent environments. Both modes rely on the Pixi environment by default (`-profile pixi`).

## Modes
| Mode | Description |
| --- | --- |
| `legacy` | Full Bayesian SVI pipeline per orthogroup (JSON outputs). |
| `filter_verify` | Deterministic DAG: prepare → solve → calibrate → verify. |

## Common parameters
- `--gene_trees` glob of OG trees.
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
