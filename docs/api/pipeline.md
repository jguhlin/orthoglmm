# Pipeline API

`orthoglmm.pipeline` exposes helpers if you need to script Bayesian runs without shelling out.

## Programmatic run
```python
from orthoglmm.pipeline import run_pipeline
from orthoglmm.pipeline_io import PipelineArgs

args = PipelineArgs(
    gene_tree_dir="data",
    species_list="species_names.txt",
    cov_matrix="covariance_matrix_new_regularized.txt",
    phenotype_file="GC_master.csv",
    phenotype_column="Eusocial",
    species_tree="SpeciesTree.tre",
    orthogroup_id="OG0000123",
)
run_pipeline(args)
```

`PipelineArgs` mirrors the CLI flags. `run_pipeline` handles:
1. Trait IO via `pipeline_io.prepare_trait_inputs` (returns phenotype arrays, covariates, manifests).
2. Predictor generation via `generate_predictors_from_tree` for presence/copy-number.
3. Model selection per test mode (Bernoulli vs. Poisson/NB/ZINB based on over-dispersion tests).
4. SVI loops using `pipeline_models.run_svi` with early stopping / guide selection.
5. Optional Laplace refinement + node tests + JSON emitters.

## Submodules
- `pipeline_io.py`: parsing CSVs, scaling covariates/BUSCO, packaging arrays.
- `pipeline_models.py`: NumPyro models and the `run_svi` helper.
- `pipeline_nodes.py`: node-test utilities, permutation logic.
- `pipeline_cli.py`: argparse wrapper used by `orthoglmm-pipeline`.
- `pipeline.py`: high-level orchestration and CLI entry point (imports everything above).

!!! note
    Full API docs (function-by-function reference) will be added after we stabilize type hints and public interfaces.
