# Code Map

This page walks through every top-level module/script so you can find the right entry point quickly.

| Path | Purpose |
| --- | --- |
| `orthoglmm/__init__.py` | Package exports for solver + pipeline CLIs. |
| `orthoglmm/solver.py` | Deterministic ridge/Laplace GLMM implementation (Newton-CG core, Hessian utilities, chunked batching). |
| `orthoglmm/pipeline.py` | Deprecated candidate-level Bayesian SVI CLI; not the recommended genome-wide discovery path. |
| `orthoglmm/pipeline_io.py` | Trait/covariate loaders, BUSCO scaling, manifest parsing. |
| `orthoglmm/pipeline_models.py` | NumPyro model definitions, SVI runner, guide builders. |
| `orthoglmm/pipeline_nodes.py` | Node-level tests, permutation blocks, posterior sampling helpers. |
| `orthoglmm/pipeline_cli.py` | Deprecated compatibility wrapper around `orthoglmm.pipeline`. |
| `orthoglmm/cli.py` | Deprecated compatibility shim; no longer exposed as a package console script. |
| `orthoglmm/cli_filter_verify.py` | CLI wrapper for verification step. |
| `orthoglmm/cli_calibrate.py` | Deprecated CLI wrapper that builds a calibrator JSON from `NULL_*.json` null-suite outputs. |
| `orthoglmm/nulls.py` | Pagel λ estimation, null draws, isotonic calibration utilities (single source of truth). |
| `orthoglmm/qq_plots.py` | Command-line QQ plot generator for calibrated stats. |
| `orthoglmm/tools.py` | Multi-tool CLI (null evaluation, summarize OG JSON, node calibrator builder). |
| `scripts/prepare_data.py` | Generates `prep.npz` bundles from phenotype/covariate CSVs. |
| `scripts/run_ridge_solver.py` | Batch runner around `orthoglmm.solver`. |
| `scripts/calibrate.py` | Production genome-wide calibration script used by the deterministic DAG and Nextflow. |
| `orthoglmm/provenance.py` | Shared provenance writer for production CLIs. |
| `scripts/verify_candidates.py` | Specificity/dosage helper functions + CLI used by tests. |
| `scripts/summarize_candidates.py` | Formats hit summaries/plots for downstream analysis. |
| `scripts/bench_laplace.py` | Benchmark harness for deterministic solver throughput. |
| `scripts/merge_parquet.py` | New helper to merge Parquet shards from solver/calibrator outputs. |
| `main.nf` | Nextflow workflow orchestrating either legacy (Bayesian) or filter+verify DAGs. |
| `nextflow.config`, `local.config` | Profiles and resource settings for Nextflow runs. |
| `tests/` | Pytest suite covering IO, solver, calibrator, verifier, CLI glue. Each file mirrors a subsystem: e.g., `test_nulls_calibrator.py`, `test_pipeline_cli.py`. |
| `analysis/` | Historical notebooks and one-off studies (not part of the shipping pipeline). |
| `runs/` | Gitignored directory where tarball/regression outputs live. |
| `HOW_TO_RUN.md` | Legacy HPC playbook; now a pointer to MkDocs. |
| `README.md` | GitHub landing page with environment summary + CLI table. |
| `TODO.md`, `REFACTOR.md`, `DOCS_TODO.md` | Backlog tracking for refactor/doc work. |

For deeper details, follow the links in the rest of the documentation (e.g., [Solver API](../api/solver.md) or [CLI Reference](../cli-reference.md)).
