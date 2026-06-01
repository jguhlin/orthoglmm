# Code Map

This page walks through every top-level module/script so you can find the right entry point quickly.

| Path | Purpose |
| --- | --- |
| `orthoglmm/__init__.py` | Package exports for solver-facing APIs. |
| `orthoglmm/solver.py` | Lazy compatibility facade for the modular solver implementation. |
| `orthoglmm/solver_core.py` | Core fixed-covariance PQL/Laplace GLMM fit orchestration. |
| `orthoglmm/solver_elastic.py` | Experimental elastic branch-length GLMM solver and optional elastic kernel import. |
| `orthoglmm/solver_fallback.py` | Non-phylogenetic ridge/GLM fallback and warm-start helpers used by solver guard paths and fast nulls. |
| `orthoglmm/solver_firth.py` | Firth-style fixed-effect refits used to stabilize separation-prone Bernoulli fits. |
| `orthoglmm/solver_pql.py` | PQL likelihood, linear-predictor, Newton-step, and Hessian metric kernels used by solver orchestration. |
| `orthoglmm/solver_robust.py` | Tiered robust GLMM wrapper, covariance-factor cache, and null-permutation helper. |
| `orthoglmm/solver_smoke.py` | Tiny solver smoke-test and padding compatibility helpers. |
| `orthoglmm/solver_types.py` | Shared solver option/result dataclasses and scalar interval helpers. |
| `orthoglmm/solver_utils.py` | Solver-adjacent utilities for design matrices, bridge weights, padding, and effective sample size. |
| `orthoglmm/pipeline.py` | Retired compatibility shim; re-exports selected helpers and raises on legacy CLI execution. |
| `orthoglmm/pipeline_io.py` | Trait/covariate loaders, BUSCO scaling, manifest parsing. |
| `orthoglmm/predictors.py` | Gene-tree presence/copy-number predictors and reconciliation-derived duplication/loss vectors. |
| `orthoglmm/node_scan.py` | Production internal-node scan, scan-adjusted nulls, convergence steps, and sharded fit/apply helpers. |
| `orthoglmm/cli_filter_verify.py` | CLI wrapper for verification step. |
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
| `main.nf` | Nextflow workflow orchestrating the deterministic filter+verify DAG. |
| `nextflow.config`, `local.config` | Profiles and resource settings for Nextflow runs. |
| `tests/` | Pytest suite covering IO, solver, calibrator, verifier, CLI glue. Each file mirrors a subsystem: e.g., `test_nulls_calibrator.py`, `test_pipeline_cli.py`. |
| `analysis/` | Historical notebooks and one-off studies (not part of the shipping pipeline). |
| `runs/` | Gitignored directory where tarball/regression outputs live. |
| `HOW_TO_RUN.md` | Legacy HPC playbook; now a pointer to MkDocs. |
| `README.md` | GitHub landing page with environment summary + CLI table. |
| `TODO.md`, `REFACTOR.md`, `DOCS_TODO.md` | Backlog tracking for refactor/doc work. |

For deeper details, follow the links in the rest of the documentation (e.g., [Solver API](../api/solver.md) or [CLI Reference](../cli-reference.md)).
