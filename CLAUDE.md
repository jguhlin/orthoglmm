# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Package Management
- **pixi**: Primary environment and dependency manager
  - `pixi install` - Install all dependencies and create environment
  - `pixi shell` - Enter the pixi development shell
  - `pixi run <command>` - Run commands in pixi environment
  - `pixi add <package>` - Add new dependencies

- **uv**: Alternative Python package manager (also available)
  - `uv sync` - Synchronize dependencies
  - `uv run <command>` - Run commands in uv environment

### Code Formatting
- `black .` - Format Python code (available via pixi)
- `black --check .` - Check code formatting without making changes

### Running the Code
- `python main.py` - Run the main example script
- Individual modules can be imported and used as shown in main.py and README.md

## Architecture Overview

OrthoGLMM is a Bayesian phylogenetic GLMM library built on JAX/NumPyro with three main components:

### Core Modules Structure
```
orthoglmm/
├── phylo_relatedness/     # Phylogenetic tree processing and covariance matrices
├── null_model/           # Baseline models with phylogenetic random effects  
└── lmm/                  # Linear mixed models and hypothesis testing
```

### Key Workflow
1. **Phylogenetic Processing** (`phylo_relatedness`):
   - Load Newick format trees with `load_phylogenetic_tree()`
   - Build cophenetic distance matrices with `build_cophenetic_matrix()`
   - Convert to covariances under Brownian Motion with `convert_distances_to_covariances()`
   - Project to positive semi-definite with `project_to_psd()`

2. **Null Model Fitting** (`null_model`):
   - Fit baseline models with `fit_null_model()`
   - Supports logistic, gaussian, and categorical outcomes
   - Uses SVI (default) or NUTS inference
   - Handles phylogenetic random effects via Cholesky decomposition

3. **Hypothesis Testing** (`lmm`):
   - Test orthogroups with `test_one_orthogroup()`
   - Compare against null model for significance testing
   - Supports both continuous and binary traits

### Inference Framework
- **JAX/NumPyro**: All models use JAX for automatic differentiation and NumPyro for probabilistic programming
- **Variational Inference**: SVI with AutoNormal/AutoLowRankMultivariateNormal guides (default, faster)
- **MCMC**: NUTS sampler available as alternative (more accurate, slower)
- **Preprocessing**: Automatic standardization of design matrices and centering of responses

### Data Requirements
- Phylogenetic trees in Newick format
- Response variables (binary for logistic, continuous for gaussian)  
- Optional fixed effect covariates (intercept-only if not provided)
- Orthogroup measurements for testing

### Key Dependencies
- `dendropy`: Phylogenetic tree manipulation
- `jax`/`jaxlib`: Automatic differentiation and GPU acceleration
- `numpyro`: Probabilistic programming framework
- `numpy`: Numerical computing foundation

## Project Structure Notes
- `main.py`: Complete example workflow demonstrating all components
- Jupyter notebooks (*.ipynb): Interactive analysis and exploration
- Data files: Example phylogenetic trees, species data, and covariance matrices
- Uses `pixi.lock` and `uv.lock` for reproducible dependency management