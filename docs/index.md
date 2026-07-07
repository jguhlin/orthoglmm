# OrthoGLMM Documentation

OrthoGLMM is a phylogenetic genome-wide association toolkit focused on orthogroup-level phenotypes. The project now exposes a CLI-first workflow centered on the deterministic production path:

- **Deterministic solver** for fast, reproducible screening of thousands of orthogroups with calibrated Wald statistics.
- **Internal-node and sequence-triage follow-up** for localizing clade effects and routing sequence-evolution candidates to external tools.

This documentation site is organized around the production DAG (prepare → solve → calibrate → verify) plus supporting APIs, validation guidance, and developer notes. The preferred install is the repository Pixi environment via `pixi install`; the PyPI package is also available for package-style use, including `pixi add --pypi orthoglmm==0.1.0` in a separate Pixi workspace.

## Contents at a Glance
- [Getting Started](getting-started.md)
- [V1 Quickstart](v1-quickstart.md)
- [Production Guide](production-guide.md)
- [Tutorials](tutorials/index.md)
  - [Run Locally](tutorials/run-local.md)
  - [Run On SLURM](tutorials/slurm.md)
  - [Run With Nextflow](tutorials/nextflow.md)
  - [Interpret Outputs](tutorials/outputs.md)
- [Recommended Research Workflow](research-workflow.md)
- [Mathematical Methods](mathematical-methods.md)
- [Inputs & File Schemas](inputs.md)
- [Deterministic Workflow](workflows/deterministic.md)
- [Bayesian Workflow](workflows/bayesian.md)
- [Nextflow Integration](workflows/nextflow.md)
- [CLI Reference](cli-reference.md)
- [Nulls & Calibration](nulls-and-calibration.md)
- [Calibration QC Standards](calibration-qc-standards.md)
- [Pfam Annotation Overlay](pfam.md)
- [Similarity-Derived Meta-Families](meta-families.md)
- [Comparator Positioning](comparator-positioning.md)
- [Publication Methods Notes](publication-methods.md)
- [Verification & QC](verification.md)
- [Deprecations](deprecations.md)
- [API Guides](api/solver.md)
- [Performance & Scaling](performance.md)
- [Troubleshooting](troubleshooting.md)
- [Developer Guide](dev/contributing.md)

!!! note "Production path"
    The supported production path is the deterministic workflow. Legacy Bayesian/SVI surfaces are documented only for migration context.
