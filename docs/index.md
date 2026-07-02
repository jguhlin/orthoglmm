# OrthoGLMM Documentation

OrthoGLMM is a phylogenetic genome-wide association toolkit focused on orthogroup-level phenotypes. The project now exposes a CLI-first workflow centered on the deterministic production path:

- **Deterministic solver** for fast, reproducible screening of thousands of orthogroups with calibrated Wald statistics.
- **Internal-node and sequence-triage follow-up** for localizing clade effects and routing sequence-evolution candidates to external tools.

This documentation site is organized around the production DAG (prepare → solve → calibrate → verify) plus supporting APIs, validation guidance, and developer notes. All examples assume you created the Pixi environment via `pixi install`.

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
- [Bacteria V1 Runbook](bacteria-v1-runbook.md)
- [Release Validation Notes](release-validation.md)
- [Publication Methods Notes](publication-methods.md)
- [Results Viewer Design](results-viewer-design.md)
- [Verification & QC](verification.md)
- [Deprecations](deprecations.md)
- [API Guides](api/solver.md)
- [Performance & Scaling](performance.md)
- [Troubleshooting](troubleshooting.md)
- [Developer Guide](dev/contributing.md)

!!! note "Production path"
    The supported production path is the deterministic workflow. Legacy Bayesian/SVI surfaces are documented only for migration context.
