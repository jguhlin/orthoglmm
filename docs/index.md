# OrthoGLMM Documentation

OrthoGLMM is a phylogenetic genome-wide association toolkit focused on orthogroup-level phenotypes. The project now exposes a CLI-first workflow centered on the deterministic production path:

- **Deterministic Laplace / ridge solver ("OrthoGLMM-Laplace")** for fast, reproducible screening of thousands of orthogroups with calibrated Wald statistics.
- **Internal-node and sequence-triage follow-up** for localizing clade effects and routing sequence-evolution candidates to external tools.

This documentation site is organized around the production DAG (prepare → solve → calibrate → verify) plus supporting APIs, validation guidance, and developer notes. All examples assume you created the Pixi environment via `pixi install`.

## Contents at a Glance
- [Getting Started](getting-started.md)
- [Inputs & File Schemas](inputs.md)
- [Deterministic Workflow](workflows/deterministic.md)
- [Bayesian Workflow](workflows/bayesian.md)
- [Nextflow Integration](workflows/nextflow.md)
- [CLI Reference](cli-reference.md)
- [Nulls & Calibration](nulls-and-calibration.md)
- [Calibration QC Standards](calibration-qc-standards.md)
- [Publication Methods Notes](publication-methods.md)
- [Results Viewer Design](results-viewer-design.md)
- [Verification & QC](verification.md)
- [Deprecations](deprecations.md)
- [API Guides](api/solver.md)
- [Performance & Scaling](performance.md)
- [Troubleshooting](troubleshooting.md)
- [Developer Guide](dev/contributing.md)

!!! note "Docs in progress"
    The refactor is still underway. Each page calls out unfinished sections so you know what remains to be documented.
