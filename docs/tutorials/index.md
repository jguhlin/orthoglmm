# Tutorials

These tutorials show the practical production paths for OrthoGLMM:

- [Run A Local Analysis](run-local.md): one command, TOML configs, and the
  expected output directory.
- [Run On SLURM](slurm.md): prepare once, shard observed scans, shard
  solver-null calibration, merge, apply, and audit scheduler resources.
- [Run With Nextflow](nextflow.md): wrap the same CLI primitives in processes
  and use Nextflow trace/timeline reporting.
- [Interpret Outputs](outputs.md): read result tables, summaries,
  calibration diagnostics, runtime/RAM fields, and follow-up artifacts.

The supported production path is:

```text
prepare -> observed scan -> solver-rerun nulls -> apply calibration -> summarize
```

Use `pixi run ...` for commands in a checkout. In an installed package, use the
console scripts directly where available, for example `orthoglmm`,
`orthoglmm-solver`, and `orthoglmm-tools`.

Run the tiny bundled workflow check before a real analysis:

```bash
pixi run smoke-v1
```
