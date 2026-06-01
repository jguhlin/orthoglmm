# Developer Guide

## Repo layout
- `orthoglmm/` – Python packages (solver, pipeline, nulls, CLIs).
- `scripts/` – Thin CLI wrappers; anything heavy belongs here instead of random notebooks.
- `tests/` – Pytest suite (fast deterministic by default). Mark heavy JAX tests with `pytest.mark.slow` if needed.

## Coding standards
- Use the Pixi env + pinned tooling (`black`, `pytest`).
- Prefer argparse CLIs; expose user-facing commands as Pixi tasks in `pyproject.toml`. Keep `project.scripts` only for package-install contexts.
- Comment only when the intent is non-obvious; keep files ASCII.

## Testing
```bash
pixi run pytest
```
Add focused tests for new helpers (e.g., calibrator tweaks, IO transforms). Keep fixtures light; delete bulky artifacts once consumed.

## Docs workflow
- Build locally: `pixi run docs-serve` (hot reload) or `pixi run docs-build`.
- Edit pages under `docs/`; update `mkdocs.yml` navigation accordingly.
- When adding APIs/CLIs, extend the relevant doc page plus the README summary table.

Future tasks: set up CI job to run `mkdocs build` and publish to GitHub Pages.
