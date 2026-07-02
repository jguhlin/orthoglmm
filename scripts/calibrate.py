"""Executable wrapper for the calibration implementation."""

from __future__ import annotations

if __package__ in {None, ""}:
    from _bootstrap import add_repo_root

    add_repo_root(__file__)

from orthoglmm.script_entrypoint import configure_jax_cache, export_script_impl


export_script_impl("orthoglmm_script_impl.calibrate", globals())


def _configure_jax_cache() -> None:
    configure_jax_cache()


if __name__ == "__main__":
    args = globals()["build_parser"]().parse_args()
    _configure_jax_cache()
    globals()["main"](args)
