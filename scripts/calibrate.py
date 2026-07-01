"""Executable wrapper for the calibration implementation."""

from __future__ import annotations

from orthoglmm.script_entrypoint import configure_jax_cache, export_script_impl


export_script_impl("orthoglmm_script_impl.calibrate", globals())


def _configure_jax_cache() -> None:
    configure_jax_cache()


if __name__ == "__main__":
    _configure_jax_cache()
    globals()["main"](globals()["build_parser"]().parse_args())
