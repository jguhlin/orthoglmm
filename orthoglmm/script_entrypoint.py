"""Helpers for script wrappers that re-export implementation modules."""

from __future__ import annotations

import importlib
import io
import os
import sys
import types
from typing import Any


def export_script_impl(module_name: str, target_globals: dict[str, Any]) -> None:
    """Copy public and private implementation names into a script wrapper.

    Historical wrappers executed implementation files directly, so tests and
    downstream notebooks could monkeypatch helper globals on ``scripts.*``
    modules. Cloning implementation functions keeps that behavior while making
    the wrapper's dependency on the implementation module explicit.
    """

    impl = importlib.import_module(module_name)
    for name in dir(impl):
        if name.startswith("__") and name.endswith("__"):
            continue
        target_globals[name] = _script_bound_value(
            getattr(impl, name), impl.__name__, target_globals
        )


def _script_bound_value(value: Any, impl_name: str, target_globals: dict[str, Any]) -> Any:
    if not isinstance(value, types.FunctionType) or value.__module__ != impl_name:
        return value
    cloned = types.FunctionType(
        value.__code__,
        target_globals,
        name=value.__name__,
        argdefs=value.__defaults__,
        closure=value.__closure__,
    )
    cloned.__kwdefaults__ = value.__kwdefaults__
    cloned.__annotations__ = dict(value.__annotations__)
    cloned.__dict__.update(value.__dict__)
    cloned.__doc__ = value.__doc__
    cloned.__module__ = target_globals["__name__"]
    return cloned


def configure_jax_cache() -> str:
    """Enable the persistent JAX compilation cache used by solver scripts."""

    import jax

    jax_cache = os.path.expanduser("~/.jax_cache")
    os.makedirs(jax_cache, exist_ok=True)
    for option, value in (
        ("jax_compilation_cache_dir", jax_cache),
        ("jax_persistent_cache_min_entry_size_bytes", 0),
        ("jax_persistent_cache_min_compile_time_secs", 1),
    ):
        jax.config.update(option, value)
    return jax_cache


def configure_line_buffered_stdout() -> None:
    """Use line-buffered stdout for long-running WekaFS solver jobs."""

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, line_buffering=True)
