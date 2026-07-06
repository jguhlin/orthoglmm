"""Pytest configuration for dating tests."""

import os
import tempfile

# Set JAX cache directory before any JAX imports.
os.environ.setdefault(
    "JAX_CACHE_DIR",
    os.path.join(tempfile.gettempdir(), "orthoglmm_jax_cache"),
)

# Try to create the directory
import pathlib

cache_dir = pathlib.Path(os.environ["JAX_CACHE_DIR"])
cache_dir.mkdir(parents=True, exist_ok=True)
