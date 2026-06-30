#!/usr/bin/env python3
"""Executable wrapper for the toolkit-classification implementation."""

from __future__ import annotations

from pathlib import Path


_IMPL = (
    Path(__file__).resolve().parents[1]
    / "orthoglmm_script_impl"
    / "classify_toolkits.py"
)

exec(compile(_IMPL.read_text(encoding="utf-8"), str(_IMPL), "exec"), globals())
