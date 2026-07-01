"""Compatibility facade for sequence-evolution triage utilities."""

from __future__ import annotations

from orthoglmm import sequence_triage_core as _core


def __getattr__(name: str):
    return getattr(_core, name)


for _name in dir(_core):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_core, _name)


__all__ = [_name for _name in dir(_core) if not _name.startswith("__")]
