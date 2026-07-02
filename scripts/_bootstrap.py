"""Helpers for direct execution of script compatibility wrappers."""

from __future__ import annotations

import sys
from pathlib import Path


def add_repo_root(script_file: str) -> None:
    repo_root = str(Path(script_file).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
