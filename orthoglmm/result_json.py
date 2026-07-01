"""Shared helpers for loading per-orthogroup JSON result files."""

from __future__ import annotations

import json
from pathlib import Path


def load_result_json(path: str | Path) -> dict:
    """Load a result JSON file, returning an explicit error record on failure."""

    result_path = Path(path)
    try:
        with result_path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except Exception as exc:
        return {"orthogroup_id": result_path.stem, "error": str(exc)}
