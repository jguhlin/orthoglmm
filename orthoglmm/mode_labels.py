"""Stable labels for solver test modes."""

from __future__ import annotations

import re
from collections.abc import Mapping


DEFAULT_MODE_LABELS = {
    "presence_absence": "presence",
    "copy_number": "copynumber",
}


def mode_label(
    mode: object,
    *,
    aliases: Mapping[str, str] = DEFAULT_MODE_LABELS,
    fallback: str = "mode",
) -> str:
    """Return a stable, filename- and column-safe label for a test mode."""

    mode_str = str(mode)
    if mode_str in aliases:
        return aliases[mode_str]
    label = re.sub(r"[^A-Za-z0-9]+", "_", mode_str.strip().lower()).strip("_")
    return label or fallback
