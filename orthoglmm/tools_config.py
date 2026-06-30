"""Shared configuration-file helpers for OrthoGLMM CLI wrappers."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path


def flatten_config(data: dict, *, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in data.items():
        key_s = str(key).replace("-", "_")
        if isinstance(value, dict):
            flat.update(flatten_config(value, prefix=f"{prefix}{key_s}."))
        else:
            flat[key_s] = value
    return flat


def load_config_file(path: str | Path) -> dict[str, object]:
    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    suffix = config_path.suffix.lower()
    if suffix == ".toml":
        data = tomllib.loads(text)
    elif suffix in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text)
    elif suffix == ".json":
        data = json.loads(text)
    else:
        raise SystemExit(
            f"Unsupported config extension for {config_path}; use .toml, .yaml, .yml, or .json."
        )
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SystemExit(f"Config file must contain a mapping: {config_path}")
    return flatten_config(data)
