"""Lightweight run provenance helpers for production CLIs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from collections.abc import Mapping
from typing import Iterable

import numpy as np


DEFAULT_ENV_KEYS = (
    "PYTHONPATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURMD_NODENAME",
    "HOSTNAME",
)


def file_sha256(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    return file_sha256(p)


def hash_jsonable(payload: object) -> str:
    data = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def array_sha256(values: object) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.dtype.str.encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def path_hashes(paths: Iterable[str | Path]) -> dict[str, str | None]:
    return {str(Path(p)): sha256_file(p) for p in paths if p}


def tracked_environment(
    env: Mapping[str, str] | None = None,
    *,
    keys: Iterable[str] = DEFAULT_ENV_KEYS,
) -> dict[str, str]:
    source = os.environ if env is None else env
    return {key: source[key] for key in keys if key in source}


def _git(args: list[str], repo_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_state(
    repo_root: str | Path, *, diff_path: str | Path | None = None
) -> dict[str, object]:
    root = Path(repo_root)
    status = _git(["status", "--short"], root)
    dirty = bool(status)
    state: dict[str, object] = {
        "repo_root": str(root),
        "head": _git(["rev-parse", "HEAD"], root),
        "branch": _git(["branch", "--show-current"], root),
        "status_short": status,
        "dirty": dirty,
    }
    if dirty and diff_path is not None:
        diff = _git(["diff", "--binary"], root)
        diff_stat = _git(["diff", "--stat"], root)
        p = Path(diff_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(diff or "", encoding="utf-8")
        state["dirty_diff_path"] = str(p)
        state["dirty_diff_stat"] = diff_stat
        print(
            f"WARNING: source tree is dirty; provenance diff snapshot written to {p}",
            file=sys.stderr,
        )
    return state


def _version(module_name: str) -> str | None:
    try:
        mod = __import__(module_name)
        return str(getattr(mod, "__version__", None))
    except Exception:
        return None


def build_provenance(
    *,
    repo_root: str | Path,
    argv: list[str] | None,
    inputs: Iterable[str | Path] = (),
    outputs: Iterable[str | Path] = (),
    extra: dict[str, object] | None = None,
    diff_path: str | Path | None = None,
) -> dict[str, object]:
    return {
        "timestamp_unix": time.time(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cwd": os.getcwd(),
        "argv": list(argv if argv is not None else sys.argv),
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "packages": {
            "numpy": _version("numpy"),
            "pandas": _version("pandas"),
            "jax": _version("jax"),
            "scipy": _version("scipy"),
        },
        "environment": tracked_environment(),
        "git": git_state(repo_root, diff_path=diff_path),
        "inputs": path_hashes(inputs),
        "outputs": path_hashes(outputs),
        "extra": extra or {},
    }


def write_provenance(
    path: str | Path,
    *,
    repo_root: str | Path,
    argv: list[str] | None,
    inputs: Iterable[str | Path] = (),
    outputs: Iterable[str | Path] = (),
    extra: dict[str, object] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    diff_path = out.with_suffix(".dirty.diff")
    payload = build_provenance(
        repo_root=repo_root,
        argv=argv,
        inputs=inputs,
        outputs=outputs,
        extra=extra,
        diff_path=diff_path,
    )
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return out
