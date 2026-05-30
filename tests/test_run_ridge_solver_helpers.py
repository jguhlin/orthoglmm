from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_ridge_solver import (
    _find_resume_checkpoint,
    _resolve_checkpoint_path,
    _use_pc_fallback,
    load_prep_bundle,
    validate_prep_bundle,
    write_checkpoint,
)


def _write_prep(path: Path, **overrides) -> None:
    payload = {
        "species_list": np.array(["A", "B", "C"], dtype=str),
        "phylo_cov": np.eye(3, dtype=float),
        "phenotype": np.array([1.0, 0.0, 1.0], dtype=float),
        "busco": np.array([], dtype=float),
        "covariates": np.empty((3, 0), dtype=float),
        "pc_covariates": np.empty((3, 0), dtype=float),
        "bridge_weights": np.ones(3, dtype=float),
        "n_eff": np.array([2.5], dtype=float),
    }
    payload.update(overrides)
    np.savez(path, **payload)


def test_load_and_validate_prep_bundle_normalizes_empty_optional_arrays(tmp_path: Path):
    prep_path = tmp_path / "prep.npz"
    _write_prep(prep_path)

    prep = load_prep_bundle(prep_path)
    validate_prep_bundle(prep)

    assert prep["species_list"] == ["A", "B", "C"]
    assert prep["busco"] is None
    assert prep["covariates"] is None
    assert prep["pc_covariates"] is None
    assert prep["n_eff"] == 2.5


def test_validate_prep_bundle_reports_alignment_errors(tmp_path: Path):
    prep_path = tmp_path / "bad_prep.npz"
    _write_prep(prep_path, phylo_cov=np.eye(2), n_eff=np.array(4.0))
    prep = load_prep_bundle(prep_path)

    with pytest.raises(ValueError, match="Mismatch between phylo_cov shape"):
        validate_prep_bundle(prep)

    prep["phylo_cov"] = np.eye(3)
    prep["phenotype"] = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="Mismatch between phenotype length"):
        validate_prep_bundle(prep)

    with pytest.raises(ValueError, match="missing required keys"):
        validate_prep_bundle({"species_list": ["A"]})


def test_pc_fallback_requires_pcs_and_low_neff():
    prep = {"pc_covariates": np.ones((3, 2)), "n_eff": 4.0}
    assert _use_pc_fallback(prep, neff_threshold=5.0)
    assert not _use_pc_fallback(prep, neff_threshold=3.0)
    assert not _use_pc_fallback({"pc_covariates": None, "n_eff": 1.0}, 5.0)
    assert not _use_pc_fallback({"pc_covariates": np.empty((3, 0)), "n_eff": 1.0}, 5.0)


def test_checkpoint_path_resolution_and_legacy_resume(tmp_path: Path, capsys):
    args = Namespace(out_csv=str(tmp_path / "stats.csv"), checkpoint_path=None)
    preferred = _resolve_checkpoint_path(args)
    assert preferred == tmp_path / "checkpoints" / "stats.checkpoint.csv"

    explicit = Namespace(
        out_csv=str(tmp_path / "stats.csv"),
        checkpoint_path=str(tmp_path / "custom.csv"),
    )
    assert _resolve_checkpoint_path(explicit) == tmp_path / "custom.csv"

    legacy = tmp_path / "stats.checkpoint.csv"
    legacy.write_text("orthogroup_id,test_mode\nOG1,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == legacy
    assert "legacy sibling checkpoint" in capsys.readouterr().err

    preferred.parent.mkdir()
    preferred.write_text("orthogroup_id,test_mode\nOG2,copy_number\n")
    assert _find_resume_checkpoint(args, preferred) == preferred


def test_write_checkpoint_replaces_atomically_and_cleans_temp(tmp_path: Path):
    checkpoint = tmp_path / "nested" / "solver.checkpoint.csv"
    write_checkpoint(
        [
            {"orthogroup_id": "OG1", "test_mode": "presence_absence", "z_score": 1.2},
            {"orthogroup_id": "OG1", "test_mode": "copy_number", "z_score": -0.4},
        ],
        checkpoint,
    )
    first = pd.read_csv(checkpoint)
    assert first["test_mode"].tolist() == ["presence_absence", "copy_number"]

    write_checkpoint(
        [{"orthogroup_id": "OG2", "test_mode": "copy_number", "z_score": 0.0}],
        checkpoint,
    )
    second = pd.read_csv(checkpoint)
    assert second["orthogroup_id"].tolist() == ["OG2"]
    assert not list(checkpoint.parent.glob(".*.tmp-*"))
