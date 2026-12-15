import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from orthoglmm import provenance
from orthoglmm.provenance import (
    array_sha256,
    build_provenance,
    file_sha256,
    git_state,
    hash_jsonable,
    path_hashes,
    sha256_file,
    tracked_environment,
    write_provenance,
)


def test_sha256_file_returns_none_for_missing_path_or_directory(tmp_path: Path):
    directory = tmp_path / "dir"
    directory.mkdir()

    assert sha256_file(tmp_path / "missing.txt") is None
    assert sha256_file(directory) is None


def test_file_sha256_hashes_required_existing_file(tmp_path: Path):
    path = tmp_path / "input.txt"
    path.write_text("abc\n", encoding="utf-8")

    assert file_sha256(path) == sha256_file(path)


def test_hash_jsonable_is_key_order_stable():
    left = {"b": [2, 1], "a": {"x": 3}}
    right = {"a": {"x": 3}, "b": [2, 1]}

    assert hash_jsonable(left) == hash_jsonable(right)


def test_array_sha256_matches_shape_dtype_and_bytes_formula():
    arr = np.asfortranarray(np.array([[1, 2], [3, 4]], dtype=np.int16))
    expected_arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    expected = hashlib.sha256()
    expected.update(str(expected_arr.shape).encode("utf-8"))
    expected.update(expected_arr.dtype.str.encode("utf-8"))
    expected.update(expected_arr.tobytes())

    assert array_sha256(arr) == expected.hexdigest()


def test_array_sha256_includes_shape_not_only_flat_values():
    assert array_sha256(np.array([[1.0, 2.0]])) != array_sha256(
        np.array([1.0, 2.0])
    )


def test_tracked_environment_filters_requested_keys():
    env = {"PYTHONPATH": "src", "OTHER": "ignored", "SLURM_JOB_ID": "123"}

    assert tracked_environment(env, keys=["SLURM_JOB_ID", "MISSING"]) == {
        "SLURM_JOB_ID": "123"
    }


def test_path_hashes_hashes_existing_paths_and_marks_missing(tmp_path: Path):
    existing = tmp_path / "input.txt"
    existing.write_text("abc\n", encoding="utf-8")
    missing = tmp_path / "missing.txt"

    hashes = path_hashes([existing, missing])

    assert hashes[str(existing)] == sha256_file(existing)
    assert hashes[str(missing)] is None


def test_git_state_writes_dirty_diff_and_warns(tmp_path: Path, monkeypatch, capsys):
    def fake_git(args, repo_root):
        responses = {
            ("status", "--short"): " M orthoglmm/provenance.py",
            ("rev-parse", "HEAD"): "abc123",
            ("branch", "--show-current"): "main",
            ("diff", "--binary"): "diff --git a/file b/file\n",
            ("diff", "--stat"): "1 file changed",
        }
        return responses[tuple(args)]

    monkeypatch.setattr(provenance, "_git", fake_git)
    diff_path = tmp_path / "nested" / "dirty.diff"

    state = git_state(tmp_path, diff_path=diff_path)

    assert state["dirty"] is True
    assert state["dirty_diff_path"] == str(diff_path)
    assert state["dirty_diff_stat"] == "1 file changed"
    assert diff_path.read_text(encoding="utf-8") == "diff --git a/file b/file\n"
    assert "dirty; provenance diff snapshot written" in capsys.readouterr().err


def test_git_state_clean_tree_does_not_write_diff(tmp_path: Path, monkeypatch):
    def fake_git(args, repo_root):
        responses = {
            ("status", "--short"): "",
            ("rev-parse", "HEAD"): "abc123",
            ("branch", "--show-current"): "main",
        }
        return responses[tuple(args)]

    monkeypatch.setattr(provenance, "_git", fake_git)
    diff_path = tmp_path / "dirty.diff"

    state = git_state(tmp_path, diff_path=diff_path)

    assert state["dirty"] is False
    assert "dirty_diff_path" not in state
    assert not diff_path.exists()


def test_git_helper_returns_none_for_subprocess_failures(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, "", "fatal"),
    )
    assert provenance._git(["status", "--short"], tmp_path) is None

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=30)

    monkeypatch.setattr(subprocess, "run", raise_timeout)
    assert provenance._git(["status", "--short"], tmp_path) is None


def test_build_provenance_uses_helpers_for_hashes_and_extra(
    tmp_path: Path, monkeypatch
):
    inp = tmp_path / "input.txt"
    inp.write_text("abc\n", encoding="utf-8")
    out = tmp_path / "output.txt"
    out.write_text("xyz\n", encoding="utf-8")

    monkeypatch.setattr(
        provenance, "git_state", lambda *args, **kwargs: {"dirty": False}
    )
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)

    payload = build_provenance(
        repo_root=tmp_path,
        argv=["tool"],
        inputs=[inp],
        outputs=[out],
        extra={"stage": "unit-test"},
    )

    assert payload["argv"] == ["tool"]
    assert payload["environment"]["SLURM_JOB_ID"] == "456"
    assert payload["inputs"] == {str(inp): sha256_file(inp)}
    assert payload["outputs"] == {str(out): sha256_file(out)}
    assert payload["extra"] == {"stage": "unit-test"}


def test_version_returns_none_for_missing_module():
    assert provenance._version("definitely_missing_orthoglmm_test_module") is None


def test_write_provenance_records_hashes_and_tolerates_git_state(tmp_path: Path):
    inp = tmp_path / "input.txt"
    inp.write_text("abc\n", encoding="utf-8")
    out = tmp_path / "output.txt"
    out.write_text("xyz\n", encoding="utf-8")
    prov = tmp_path / "run_provenance.json"

    write_provenance(
        prov,
        repo_root=Path.cwd(),
        argv=["tool", "--flag"],
        inputs=[inp],
        outputs=[out],
        extra={"stage": "unit-test"},
    )

    payload = json.loads(prov.read_text())
    assert payload["extra"]["stage"] == "unit-test"
    assert payload["inputs"][str(inp)] == sha256_file(inp)
    assert payload["outputs"][str(out)] == sha256_file(out)


def test_git_helper_tolerates_missing_git_and_surfaces_programming_errors(tmp_path, monkeypatch):
    def missing_git(*args, **kwargs):
        raise FileNotFoundError("git")

    def unexpected_error(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(subprocess, "run", missing_git)
    assert provenance._git(["status"], tmp_path) is None
    monkeypatch.setattr(subprocess, "run", unexpected_error)
    with pytest.raises(RuntimeError, match="unexpected"):
        provenance._git(["status"], tmp_path)
