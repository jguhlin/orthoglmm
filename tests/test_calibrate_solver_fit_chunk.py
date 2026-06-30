from __future__ import annotations

from argparse import Namespace
import json

import numpy as np
import pandas as pd

from orthoglmm.calibrate_solver_fit_chunk import write_solver_null_fit_chunk


def _args(**overrides):
    values = {
        "add_pval_fields": False,
        "bridge_r2_disable": 0.9,
        "bridge_scale": 1.0,
        "firth_max_iter": 25,
        "firth_policy": "always",
        "firth_tol": 1e-5,
        "max_pql_dim": 512,
        "neff_threshold": 10.0,
        "pql_iterations": 3,
        "rho_blend": 0.2,
        "ridge_lambda": 0.1,
        "solver_backend": "auto",
        "solver_maxiter": 1000,
        "solver_null_dedup": True,
    }
    values.update(overrides)
    return Namespace(**values)


def _prep():
    return {
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "covariates": None,
        "pc_covariates": None,
        "busco": None,
    }


def _state(args):
    return {
        "settings_hash": "hash1",
        "compatibility_hash": "compat1",
        "settings_payload": {"a": 1},
        "compatibility_payload": {"a": 1},
        "pad_length": 3,
        "args": args,
    }


def _tasks():
    base = {
        "mode": "presence_absence",
        "bin_id": "global",
        "family": "bernoulli",
        "null_pheno": np.array([1.0, 0.0, 1.0]),
    }
    return [
        (
            0,
            {
                **base,
                "og_id": "OG1",
                "perm_index": 0,
                "response": np.array([1.0, 0.0, 1.0]),
            },
        ),
        (
            1,
            {
                **base,
                "og_id": "OG2",
                "perm_index": 0,
                "response": np.array([1.0, 0.0, 1.0]),
            },
        ),
    ]


def test_write_solver_null_fit_chunk_deduplicates_and_writes_metadata(tmp_path):
    args = _args()
    calls = []

    def solve_z(_prep, _args, _state, response, _family, _null_pheno):
        calls.append(tuple(np.asarray(response, float)))
        return 2.5

    output = tmp_path / "chunk.csv"
    write_solver_null_fit_chunk(
        prep=_prep(),
        args=args,
        state=_state(args),
        total_task_count=2,
        n_chunks=1,
        chunk_index=0,
        output=output,
        selected_tasks=_tasks(),
        solve_z_for_fit=solve_z,
        solver_result_for_mode=lambda **_kwargs: {},
        memory_status=lambda: "mem=ok",
    )

    rows = pd.read_csv(output)
    assert len(calls) == 1
    assert rows["z"].tolist() == [2.5, 2.5]
    assert rows["signature_member_count"].tolist() == [2, 2]

    metadata = json.loads(output.with_suffix(output.suffix + ".json").read_text())
    assert metadata["dedup_enabled"] is True
    assert metadata["unique_signatures"] == 1
    assert metadata["expanded_rows"] == 2
    assert metadata["finite_by_mode"] == {"presence_absence": 2}


def test_write_solver_null_fit_chunk_records_nonfinite_and_errors(tmp_path):
    args = _args(solver_null_dedup=False)

    def solve_z(_prep, _args, _state, _response, _family, _null_pheno):
        raise RuntimeError("synthetic")

    output = tmp_path / "chunk.csv"
    write_solver_null_fit_chunk(
        prep=_prep(),
        args=args,
        state=_state(args),
        total_task_count=2,
        n_chunks=1,
        chunk_index=0,
        output=output,
        selected_tasks=_tasks(),
        solve_z_for_fit=solve_z,
        solver_result_for_mode=lambda **_kwargs: {},
        memory_status=lambda: "mem=ok",
    )

    assert pd.read_csv(output).empty
    metadata = json.loads(output.with_suffix(output.suffix + ".json").read_text())
    assert metadata["dedup_enabled"] is False
    assert metadata["finite_z"] == 0
    assert metadata["nonfinite_by_mode"] == {"presence_absence": 2}
    assert metadata["error_by_mode"] == {"presence_absence": 2}
