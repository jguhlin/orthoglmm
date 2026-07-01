from __future__ import annotations

import pytest

from orthoglmm.solver_cli import build_parser


def test_solver_parser_requires_one_feature_source():
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["--prep-npz", "prep.npz"])


def test_solver_parser_accepts_matrix_scan_defaults():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--feature-matrix",
            "features.tsv",
        ]
    )

    assert args.feature_matrix == "features.tsv"
    assert args.solver_backend == "auto"
    assert args.max_pql_dim == 512
    assert args.include_hogs is True
    assert args.out_csv == "genome_wide_stats.csv"
    assert args.out_format == "csv"
    assert args.out_meta == "solver_meta.json"


def test_solver_parser_supports_reverse_score_backend_and_feature_toggles():
    parser = build_parser()

    args = parser.parse_args(
        [
            "--prep-npz",
            "prep.npz",
            "--orthofinder-results",
            "Results_Jan01",
            "--solver-backend",
            "reverse_score",
            "--no-include-hogs",
            "--screen-batch-size",
            "50",
        ]
    )

    assert args.orthofinder_results == "Results_Jan01"
    assert args.solver_backend == "reverse_score"
    assert args.include_hogs is False
    assert args.screen_batch_size == 50
