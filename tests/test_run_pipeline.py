from __future__ import annotations

import scripts.run_pipeline as run_pipeline


def test_run_pipeline_entrypoint_exposes_cli_contract():
    assert callable(run_pipeline.build_parser)
    assert callable(run_pipeline.main)
    assert callable(run_pipeline.run_one_trait)
