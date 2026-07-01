import pytest

from orthoglmm import pipeline


def test_retired_pipeline_entrypoints_raise_with_migration_guidance():
    message = pipeline.retirement_message()

    assert "legacy Bayesian/SVI orthoglmm.pipeline workflow has been retired" in message
    assert "scripts/prepare_data.py" in message
    assert "orthoglmm-filter-verify" in message

    with pytest.raises(RuntimeError, match="retired"):
        pipeline.build_parser()
    with pytest.raises(RuntimeError, match="retired"):
        pipeline.run_pipeline(object())
    with pytest.raises(SystemExit) as exc:
        pipeline.main(["ignored"])
    assert str(exc.value) == message


def test_pipeline_retains_compatibility_reexports():
    assert pipeline.matrix_to_predictors is not None
    assert pipeline.load_count_matrix is not None
    assert pipeline.validate_prep_bundle is not None
    assert pipeline.generate_predictors_from_tree is not None
    assert "run_pipeline" in pipeline.__all__
