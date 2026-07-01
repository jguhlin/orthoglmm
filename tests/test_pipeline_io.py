import orthoglmm.pipeline_io as pipeline_io


def test_pipeline_io_facade_exports_trait_and_count_helpers():
    expected_exports = {
        "align_count_matrix_dataframe",
        "align_numeric_column",
        "compute_bridge_weights",
        "ensure_finite",
        "load_count_matrix",
        "load_data",
        "load_prep_bundle",
        "matrix_to_predictors",
        "prepare_trait_inputs",
        "validate_prep_bundle",
    }

    assert expected_exports <= set(pipeline_io.__all__)
    for name in expected_exports:
        assert getattr(pipeline_io, name) is not None
