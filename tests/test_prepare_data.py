from __future__ import annotations

import scripts.prepare_data as prepare_data
from orthoglmm.pipeline_io import prepare_trait_inputs


def test_prepare_data_entrypoint_uses_package_input_loader():
    assert prepare_data.prepare_trait_inputs is prepare_trait_inputs
    assert callable(prepare_data.build_parser)
    assert callable(prepare_data.main)
