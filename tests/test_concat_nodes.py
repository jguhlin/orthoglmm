import json

import numpy as np
import pandas as pd

from orthoglmm.concat_nodes import (
    _apply_node_isotonic_calibrator,
    _node_isotonic_mapping_from_payload,
    _pooled_node_null_pvalues,
)


def test_pooled_node_null_pvalues_filters_invalid_values():
    recs = [
        {
            "node_canary_null": {
                "pvals": [0, "0.25", 1, -0.1, 1.1, float("nan"), float("inf"), None]
            }
        },
        {"node_canary_null": {"pvals": ["bad", 0.75]}},
        {"node_canary_null": {}},
    ]

    pooled = _pooled_node_null_pvalues(recs)

    np.testing.assert_allclose(pooled, np.array([0.0, 0.25, 1.0, 0.75]))


def test_node_isotonic_mapping_requires_matching_nonempty_axes():
    payload = {"node": {"z": ["0", 1, 2.5], "p": [1, "0.5", 0.1]}}

    assert _node_isotonic_mapping_from_payload(payload) == (
        [0.0, 1.0, 2.5],
        [1.0, 0.5, 0.1],
    )
    assert _node_isotonic_mapping_from_payload({"node": {"z": [1], "p": []}}) is None
    assert (
        _node_isotonic_mapping_from_payload({"node": {"z": [1, 2], "p": [0.5]}})
        is None
    )


def test_apply_node_isotonic_calibrator_adds_pvalues_and_fdr(tmp_path):
    calibrator = tmp_path / "node_calibrator.json"
    calibrator.write_text(
        json.dumps({"node": {"z": [0.0, 1.0, 2.0], "p": [1.0, 0.5, 0.1]}}),
        encoding="utf-8",
    )
    nodes_df = pd.DataFrame(
        {
            "clade_z_beta": [0.0, 1.0, 2.0],
            "clade_effect": [0.0, 1.0, 2.0],
            "clade_ci_low": [-1.0, 0.0, 1.0],
            "clade_ci_high": [1.0, 2.0, 3.0],
        }
    )

    _apply_node_isotonic_calibrator(nodes_df, str(calibrator))

    np.testing.assert_allclose(nodes_df["clade_p_calibrated_iso"], [1.0, 0.5, 0.1])
    np.testing.assert_allclose(nodes_df["iso_fdr_bh"], [1.0, 0.75, 0.3])
