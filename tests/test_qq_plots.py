import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import orthoglmm.qq_plots as qq


def test_qq_data_filters_invalid_values_and_sorts():
    expected, observed = qq._qq_data(np.array([0.5, np.nan, 0.01, 0.0, -1.0, 1.2, 1.0]))

    np.testing.assert_allclose(expected, -np.log10([1 / 6, 3 / 6, 5 / 6]))
    np.testing.assert_allclose(observed, -np.log10([0.01, 0.5, 1.0]))
    empty_expected, empty_observed = qq._qq_data(np.array([np.nan, 0.0, 2.0]))
    assert empty_expected.size == 0
    assert empty_observed.size == 0


def test_summary_mapping_discovers_dynamic_solver_modes():
    df = pd.DataFrame(
        {
            "test_mode": [
                "copy_number",
                "xenolog_presence",
                "presence_absence",
                "custom mode!",
            ]
        }
    )

    test_col, mapping = qq._summary_test_mapping(df)
    groups = qq._summary_mode_groups(mapping)

    assert test_col == "test_mode"
    assert mapping["presence_absence"] == "presence"
    assert mapping["copy_number"] == "copynumber"
    assert mapping["xenolog_presence"] == "xenolog_presence"
    assert mapping["custom mode!"] == "custom_mode"
    assert groups[:2] == [
        ("presence", ["presence_absence"]),
        ("copynumber", ["copy_number"]),
    ]

    with pytest.raises(KeyError, match="summary_csv"):
        qq._summary_test_mapping(pd.DataFrame({"p_value": [0.5]}))


def test_plot_pvalue_column_uses_first_available_column_and_non_null_gate(
    tmp_path: Path, monkeypatch
):
    calls = []

    def fake_save_plot(x, y, title, outfile):
        calls.append((x, y, title, outfile))

    monkeypatch.setattr(qq, "_save_plot", fake_save_plot)
    df = pd.DataFrame(
        {
            "p_empirical": [np.nan, np.nan],
            "p_calibrated": [0.5, 0.1],
        }
    )

    qq._plot_pvalue_column(
        df,
        spec=qq.PValuePlotSpec(
            columns=("missing", "p_empirical"),
            title="empty",
            outfile=tmp_path / "empty.png",
        ),
    )
    assert calls == []

    qq._plot_pvalue_column(
        df,
        spec=qq.PValuePlotSpec(
            columns=("missing", "p_empirical"),
            title="empirical",
            outfile=tmp_path / "empirical.png",
            require_non_null=False,
        ),
    )
    assert len(calls) == 1
    assert calls[0][3] == tmp_path / "empirical.png"

    qq._plot_pvalue_column(
        df,
        spec=qq.PValuePlotSpec(
            columns=("p_calibrated",),
            title="calibrated",
            outfile=tmp_path / "calibrated.png",
        ),
    )
    assert len(calls) == 2
    assert "lambdaGC=" in calls[1][2]


def test_null_json_loading_warns_and_calibrator_is_stepwise(tmp_path: Path):
    valid = tmp_path / "NULL_valid.json"
    valid.write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": 2.5}}),
        encoding="utf-8",
    )
    invalid = tmp_path / "NULL_invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    nonnumeric = tmp_path / "NULL_nonnumeric.json"
    nonnumeric.write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": "bad"}}),
        encoding="utf-8",
    )

    with pytest.warns(RuntimeWarning, match="Skipping"):
        assert qq._load_null_z_scores(tmp_path) == [2.5]

    calibrator = tmp_path / "calibrator.json"
    calibrator.write_text(
        json.dumps({"presence": {"z": [0.0, 1.0, 3.0], "p": [1.0, 0.2, 0.01]}}),
        encoding="utf-8",
    )

    np.testing.assert_allclose(
        qq._calibrated_null_presence_pvalues(
            np.array([-1.0, 0.5, 2.0, 3.5]), calibrator
        ),
        [1.0, 1.0, 0.2, 0.01],
    )


def test_presence_calibrator_load_is_cached(tmp_path: Path):
    calibrator = tmp_path / "calibrator.json"
    calibrator.write_text(
        json.dumps({"presence": {"z": [0.0, 1.0], "p": [1.0, 0.5]}}),
        encoding="utf-8",
    )
    qq._load_presence_calibrator_cached.cache_clear()

    first = qq._load_presence_calibrator(calibrator)
    calibrator.write_text(
        json.dumps({"presence": {"z": [0.0, 2.0], "p": [1.0, 0.1]}}),
        encoding="utf-8",
    )
    second = qq._load_presence_calibrator(calibrator)

    assert second == first
