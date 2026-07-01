import pandas as pd
import numpy as np
import json
import builtins
import pytest
from scipy import stats

from orthoglmm import qq_plots as qp


def test_qq_plots_accepts_solver_column_names(tmp_path):
    # Simulate deterministic solver output
    df = pd.DataFrame(
        {
            "orthogroup_id": ["OG1", "OG2"],
            "test_mode": ["presence_absence", "copy_number"],
            "p_val_calibrated": [0.5, 0.8],
            "p_val_empirical": [0.6, 0.7],
        }
    )
    summary = tmp_path / "summary.csv"
    df.to_csv(summary, index=False)

    out = tmp_path / "qq"
    qp.main(argv=["--summary_csv", str(summary), "--outdir", str(out)])

    # Should produce calibrated QQ plots for both modes
    assert (out / "qq_presence_iso.png").exists()
    assert (out / "qq_copynumber_iso.png").exists()


def test_qq_plots_discovers_dynamic_solver_modes(tmp_path):
    df = pd.DataFrame(
        {
            "orthogroup_id": ["D1", "D2", "X1"],
            "test_mode": [
                "duplication_presence",
                "duplication_count",
                "xenolog_count",
            ],
            "p_val_calibrated": [0.5, 0.8, 0.2],
        }
    )
    summary = tmp_path / "summary.csv"
    df.to_csv(summary, index=False)

    out = tmp_path / "qq"
    qp.main(argv=["--summary_csv", str(summary), "--outdir", str(out)])

    assert (out / "qq_duplication_presence_iso.png").exists()
    assert (out / "qq_duplication_count_iso.png").exists()
    assert (out / "qq_xenolog_count_iso.png").exists()


def test_lambda_gc_computes_and_handles_nan():
    p = np.array([0.5, 0.6, 0.9])
    lam = qp._lambda_gc_from_p(p)
    assert lam is not None and np.isfinite(lam)


def test_lambda_gc_accepts_exact_one_as_zero_chi_square():
    lam = qp._lambda_gc_from_p(np.array([1.0]))

    assert lam == 0.0


def test_qq_qc_suffix_includes_tail_lambda_and_ks_d():
    p = np.array([0.01, 0.05, 0.2, 0.5, 0.9])
    suffix = qp._qc_suffix_from_p(p)

    assert "lambdaGC=" in suffix
    assert "lambda90=" in suffix
    assert "KS D=" in suffix


def test_lambda90_uses_90th_percentile_not_top_decile_median():
    p = np.array([0.001, 0.01, 0.05, 0.2, 0.5, 0.9], dtype=float)
    chi = stats.chi2.isf(p, 1)
    expected = np.quantile(chi, 0.9) / stats.chi2.ppf(0.9, 1)

    value = qp._lambda_tail_from_p(p, 0.10)

    assert value is not None
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)


def test_summary_test_mapping_accepts_legacy_and_solver_columns():
    test_col, mapping = qp._summary_test_mapping(
        pd.DataFrame({"test": ["gene_presence_enrichment"]})
    )
    assert test_col == "test"
    assert mapping["gene_presence_enrichment"] == "presence"

    test_col, mapping = qp._summary_test_mapping(
        pd.DataFrame({"test_mode": ["copy_number", "duplication_count"]})
    )
    assert test_col == "test_mode"
    assert mapping["copy_number"] == "copynumber"
    assert mapping["duplication_count"] == "duplication_count"

    with pytest.raises(KeyError, match="test_mode"):
        qp._summary_test_mapping(pd.DataFrame({"p": [0.1]}))


def test_node_and_null_suite_branches_write_expected_outputs(tmp_path):
    summary = tmp_path / "summary.csv"
    pd.DataFrame(
        {
            "test": ["gene_presence_enrichment", "gene_copynumber_enrichment"],
            "bayes_p": [0.2, 0.3],
            "p_empirical": [0.25, 0.35],
            "p_calibrated_iso": [0.22, 0.32],
        }
    ).to_csv(summary, index=False)
    nodes = tmp_path / "nodes.csv"
    pd.DataFrame(
        {
            "clade_bayes_p": [0.1, np.nan],
            "clade_p_empirical": [0.2, 0.4],
            "clade_p_calibrated_iso": [0.15, 0.45],
        }
    ).to_csv(nodes, index=False)
    null_dir = tmp_path / "nulls"
    null_dir.mkdir()
    (null_dir / "NULL_good.json").write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": "2.0"}})
    )
    (null_dir / "NULL_bad.json").write_text("{not json")
    (null_dir / "NULL_non_numeric.json").write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": "not-a-number"}})
    )
    calibrator = tmp_path / "calibrator.json"
    calibrator.write_text(json.dumps({"presence": {"z": [0.0, 1.0], "p": [0.8, 0.2]}}))

    out = tmp_path / "qq"
    with pytest.warns(RuntimeWarning) as seen:
        qp.main(
            [
                "--summary_csv",
                str(summary),
                "--nodes_csv",
                str(nodes),
                "--null-dir",
                str(null_dir),
                "--null-calibrator",
                str(calibrator),
                "--outdir",
                str(out),
            ]
        )
    warning_text = "\n".join(str(w.message) for w in seen)
    assert "Skipping unreadable null JSON" in warning_text
    assert "Skipping non-numeric null z-score" in warning_text

    expected = {
        "qq_presence_bayes.png",
        "qq_presence_emp.png",
        "qq_presence_iso.png",
        "qq_copynumber_bayes.png",
        "qq_copynumber_emp.png",
        "qq_copynumber_iso.png",
        "qq_nodes_bayes.png",
        "qq_nodes_emp.png",
        "qq_nodes_iso.png",
        "qq_null_presence_raw.png",
        "qq_null_presence_iso.png",
    }
    assert expected.issubset({p.name for p in out.glob("qq_*.png")})


def test_null_helpers_and_calibrator_warning_path(tmp_path):
    null_dir = tmp_path / "nulls"
    null_dir.mkdir()
    (null_dir / "NULL_a.json").write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": 1.5}})
    )
    (null_dir / "NULL_b.json").write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": None}})
    )
    assert qp._load_null_z_scores(null_dir) == [1.5]
    (null_dir / "NULL_bad.json").write_text("{not json")
    (null_dir / "NULL_bad_z.json").write_text(
        json.dumps({"gene_presence_enrichment": {"stat_z_beta": "bad"}})
    )
    with pytest.warns(RuntimeWarning) as seen:
        assert qp._load_null_z_scores(null_dir) == [1.5]
    warning_text = "\n".join(str(w.message) for w in seen)
    assert "Skipping unreadable null JSON" in warning_text
    assert "Skipping non-numeric null z-score" in warning_text
    assert np.isnan(qp._eval_stepwise_iso(1.0, [], []))
    assert qp._eval_stepwise_iso(0.5, [0.0, 1.5], [0.9, 0.1]) == 0.9
    assert qp._eval_stepwise_iso(2.0, [0.0, 1.5], [0.9, 0.1]) == 0.1

    bad_calibrator = tmp_path / "bad_calibrator.json"
    bad_calibrator.write_text("{not json")
    with pytest.warns(RuntimeWarning) as seen:
        qp._plot_null_suite(str(null_dir), str(bad_calibrator), tmp_path / "out")
    warning_text = "\n".join(str(w.message) for w in seen)
    assert "Could not generate calibrated null QQ" in warning_text


def test_save_plot_falls_back_to_csv_when_matplotlib_fails(tmp_path, monkeypatch):
    real_import = builtins.__import__

    def fail_matplotlib_pyplot(name, *args, **kwargs):
        if name == "matplotlib.pyplot":
            raise RuntimeError("matplotlib unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_matplotlib_pyplot)

    with pytest.warns(RuntimeWarning, match="wrote fallback CSV"):
        qp._save_plot(
            np.array([0.5, 1.0]),
            np.array([0.6, 1.2]),
            "fallback",
            tmp_path / "qq_fallback.png",
        )

    fallback = tmp_path / "qq_fallback.csv"
    assert fallback.exists()
    assert pd.read_csv(fallback).to_dict(orient="list") == {
        "expected_neglog10p": [0.5, 1.0],
        "observed_neglog10p": [0.6, 1.2],
    }
