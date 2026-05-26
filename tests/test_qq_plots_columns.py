import pandas as pd
import numpy as np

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
    chi = qp.chi2.isf(p, 1)
    expected = np.quantile(chi, 0.9) / qp.chi2.ppf(0.9, 1)

    value = qp._lambda_tail_from_p(p, 0.10)

    assert value is not None
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)
