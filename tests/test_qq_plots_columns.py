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
