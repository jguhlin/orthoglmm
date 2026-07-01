import argparse
import glob
import os
import warnings
from pathlib import Path

import pandas as pd

from orthoglmm.concat_inference import (
    _CHI2_MEDIAN_1DF,
    _finite_numeric_array,
    add_inference_stats,
    lambda_gc,
)
from orthoglmm.concat_main import (
    _add_main_empirical_pvalues,
    _add_main_gate_and_priority,
    _apply_main_isotonic_calibrator,
    _canary_pvalue_map,
    _fill_main_iso_for_test,
    _iso_eval,
    _iso_eval_main,
    _load_main_calibrator_maps,
    _main_iso_z_column,
    _process_main_df,
    _refresh_main_iso_fdr,
)
from orthoglmm.concat_nodes import (
    _append_node_lambda,
    _process_nodes_df,
)
from orthoglmm.concat_rows import (
    LEGACY_PREFIX_MAP,
    MAIN_TEST_CONFIGS,
    _summarize_records,
    summarize_main_tests,
    summarize_main_tests_deterministic,
    summarize_node_tests,
)
from orthoglmm.result_json import load_result_json

__all__ = [
    "_CHI2_MEDIAN_1DF",
    "_add_main_empirical_pvalues",
    "_add_main_gate_and_priority",
    "_apply_main_isotonic_calibrator",
    "_canary_pvalue_map",
    "_fill_main_iso_for_test",
    "_finite_numeric_array",
    "_iso_eval",
    "_iso_eval_main",
    "_load_main_calibrator_maps",
    "_main_iso_z_column",
    "_refresh_main_iso_fdr",
    "LEGACY_PREFIX_MAP",
    "MAIN_TEST_CONFIGS",
    "add_inference_stats",
    "build_parser",
    "lambda_gc",
    "load_json",
    "main",
    "summarize_main_tests",
    "summarize_main_tests_deterministic",
    "summarize_node_tests",
]


def load_json(path: Path):
    return load_result_json(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Concatenate orthoglmm JSON results into tidy CSVs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--results_glob", default="OG*.json", help="Glob to JSON results to include"
    )
    p.add_argument(
        "--summary_csv",
        default="summary_main_tests.csv",
        help="Output CSV for main tests",
    )
    p.add_argument(
        "--nodes_csv",
        default="summary_node_tests.csv",
        help="Output CSV for node tests",
    )
    p.add_argument(
        "--metrics_csv",
        default="summary_metrics.csv",
        help="Output CSV for QC metrics (lambda GC)",
    )
    p.add_argument(
        "--node_calibrator",
        default=None,
        help="Optional JSON calibrator with a 'node' z->p mapping",
    )
    p.add_argument(
        "--calibrator",
        default=None,
        help="Optional calibrator_zbeta.json to map main-test z to calibrated p (presence/copynumber)",
    )
    return p


def _write_overdispersion_summary(main_df: pd.DataFrame) -> None:
    try:
        nb_df = _overdispersion_rows(main_df)
        if nb_df.empty:
            return
        rows = [
            _overdispersion_summary_row(test, sub)
            for test, sub in nb_df.groupby("test")
        ]
        pd.DataFrame(rows).to_csv("summary_overdisp.csv", index=False)
    except Exception as exc:
        warnings.warn(f"Could not write overdispersion summary: {exc}", RuntimeWarning)


def _overdispersion_rows(main_df: pd.DataFrame) -> pd.DataFrame:
    if "overdisp_alpha_mean" not in main_df.columns:
        return pd.DataFrame()
    return main_df[(main_df["family"] == "nb") & main_df["overdisp_alpha_mean"].notna()]


def _overdispersion_summary_row(test: str, sub: pd.DataFrame) -> dict:
    vals = sub["overdisp_alpha_mean"].astype(float)
    return {
        "test": test,
        "mean_overdisp_alpha": float(vals.mean()),
        "median_overdisp_alpha": float(vals.median()),
        "n": int(vals.shape[0]),
    }


def _write_metrics(
    main_df: pd.DataFrame, nodes_df: pd.DataFrame, metrics_csv: str
) -> None:
    if main_df.empty:
        return
    lambda_df = lambda_gc(main_df)
    lambda_df.to_csv(metrics_csv, index=False)
    if not nodes_df.empty:
        _append_node_lambda(lambda_df, nodes_df, metrics_csv)
    _write_overdispersion_summary(main_df)


def main():
    args = build_parser().parse_args()
    files = [Path(x) for x in glob.glob(args.results_glob)]
    if not files:
        print("No result files found for glob:", args.results_glob)
        return

    recs = [load_json(f) for f in files]
    main_rows, node_rows = _summarize_records(recs)
    main_df = _process_main_df(main_rows, recs, args=args)
    nodes_df = _process_nodes_df(node_rows, recs, args=args)
    _write_metrics(main_df, nodes_df, args.metrics_csv)

    print("Wrote:")
    print("  ", args.summary_csv)
    if not nodes_df.empty:
        print("  ", args.nodes_csv)
    if not main_df.empty:
        print("  ", args.metrics_csv)
        if os.path.exists("summary_overdisp.csv"):
            print("  ", "summary_overdisp.csv")


if __name__ == "__main__":
    main()
