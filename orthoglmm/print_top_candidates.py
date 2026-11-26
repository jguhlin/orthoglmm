#!/usr/bin/env python3
"""
Print top candidates from summary CSVs by priority (or q-values).

Usage:
  python -m orthoglmm.print_top_candidates --main summary_main_tests.csv --nodes summary_node_tests.csv --top 20
"""

import argparse
import pandas as pd


MAIN_CANDIDATE_COLUMNS = [
    "orthogroup_id",
    "test",
    "effect",
    "ci_low",
    "ci_high",
    "bayes_p",
    "p_empirical",
    "abf_log10",
    "fdr_bayes",
    "q_bayes_storey",
    "priority",
]

NODE_CANDIDATE_COLUMNS = [
    "orthogroup_id",
    "node_id",
    "n_in_clade",
    "clade_effect",
    "clade_ci_low",
    "clade_ci_high",
    "clade_bayes_p",
    "clade_p_empirical",
    "abf_log10",
    "fdr_bh",
    "emp_fdr_bh",
    "priority",
]


def _read_optional_csv(path: str) -> pd.DataFrame:
    try:
        table = pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read candidate summary {path}: {exc}") from exc
    if not table.empty and "priority" not in table.columns:
        raise ValueError(f"Candidate summary {path} must contain a 'priority' column")
    return table


def top_candidates(df: pd.DataFrame, columns: list[str], top: int) -> pd.DataFrame:
    """Return the top priority rows with only columns present in the input."""

    if df.empty:
        return pd.DataFrame()
    if "priority" not in df.columns:
        raise ValueError("candidate table must contain a 'priority' column")
    present_columns = [c for c in columns if c in df.columns]
    return df.sort_values(["priority"], ascending=False).head(top)[present_columns]


def main():
    p = argparse.ArgumentParser(
        description="Print top main/node candidates from summary CSVs"
    )
    p.add_argument("--main", default="summary_main_tests.csv")
    p.add_argument("--nodes", default="summary_node_tests.csv")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    m = _read_optional_csv(args.main)
    n = _read_optional_csv(args.nodes)

    if not m.empty:
        print("Top main-test candidates (by priority):")
        mm = top_candidates(m, MAIN_CANDIDATE_COLUMNS, args.top)
        print(mm.to_string(index=False))
        print()

    if not n.empty:
        print("Top node candidates (by priority):")
        nn = top_candidates(n, NODE_CANDIDATE_COLUMNS, args.top)
        print(nn.to_string(index=False))


if __name__ == "__main__":
    main()
