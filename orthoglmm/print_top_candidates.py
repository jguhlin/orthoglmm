#!/usr/bin/env python3
"""
Print top candidates from summary CSVs by priority (or q-values).

Usage:
  python -m orthoglmm.print_top_candidates --main summary_main_tests.csv --nodes summary_node_tests.csv --top 20
"""

import argparse
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Print top main/node candidates from summary CSVs")
    p.add_argument("--main", default="summary_main_tests.csv")
    p.add_argument("--nodes", default="summary_node_tests.csv")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    try:
        m = pd.read_csv(args.main)
    except Exception:
        m = pd.DataFrame()
    try:
        n = pd.read_csv(args.nodes)
    except Exception:
        n = pd.DataFrame()

    if not m.empty:
        print("Top main-test candidates (by priority):")
        cols = [c for c in ["orthogroup_id","test","effect","ci_low","ci_high","bayes_p","p_empirical","abf_log10","fdr_bayes","q_bayes_storey","priority"] if c in m.columns]
        mm = m.sort_values(["priority"], ascending=False).head(args.top)
        print(mm[cols].to_string(index=False))
        print()

    if not n.empty:
        print("Top node candidates (by priority):")
        cols = [c for c in ["orthogroup_id","node_id","n_in_clade","clade_effect","clade_ci_low","clade_ci_high","clade_bayes_p","clade_p_empirical","abf_log10","fdr_bh","emp_fdr_bh","priority"] if c in n.columns]
        nn = n.sort_values(["priority"], ascending=False).head(args.top)
        print(nn[cols].to_string(index=False))


if __name__ == "__main__":
    main()

