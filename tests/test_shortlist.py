from argparse import Namespace

import numpy as np
import pandas as pd
import pytest

from orthoglmm.shortlist import cmd_shortlist, ranked_views


def test_score_views_and_cutoff(tmp_path):
    rows = pd.DataFrame({
        "orthogroup_id": [f"OG{i:03}" for i in range(104)],
        "test_mode": "copy_number",
        "z_score": [-5, 5] + [2]*99 + [np.nan, 20, 1],
        "parent_orthogroup_id": ["P", "P"] + [None]*102,
        "solver_testable": [True]*102 + [False, True],
    })
    path = tmp_path/"stats.tsv"
    rows.to_csv(path, sep="\t", index=False)
    cmd_shortlist(Namespace(results=path, outdir=tmp_path, prep_npz=None, feature_matrix=None))
    for view, count in [("features", 102), ("families", 101)]:
        a = pd.read_csv(tmp_path/f"shortlist_{view}_top1000.tsv", sep="\t")
        b = pd.read_csv(tmp_path/f"shortlist_{view}_top100.tsv", sep="\t")
        pd.testing.assert_frame_equal(a.head(100), b)
        assert len(a)==count and a.iloc[0].z_score==-5
        assert b.iloc[-1].tie_max==count-1
        assert a.trait_origins_with_gain.isna().all()
        assert a.positive_carriers.isna().all()
        assert a.negative_carriers.isna().all()
    with pytest.raises(ValueError, match="one identified row"):
        ranked_views(pd.concat([rows, rows]))


def test_counts_align_by_taxon_and_preserve_missingness(tmp_path):
    from orthoglmm.shortlist import carrier_counts

    prep = tmp_path / "prep.npz"
    matrix = tmp_path / "features.csv"
    np.savez(prep, species_list=["A", "B", "C"], phenotype=[0, 1, 1])
    matrix.write_text("id,C,A,B\nOG1,0,2,3\n")
    assert carrier_counts(matrix, prep, "auto", {"OG1"}) == {"OG1": [1, 2, 1, 1]}
    matrix.write_text("id,C,A\nOG1,0,2\n")
    assert carrier_counts(matrix, prep, ",", {"OG1"}) == {}


@pytest.mark.parametrize(("contents", "sep", "message"), [
    ("", "auto", "Feature matrix is empty"),
    ("", "\t", "Feature matrix is empty"),
    ("undelimited\n", "auto", "Cannot detect feature matrix delimiter"),
    ("id,A,A\n", ",", "Duplicate feature matrix columns"),
    ("id,A,B\nOG1,1\n", ",", "malformed matrix row OG1"),
    ("id,A,B\nOG1,1,0\nOG1,0,1\n", ",", "Duplicate or malformed matrix row OG1"),
    ("id,A,B\nOG1,unknown,0\n", ",", "Invalid counts for OG1"),
    ("id,A,B\nOG1,-1,0\n", ",", "Invalid counts for OG1"),
    ("id,A,B\nOG1,inf,0\n", ",", "Invalid counts for OG1"),
])
def test_carrier_counts_reports_malformed_inputs(tmp_path, contents, sep, message):
    from orthoglmm.shortlist import carrier_counts

    prep = tmp_path / "prep.npz"
    matrix = tmp_path / "features.csv"
    np.savez(prep, species_list=["A", "B"], phenotype=[0, 1])
    matrix.write_text(contents)
    with pytest.raises(ValueError, match=message):
        carrier_counts(matrix, prep, sep, {"OG1"})
