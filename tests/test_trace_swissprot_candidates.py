import pandas as pd

from scripts import trace_swissprot_candidates as trace
from scripts.trace_swissprot_candidates import NIF_RE


def test_nif_keyword_matches_prefixed_gene_names() -> None:
    positives = [
        "NIFH_MAGMM Nitrogenase iron protein",
        "Protein NifZ",
        "Nif-specific regulatory protein",
        "VnfD vanadium nitrogenase alpha chain",
        "AnfG nitrogenase iron-iron protein delta chain",
        "molybdenum-iron protein beta chain",
    ]
    negatives = [
        "UPF0437 protein",
        "Ferredoxin",
        "Luminescence regulatory protein LuxO",
    ]

    for text in positives:
        assert NIF_RE.search(text), text
    for text in negatives:
        assert not NIF_RE.search(text), text


def test_load_hits_adds_query_and_swissprot_columns(tmp_path):
    hits_path = tmp_path / "hits.tsv"
    hits_path.write_text(
        "\t".join(
            [
                "OG1|geneA",
                "sp|P12345|Nitrogenase iron protein OS=Klebsiella GN=nifH",
                "92.0",
                "100",
                "95.0",
                "90.0",
                "200.0",
                "1e-20",
                "sp|P12345|Nitrogenase iron protein OS=Klebsiella GN=nifH",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    hits = trace._load_hits(hits_path)

    assert hits.loc[0, "orthogroup_id"] == "OG1"
    assert hits.loc[0, "gene_id"] == "geneA"
    assert hits.loc[0, "swissprot_accession"] == "P12345"
    assert hits.loc[0, "swissprot_organism"] == "Klebsiella"
    assert bool(hits.loc[0, "nif_keyword"])


def test_direction_label_handles_invalid_effects():
    assert trace._direction_label(pd.Series({"effect": "bad"})) == "unknown"
    assert (
        trace._direction_label(pd.Series({"effect": 1.0, "test_mode": "presence"}))
        == "presence_higher_in_trait_positive"
    )
