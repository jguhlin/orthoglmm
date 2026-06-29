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
