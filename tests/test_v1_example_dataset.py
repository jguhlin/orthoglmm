from pathlib import Path

from orthoglmm.orthofinder_features import load_orthofinder_features
from orthoglmm.pfam_annotation import (
    build_orthofinder_feature_gene_map,
    parse_pfam_domtblout,
    parse_pfam_hmm_dat,
    summarize_pfam_for_features,
)
from orthoglmm.pipeline_io import load_count_matrix, read_species_list


_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "v1_tiny_orthofinder"


def test_v1_tiny_orthofinder_example_parses():
    species = read_species_list(_EXAMPLE / "species.txt")
    family_ids, counts = load_count_matrix(
        str(_EXAMPLE / "count_matrix.tsv"), species, sep="\t"
    )

    assert species == ["SpA", "SpB", "SpC", "SpD"]
    assert family_ids[:2] == ["OG0001", "OG0002"]
    assert counts.shape == (5, 4)

    bundle = load_orthofinder_features(
        _EXAMPLE / "OrthoFinder" / "Results",
        species,
        include_orthogroups=True,
        include_hogs=True,
        include_duplications=False,
        include_xenologs=False,
    )
    assert "OG0001" in set(bundle.counts["feature_id"])
    assert "HOG:N0:HOG0001" in set(bundle.counts["feature_id"])

    entries = parse_pfam_hmm_dat(_EXAMPLE / "Pfam-A.hmm.dat")
    hits = parse_pfam_domtblout(_EXAMPLE / "pfam.domtblout")
    summary = summarize_pfam_for_features(
        feature_genes=build_orthofinder_feature_gene_map(
            _EXAMPLE / "OrthoFinder" / "Results"
        ),
        hits=hits,
        entries=entries,
    )
    row = summary.set_index("feature_id").loc["OG0001"]
    assert row["pfam_coverage"] > 0.0
    assert "Kinase" in row["top_pfam_ids"]
