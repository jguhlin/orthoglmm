import numpy as np
import dendropy
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy import stats

from orthoglmm import sequence_triage as stg
from orthoglmm.matrix_store import build_matrix_cache
from orthoglmm.sequence_triage import (
    _apply_fdr_and_recommendations,
    fasta_lengths,
    gene_copy_counts,
    iter_gene_tree_paths,
    orthogroup_sequence_path,
    representative_lengths_by_species,
    run_sequence_triage,
    sequence_length_for_label,
    species_gene_from_leaf,
    species_gene_from_leaf_for_species,
    triage_gene_tree,
)
from orthoglmm.statistics import bh_fdr


def _tree(data: str) -> dendropy.Tree:
    return dendropy.Tree.get(
        data=data,
        schema="newick",
        preserve_underscores=True,
        suppress_internal_node_taxa=True,
        rooting="force-rooted",
    )


def test_species_gene_from_leaf_collapses_transcripts():
    assert species_gene_from_leaf("A_a|g1.t1") == ("A_a", "g1")
    assert species_gene_from_leaf("A_a_g7.t2") == ("A_a", "g7")


def test_species_gene_from_leaf_matches_orthofinder_suffix_to_known_species():
    assert species_gene_from_leaf_for_species(
        "Ectemnius_lituratus_Ectlit|g3825.t1", ["Ectemnius_lituratus"]
    ) == (
        "Ectemnius_lituratus",
        "g3825",
    )
    assert species_gene_from_leaf_for_species(
        "Acetobacterium_bakii_NZ_UHJK01000001.1_2371",
        ["Acetobacterium_bakii"],
    ) == (
        "Acetobacterium_bakii",
        "Acetobacterium_bakii_NZ_UHJK01000001.1_2371",
    )


def test_gene_copy_counts_collapse_transcript_isoforms():
    tree = _tree("(A_a|g1.t1,A_a|g1.t2,B_b|g2.t1);")

    counts = gene_copy_counts(tree, ["A_a", "B_b"])

    assert counts == {"A_a": 1, "B_b": 1}


def test_fasta_lengths_and_orthogroup_path_parse_orthofinder_files(tmp_path):
    seq_dir = tmp_path / "Orthogroup_Sequences"
    seq_dir.mkdir()
    fasta = seq_dir / "OG0001.fa"
    fasta.write_text(
        ">A_a|g1.t1 description\nMKT\n\nAA\n>B_b|g2.t1\nMMMM\n",
        encoding="utf-8",
    )
    seq_named = seq_dir / "OG0002_sequences.faa"
    seq_named.write_text(">A_a|g1.t1\nMM\n", encoding="utf-8")
    seq_glob = seq_dir / "OG0003_extra.pep"
    seq_glob.write_text(">A_a|g1.t1\nMM\n", encoding="utf-8")

    assert orthogroup_sequence_path(seq_dir, "OG0001") == fasta
    assert orthogroup_sequence_path(seq_dir, "OG0002") == seq_named
    assert orthogroup_sequence_path(seq_dir, "OG0003") == seq_glob
    assert orthogroup_sequence_path(seq_dir, "MISSING") is None
    assert orthogroup_sequence_path(None, "OG0001") is None
    assert fasta_lengths(fasta) == {"A_a|g1.t1": 5, "B_b|g2.t1": 4}


def test_sequence_length_for_label_matches_orthofinder_short_code_headers():
    lengths = {"Ectlit|g3825.t1": 123, "exact": 9}

    assert sequence_length_for_label("exact", lengths) == 9
    assert sequence_length_for_label("missing", lengths) is None
    assert (
        sequence_length_for_label("Ectemnius_lituratus_Ectlit|g3825.t1", lengths) == 123
    )
    assert sequence_length_for_label("A_a|missing", lengths) is None


def test_sequence_length_for_label_matches_species_prefixed_short_fasta_headers():
    lengths = {"NZ_UHJK01000001.1_2371": 432}

    assert (
        sequence_length_for_label(
            "Acetobacterium_bakii_NZ_UHJK01000001.1_2371",
            lengths,
            ["Acetobacterium_bakii"],
        )
        == 432
    )


def test_iter_gene_tree_paths_accepts_list_or_glob_and_requires_one_source(tmp_path):
    first = tmp_path / "OG1_tree.txt"
    second = tmp_path / "OG2_tree.txt"
    first.write_text("(A:1);", encoding="utf-8")
    second.write_text("(B:1);", encoding="utf-8")
    list_file = tmp_path / "trees.txt"
    list_file.write_text(f"{second}\n\n{first}\n", encoding="utf-8")

    assert iter_gene_tree_paths(list_file=str(list_file)) == [second, first]
    assert iter_gene_tree_paths(glob_expr=str(tmp_path / "OG*_tree.txt")) == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="gene_tree"):
        iter_gene_tree_paths()


def test_representative_length_helpers_choose_transcript_and_relaxed_multicopy():
    tree = _tree("(A_a|g1.t1:1,A_a|g1.t2:1,B_b|g2.t1:1,C_c|g3.t1:1,C_c|g9.t1:1);")
    lengths = {
        "A_a|g1.t1": 90,
        "A_a|g1.t2": 110,
        "B_b|g2.t1": 100,
        "C_c|g3.t1": 98,
        "C_c|g9.t1": 150,
    }

    representatives = representative_lengths_by_species(
        tree,
        ["A_a", "B_b", "C_c", "D_d"],
        lengths,
        relaxed_max_copy=2,
    )

    assert representatives == {"A_a": 110, "B_b": 100, "C_c": 98}


def test_branch_length_and_copy_metadata_helpers_handle_missing_values():
    tree = _tree("(A_a|g1.t1,B_b|g2.t1:2);")
    leaf_map = stg._representative_single_gene_leaf_map(tree, ["A_a", "B_b"])

    terminal = stg._terminal_branch_lengths(leaf_map)
    assert np.isnan(terminal["A_a"])
    assert terminal["B_b"] == 2.0

    species_tree = _tree("(A_a,B_b:3);")
    species_terminal = stg.species_terminal_branch_lengths(
        species_tree, ["A_a", "B_b", "C_c"]
    )
    species_path = stg.species_root_to_tip_lengths(species_tree, ["A_a", "B_b"])
    assert np.isnan(species_terminal["A_a"])
    assert species_terminal["B_b"] == 3.0
    assert np.isnan(species_terminal["C_c"])
    assert species_path["B_b"] == 3.0

    mean, var, constant = stg._raw_copy_metadata(None, 2)
    assert np.isnan(mean)
    assert np.isnan(var)
    assert constant is False
    mean, var, constant = stg._raw_copy_metadata(np.array([1.0]), 2)
    assert np.isnan(mean)
    assert np.isnan(var)
    assert constant is False
    assert (
        stg._multicopy_species_label(["A", "B", "C"], np.array([1, 2, np.nan])) == "B"
    )
    assert (
        stg._allowed_multicopy_species(
            10,
            relaxed_max_multicopy_species=1,
            relaxed_max_multicopy_fraction=0.25,
        )
        == 2
    )


def test_sequence_triage_private_helper_edge_paths():
    multicopy_tree = _tree("(A_a|g1.t1:1,A_a|g9.t1:1,B_b|g2.t1:1);")
    assert (
        stg._representative_gene_leaf_map(
            multicopy_tree,
            ["A_a", "B_b"],
            {"B_b|g2.t1": 100},
            relaxed_max_copy=1,
        )
        is None
    )
    relaxed_map = stg._representative_gene_leaf_map(
        multicopy_tree,
        ["A_a", "B_b"],
        {"B_b|g2.t1": 100},
        relaxed_max_copy=2,
    )
    assert sorted(relaxed_map) == ["A_a", "B_b"]

    class Edge:
        def __init__(self, length):
            self.length = length

    class Node:
        def __init__(self, length, parent=None):
            self.edge = Edge(length)
            self.parent_node = parent

    assert np.isnan(stg._root_to_tip_length(Node("bad")))
    assert np.isnan(stg._root_to_tip_length(Node(np.inf)))
    assert np.isnan(
        stg._species_mrca_stem_length(_tree("(A:1,B:1);"), {"A": object()}, ["A", "B"])
    )

    class RaisingMrcaTree:
        def mrca(self, taxa):
            raise RuntimeError("no mrca")

    class ReturningMrcaTree:
        def __init__(self, length):
            self.length = length

        def mrca(self, taxa):
            return Node(self.length)

    taxa = {"A": object(), "B": object()}
    with pytest.warns(RuntimeWarning, match="Could not resolve species MRCA"):
        assert np.isnan(
            stg._species_mrca_stem_length(RaisingMrcaTree(), taxa, ["A", "B"])
        )
    assert np.isnan(
        stg._species_mrca_stem_length(ReturningMrcaTree(None), taxa, ["A", "B"])
    )
    assert np.isnan(
        stg._species_mrca_stem_length(ReturningMrcaTree("bad"), taxa, ["A", "B"])
    )
    assert np.isnan(
        stg._species_mrca_stem_length(ReturningMrcaTree(np.inf), taxa, ["A", "B"])
    )

    assert (
        stg._count_matrix_orthology_failure_row(
            stg._CountMatrixOrthologyFailureRequest(
                og_id="OG",
                raw_count_vec=np.array([1.0]),
                species_list=["A", "B"],
                min_prevalence=0.8,
            )
        )
        is None
    )
    assert (
        stg._count_matrix_orthology_failure_row(
            stg._CountMatrixOrthologyFailureRequest(
                og_id="OG",
                raw_count_vec=np.array([1.0, 1.0]),
                species_list=["A", "B"],
                min_prevalence=0.8,
            )
        )
        is None
    )


def test_sequence_triage_filter_and_rer_short_circuits():
    tree = _tree("(A_a|g1.t1:1,B_b|g2.t1:1);")
    diagnostics: list[str] = []
    alignment = stg._alignment_metrics(
        gene_tree=tree,
        species_list=["A_a", "B_b"],
        sequence_lengths={"unmatched": 10},
        orthology_pass=True,
        length_sd_frac=0.15,
        relaxed_max_copy=1,
        diagnostics=diagnostics,
    )
    assert np.isnan(alignment[1])
    assert alignment[0] is False
    assert alignment[4] == 0
    assert diagnostics == ["alignment_skipped_no_matched_sequences"]

    diagnostics = []
    out = stg._branch_rer_test(
        gene_tree=tree,
        species_list=["A_a", "B_b"],
        phenotype=np.array([1.0, 0.0]),
        species_lengths=None,
        sequence_lengths=None,
        orthology_pass=True,
        length_sd_pass=True,
        relaxed_max_copy=1,
        rer_epsilon=0.0,
        diagnostics=diagnostics,
        assay_name="rer",
        negative_diag="neg",
        gene_length_mode="terminal",
    )
    assert np.isnan(out[1])
    assert diagnostics == ["rer_skipped_missing_species_tree"]

    diagnostics = []
    multicopy_tree = _tree("(A_a|g1.t1:1,A_a|g9.t1:1,B_b|g2.t1:1);")
    out = stg._branch_rer_test(
        gene_tree=multicopy_tree,
        species_list=["A_a", "B_b"],
        phenotype=np.array([1.0, 0.0]),
        species_lengths={"A_a": 1.0, "B_b": 1.0},
        sequence_lengths=None,
        orthology_pass=True,
        length_sd_pass=True,
        relaxed_max_copy=1,
        rer_epsilon=0.0,
        diagnostics=diagnostics,
        assay_name="rer",
        negative_diag="neg",
        gene_length_mode="terminal",
    )
    assert np.isnan(out[1])
    assert diagnostics == ["rer_skipped_multicopy_or_no_present_species"]

    with pytest.raises(ValueError, match="Unsupported gene_length_mode"):
        stg._branch_rer_test(
            gene_tree=tree,
            species_list=["A_a", "B_b"],
            phenotype=np.array([1.0, 0.0]),
            species_lengths={"A_a": 1.0, "B_b": 1.0},
            sequence_lengths=None,
            orthology_pass=True,
            length_sd_pass=True,
            relaxed_max_copy=1,
            rer_epsilon=0.0,
            diagnostics=[],
            assay_name="rer",
            negative_diag="neg",
            gene_length_mode="bad",
        )


def _draw_gene_copy_case(data) -> tuple[list[str], list[str], dict[str, int]]:
    n_species = data.draw(st.integers(min_value=1, max_value=6))
    species = [f"S{i}_sp" for i in range(n_species)]
    expected = {}
    leaves = []
    for sp in species:
        n_genes = data.draw(st.integers(min_value=0, max_value=4), label=f"{sp}_genes")
        expected[sp] = n_genes
        leaves.extend(_draw_gene_transcript_labels(data, sp, n_genes))
    return species, leaves or ["Unmatched_sp|g0.t0"], expected


def _draw_gene_transcript_labels(data, species: str, n_genes: int) -> list[str]:
    labels = []
    for gene_idx in range(n_genes):
        n_transcripts = data.draw(
            st.integers(min_value=1, max_value=4), label=f"{species}_g{gene_idx}_tx"
        )
        labels.extend(
            f"{species}|g{gene_idx}.t{tx_idx}" for tx_idx in range(n_transcripts)
        )
    return labels


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_gene_copy_counts_property_counts_unique_genes_not_transcripts(data):
    species, leaves, expected = _draw_gene_copy_case(data)
    tree = _tree("(" + ",".join(leaves) + ");")

    counts = gene_copy_counts(tree, species)

    assert counts == expected


def test_sequence_triage_gate1_allows_missing_single_copy_species(tmp_path):
    tree_path = tmp_path / "OGsingle_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:0.1,B_b|g2.t1:0.1,C_c|g3.t1:0.1,D_d|g4.t1:0.1);", encoding="utf-8"
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGsingle.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:1,B_b:1,C_c:1,D_d:1,E_e:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d", "E_e"],
        "phenotype": np.array([1, 1, 0, 0, 0], dtype=float),
        "phylo_cov": np.eye(5, dtype=float),
    }

    row = triage_gene_tree(
        tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir
    )

    assert row["orthology_filter_pass"] is True
    assert row["max_gene_copy"] == 1
    assert row["prevalence"] == 0.8
    assert row["length_sd_pass"] is True


def test_sequence_triage_matches_prokaryote_tree_labels_to_short_fasta_headers(
    tmp_path,
):
    tree_path = tmp_path / "OGprok.tree"
    tree_path.write_text(
        "(A_a_NZ001.1_1:10,B_b_NZ002.1_1:8,C_c_NZ003.1_1:1,D_d_NZ004.1_1:1);",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGprok.fa").write_text(
        ">NZ001.1_1\nMMMM\n>NZ002.1_1\nMMMM\n>NZ003.1_1\nMMMM\n>NZ004.1_1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:1,B_b:1,C_c:1,D_d:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    row = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
    )

    assert row["orthology_filter_pass"] is True
    assert row["length_sd_pass"] is True
    assert row["n_lengths"] == 4
    assert np.isfinite(row["rer_mannwhitney_p"])


def test_sequence_triage_gate1_rejects_paralogs_after_isoform_collapse(tmp_path):
    tree_path = tmp_path / "OGmulti_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:0.1,A_a|g1.t2:0.1,A_a|g9.t1:0.1,B_b|g2.t1:0.1);", encoding="utf-8"
    )
    prep = {
        "species_list": ["A_a", "B_b"],
        "phenotype": np.array([1, 0], dtype=float),
        "phylo_cov": np.eye(2, dtype=float),
    }

    row = triage_gene_tree(
        tree_path,
        prep,
        min_prevalence=0.5,
        relaxed_max_copy=1,
        relaxed_max_multicopy_species=0,
    )
    default_row = triage_gene_tree(tree_path, prep, min_prevalence=0.5)

    assert row["orthology_filter_pass"] is False
    assert row["max_gene_copy"] == 2
    assert row["recommendation"] == "ORTHOLOGY_FAIL"
    assert default_row["orthology_filter_pass"] is True
    assert default_row["relaxed_orthology_flag"] is True


def test_sequence_triage_relaxed_gate_allows_few_multicopy_species(tmp_path):
    tree_path = tmp_path / "OGrelaxed_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:10,A_a|g9.t1:1,B_b|g2.t1:8,C_c|g3.t1:1,D_d|g4.t1:1);",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGrelaxed.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>A_a|g9.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:1,B_b:1,C_c:1,D_d:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    strict = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        relaxed_max_copy=1,
        relaxed_max_multicopy_species=0,
    )
    relaxed = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        relaxed_max_multicopy_species=1,
        rer_epsilon=0.0,
    )
    default_relaxed = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
    )
    expected = stats.mannwhitneyu(
        np.array([10.0, 8.0]), np.array([1.0, 1.0]), alternative="greater"
    )

    assert strict["orthology_filter_pass"] is False
    assert relaxed["orthology_filter_pass"] is True
    assert relaxed["strict_orthology_filter_pass"] is False
    assert relaxed["relaxed_orthology_filter_pass"] is True
    assert relaxed["relaxed_orthology_flag"] is True
    assert default_relaxed["orthology_filter_pass"] is True
    assert default_relaxed["relaxed_orthology_flag"] is True
    assert relaxed["n_multicopy_species"] == 1
    assert relaxed["multicopy_species"] == "A_a"
    assert "relaxed_orthology_used:n_multicopy_species=1" in relaxed["diagnostics"]
    np.testing.assert_allclose(
        relaxed["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        relaxed["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12
    )


def test_sequence_triage_gate2_flags_alignment_length_risk(tmp_path):
    tree_path = tmp_path / "OGrisk_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:0.1,B_b|g2.t1:0.1,C_c|g3.t1:0.1,D_d|g4.t1:0.1);", encoding="utf-8"
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGrisk.fa").write_text(
        ">A_a|g1.t1\n" + "M" * 100 + "\n"
        ">B_b|g2.t1\n" + "M" * 100 + "\n"
        ">C_c|g3.t1\n" + "M" * 10 + "\n"
        ">D_d|g4.t1\n" + "M" * 100 + "\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:1,B_b:1,C_c:1,D_d:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    row = triage_gene_tree(
        tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir
    )

    assert row["orthology_filter_pass"] is True
    assert row["length_sd_pass"] is False
    assert row["recommendation"] == "ALIGNMENT_RISK"


def test_sequence_triage_gate3_uses_species_tree_normalized_rer(tmp_path):
    tree_path = tmp_path / "OGrer_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:10,B_b|g2.t1:8,C_c|g3.t1:1,D_d|g4.t1:1);",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGrer.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:2,B_b:4,C_c:1,D_d:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    row = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
    )
    expected = stats.mannwhitneyu(
        np.array([5.0, 2.0]), np.array([1.0, 1.0]), alternative="greater"
    )

    np.testing.assert_allclose(
        row["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        row["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12
    )


def test_sequence_triage_path_rer_catches_shared_internal_signal(tmp_path):
    tree_path = tmp_path / "OGpath_tree.txt"
    tree_path.write_text(
        "((A_a|g1.t1:0,B_b|g2.t1:0):10,(C_c|g3.t1:1,D_d|g4.t1:1):0);", encoding="utf-8"
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGpath.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("((A_a:1,B_b:1):1,(C_c:1,D_d:1):1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    row = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
    )
    expected_terminal = stats.mannwhitneyu(
        np.array([0.0, 0.0]), np.array([1.0, 1.0]), alternative="greater"
    )
    expected_path = stats.mannwhitneyu(
        np.array([5.0, 5.0]), np.array([0.5, 0.5]), alternative="greater"
    )

    np.testing.assert_allclose(
        row["rer_mannwhitney_p"], expected_terminal.pvalue, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        row["path_rer_mannwhitney_u"], expected_path.statistic, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        row["path_rer_mannwhitney_p"], expected_path.pvalue, rtol=0, atol=1e-12
    )
    assert row["median_path_rer_positive"] == 5.0
    assert row["median_path_rer_negative"] == 0.5


def test_sequence_triage_gate3_skips_negative_terminal_branch_lengths(tmp_path):
    tree_path = tmp_path / "OGrer_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:10,B_b|g2.t1:-8,C_c|g3.t1:1,D_d|g4.t1:1);",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGrer.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    species_tree = _tree("(A_a:2,B_b:4,C_c:-1,D_d:1);")
    prep = {
        "species_list": ["A_a", "B_b", "C_c", "D_d"],
        "phenotype": np.array([1, 1, 0, 0], dtype=float),
        "phylo_cov": np.eye(4, dtype=float),
    }

    row = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
    )
    expected = stats.mannwhitneyu(
        np.array([5.0]), np.array([1.0]), alternative="greater"
    )

    np.testing.assert_allclose(
        row["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        row["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12
    )
    assert "rer_skipped_negative_terminal_branch_lengths:2" in row["diagnostics"]


def test_sequence_triage_stem_scan_records_best_enriched_clade(tmp_path):
    species = [f"S{i}_s" for i in range(12)]
    positives = species[:2]
    leaves = ",".join(f"{sp}|g{i}.t1:1" for i, sp in enumerate(species[2:], start=3))
    tree_path = tmp_path / "OGstem_tree.txt"
    tree_path.write_text(
        f"(({positives[0]}|g1.t1:0,{positives[1]}|g2.t1:0):10,{leaves});",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGstem.fa").write_text(
        "".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)),
        encoding="utf-8",
    )
    species_tree = _tree(
        f"(({positives[0]}:1,{positives[1]}:1):1,"
        + ",".join(f"{sp}:1" for sp in species[2:])
        + ");"
    )
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1] + [0] * 10, dtype=float),
        "phylo_cov": np.eye(12, dtype=float),
    }
    stem_rows: list[dict] = []

    row = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
        stem_null_perms=99,
        stem_seed=1,
        stem_clade_rows=stem_rows,
    )

    assert row["stem_n_enriched"] >= 1
    assert row["stem_best_n_in"] == 2
    assert row["stem_best_p_in"] == 2
    assert row["stem_best_positive_fraction"] == 1.0
    assert row["stem_best_ratio"] == 10.0
    assert row["stem_scan_p_method"] == "label_shuffle"
    assert 0.0 < row["stem_scan_p"] <= 1.0
    assert any(
        stem_row["orthogroup_id"] == "OGstem" and stem_row["stem_enriched"]
        for stem_row in stem_rows
    )


def test_run_sequence_triage_writes_optional_stem_clade_csv(tmp_path):
    species = np.array([f"S{i}_s" for i in range(12)], dtype=object)
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1] + [0] * 10, dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    tree_path = tmp_path / "OGstem_tree.txt"
    leaves = ",".join(f"{sp}|g{i}.t1:1" for i, sp in enumerate(species[2:], start=3))
    tree_path.write_text(
        f"(({species[0]}|g1.t1:0,{species[1]}|g2.t1:0):10,{leaves});", encoding="utf-8"
    )
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree_path}\n", encoding="utf-8")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text(
        f"(({species[0]}:1,{species[1]}:1):1,"
        + ",".join(f"{sp}:1" for sp in species[2:])
        + ");",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGstem.fa").write_text(
        "".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)),
        encoding="utf-8",
    )

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=tree_list,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        out_csv=tmp_path / "audit.csv",
        targets_csv=tmp_path / "targets.csv",
        stem_clades_csv=tmp_path / "stem_clades.csv",
        stem_null_perms=19,
        stem_seed=1,
    )

    assert set(outputs) == {"audit", "targets", "stem_clades"}
    audit = pd.read_csv(outputs["audit"]).set_index("orthogroup_id")
    stem = pd.read_csv(outputs["stem_clades"])
    assert audit.loc["OGstem", "stem_n_enriched"] >= 1
    assert "stem_rer" in str(
        audit.loc["OGstem", "sequence_signal_assays"]
    ) or np.isfinite(audit.loc["OGstem", "stem_scan_p"])
    assert bool(stem["stem_enriched"].any())


def test_sequence_triage_records_raw_count_matrix_metadata(tmp_path):
    tree_path = tmp_path / "OGprestin_tree.txt"
    tree_path.write_text(
        "((A_a|g1.t1:0.1,A_a|g1.t2:0.1):0.1,(B_b|g2.t1:0.1,B_b|g2.t2:0.1):0.1);"
    )
    prep = {
        "species_list": ["A_a", "B_b"],
        "phenotype": np.array([1, 0], dtype=float),
        "phylo_cov": np.eye(2, dtype=float),
    }

    row = triage_gene_tree(tree_path, prep, raw_count_vec=np.array([2, 2], dtype=float))

    assert row["one_to_one_gene_copy_flag"] is True
    assert row["raw_mean_copy"] == 2.0
    assert row["raw_var_copy"] == 0.0
    assert row["raw_constant_nonzero_copy_flag"] is True


def test_run_sequence_triage_writes_audit_targets_fdr_and_recommendations(tmp_path):
    species = np.array(["A_a", "B_b", "C_c", "D_d", "E_e", "F_f"], dtype=object)
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 1, 0, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("(A_a:1,B_b:1,C_c:1,D_d:1,E_e:1,F_f:1);", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    tree_good = tmp_path / "OGgood_tree.txt"
    tree_good.write_text(
        "(A_a|g1.t1:10,B_b|g2.t1:10,C_c|g3.t1:10,D_d|g4.t1:1,E_e|g5.t1:1,F_f|g6.t1:1);",
        encoding="utf-8",
    )
    tree_risk = tmp_path / "OGrisk_tree.txt"
    tree_risk.write_text(
        "(A_a|g1.t1:10,B_b|g2.t1:10,C_c|g3.t1:10,D_d|g4.t1:1,E_e|g5.t1:1,F_f|g6.t1:1);",
        encoding="utf-8",
    )
    (seq_dir / "OGgood.fa").write_text(
        "".join(
            f">{sp}|g{i}.t1\n{'M' * 100}\n" for i, sp in enumerate(species, start=1)
        ),
        encoding="utf-8",
    )
    (seq_dir / "OGrisk.fa").write_text(
        ">A_a|g1.t1\n" + "M" * 100 + "\n"
        ">B_b|g2.t1\n" + "M" * 100 + "\n"
        ">C_c|g3.t1\n" + "M" * 10 + "\n"
        ">D_d|g4.t1\n" + "M" * 100 + "\n"
        ">E_e|g5.t1\n" + "M" * 100 + "\n"
        ">F_f|g6.t1\n" + "M" * 100 + "\n",
        encoding="utf-8",
    )
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree_good}\n{tree_risk}\n", encoding="utf-8")

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=str(tree_list),
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        out_csv=tmp_path / "audit.csv",
        targets_csv=tmp_path / "targets.csv",
    )

    assert set(outputs) == {"audit", "targets"}
    audit = pd.read_csv(outputs["audit"])
    targets = pd.read_csv(outputs["targets"])
    good = audit.set_index("orthogroup_id").loc["OGgood"]
    risk = audit.set_index("orthogroup_id").loc["OGrisk"]
    assert good["recommendation"] == "PRIME_SEQUENCE_TARGET"
    assert good["sequence_triage_flag"] == np.True_
    assert np.isfinite(good["rer_fdr"])
    assert risk["recommendation"] == "ALIGNMENT_RISK"
    assert targets["orthogroup_id"].tolist() == ["OGgood", "OGrisk"]


_SEQUENCE_SIGNAL_ASSAYS = ("terminal_rer", "path_rer", "stem_rer")
_SEQUENCE_SIGNAL_P_COLUMNS = {
    "terminal_rer": "rer_mannwhitney_p",
    "path_rer": "path_rer_mannwhitney_p",
    "stem_rer": "stem_scan_p",
}


def _sequence_signal_p_strategy():
    return st.one_of(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(-0.1),
        st.just(1.1),
    )


def _draw_sequence_signal_rows(data) -> tuple[list[dict], dict[str, list[float]]]:
    n_rows = data.draw(st.integers(min_value=1, max_value=20))
    p_strategy = _sequence_signal_p_strategy()
    rows = []
    p_by_assay = {assay: [] for assay in _SEQUENCE_SIGNAL_ASSAYS}
    for row_idx in range(n_rows):
        row = {
            "orthogroup_id": f"OG{row_idx:05d}",
            "orthology_filter_pass": True,
            "length_sd_pass": True,
        }
        for assay, column in _SEQUENCE_SIGNAL_P_COLUMNS.items():
            p_value = data.draw(p_strategy, label=f"{assay}_{row_idx}")
            row[column] = p_value
            p_by_assay[assay].append(p_value)
        rows.append(row)
    return rows, p_by_assay


def _expected_sequence_signal_fdr(
    p_by_assay: dict[str, list[float]],
) -> dict[str, np.ndarray]:
    return {
        assay: bh_fdr(np.array(p_values, dtype=float))
        for assay, p_values in p_by_assay.items()
    }


def _assert_sequence_signal_row(
    row, row_index: int, expected_fdr: dict[str, np.ndarray]
) -> None:
    valid = [
        (assay, expected_fdr[assay][row_index])
        for assay in _SEQUENCE_SIGNAL_ASSAYS
        if np.isfinite(expected_fdr[assay][row_index])
    ]
    if not valid:
        assert row.recommendation == "INSUFFICIENT_RER_DATA"
        assert not np.isfinite(row.best_sequence_signal_fdr)
        assert row.sequence_signal_assays == ""
        return

    best = min(fdr for _assay, fdr in valid)
    np.testing.assert_allclose(row.best_sequence_signal_fdr, best, rtol=0, atol=1e-12)
    if best <= 0.05:
        assert row.recommendation == "PRIME_SEQUENCE_TARGET"
    elif best <= 0.10:
        assert row.recommendation == "WEAK_SEQUENCE_TARGET"
    else:
        assert row.recommendation == "NO_RATE_SIGNAL"
    expected_assays = ";".join(assay for assay, fdr in valid if fdr <= 0.10)
    assert row.sequence_signal_assays == expected_assays


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_sequence_triage_recommendation_property_uses_best_valid_assay_fdr(data):
    rows, p_by_assay = _draw_sequence_signal_rows(data)
    out = _apply_fdr_and_recommendations(
        rows, prime_fdr_alpha=0.05, weak_fdr_alpha=0.10
    )
    expected_fdr = _expected_sequence_signal_fdr(p_by_assay)

    assert "PRIME_HYPHY_TARGET" not in set(out["recommendation"])
    assert "WEAK_TARGET" not in set(out["recommendation"])
    for row_index, row in enumerate(out.itertuples(index=False)):
        _assert_sequence_signal_row(row, row_index, expected_fdr)


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    seed=st.integers(min_value=0, max_value=2**16),
    n_perms=st.integers(min_value=1, max_value=30),
)
def test_sequence_triage_stem_label_shuffle_is_seed_deterministic(
    tmp_path, seed, n_perms
):
    species = [f"S{i}_s" for i in range(12)]
    positives = species[:2]
    leaves = ",".join(f"{sp}|g{i}.t1:1" for i, sp in enumerate(species[2:], start=3))
    tree_path = tmp_path / "OGstem_tree.txt"
    tree_path.write_text(
        f"(({positives[0]}|g1.t1:0,{positives[1]}|g2.t1:0):10,{leaves});",
        encoding="utf-8",
    )
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir(exist_ok=True)
    (seq_dir / "OGstem.fa").write_text(
        "".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)),
        encoding="utf-8",
    )
    species_tree = _tree(
        f"(({positives[0]}:1,{positives[1]}:1):1,"
        + ",".join(f"{sp}:1" for sp in species[2:])
        + ");"
    )
    prep = {
        "species_list": species,
        "phenotype": np.array([1, 1] + [0] * 10, dtype=float),
        "phylo_cov": np.eye(12, dtype=float),
    }

    row1 = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
        stem_null_perms=n_perms,
        stem_seed=seed,
    )
    row2 = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        rer_epsilon=0.0,
        stem_null_perms=n_perms,
        stem_seed=seed,
    )

    assert row1["stem_scan_p_method"] == "label_shuffle"
    assert row1["stem_scan_p"] == row2["stem_scan_p"]
    assert row1["stem_best_ratio"] == row2["stem_best_ratio"]
    assert 0.0 < row1["stem_scan_p"] <= 1.0


def test_run_sequence_triage_count_matrix_prefilter_skips_failed_tree_parse(tmp_path):
    species = np.array(["A_a", "B_b", "C_c"], dtype=object)
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("(A_a:1,B_b:1,C_c:1);", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    bad_tree = tmp_path / "OGbad_tree.txt"
    bad_tree.write_text("this is not newick", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{bad_tree}\n", encoding="utf-8")
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "Orthogroup\tA_a\tB_b\tC_c\nOGbad\t2\t1\t1\n", encoding="utf-8"
    )

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=str(tree_list),
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        count_matrix=count_matrix,
        relaxed_max_copy=1,
        relaxed_max_multicopy_species=0,
        disable_count_copy_prefilter=False,
        out_csv=tmp_path / "audit.csv",
        targets_csv=tmp_path / "targets.csv",
    )

    audit = pd.read_csv(outputs["audit"])
    assert audit["orthogroup_id"].tolist() == ["OGbad"]
    row = audit.iloc[0]
    assert row["recommendation"] == "ORTHOLOGY_FAIL"
    assert row["diagnostics"] == "orthology_filter_failed_count_matrix_prefilter"
    assert row["max_gene_copy"] == 2


def test_run_sequence_triage_count_matrix_prefilter_uses_cache(tmp_path):
    species = np.array(["A_a", "B_b", "C_c"], dtype=object)
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("(A_a:1,B_b:1,C_c:1);", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    bad_tree = tmp_path / "OGbad_tree.txt"
    bad_tree.write_text("this is not newick", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{bad_tree}\n", encoding="utf-8")
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "Orthogroup\tA_a\tB_b\tC_c\nOGother\t1\t1\t1\nOGbad\t2\t1\t1\n",
        encoding="utf-8",
    )
    cache = tmp_path / "counts.cache"
    build_matrix_cache(count_matrix, cache, list(species), chunksize=1)

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=str(tree_list),
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        count_matrix_cache=cache,
        relaxed_max_copy=1,
        relaxed_max_multicopy_species=0,
        disable_count_copy_prefilter=False,
        out_csv=tmp_path / "audit.csv",
    )

    audit = pd.read_csv(outputs["audit"])
    row = audit.iloc[0]
    assert row["orthogroup_id"] == "OGbad"
    assert row["recommendation"] == "ORTHOLOGY_FAIL"
    assert row["max_gene_copy"] == 2


def test_run_sequence_triage_can_disable_raw_count_copy_prefilter_for_relaxed_mode(
    tmp_path,
):
    species = np.array(["A_a", "B_b", "C_c", "D_d"], dtype=object)
    prep_npz = tmp_path / "prep.npz"
    np.savez(
        prep_npz,
        species_list=species,
        phenotype=np.array([1, 1, 0, 0], dtype=float),
        phylo_cov=np.eye(len(species), dtype=float),
    )
    species_tree = tmp_path / "species.tre"
    species_tree.write_text("(A_a:1,B_b:1,C_c:1,D_d:1);", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    tree_path = tmp_path / "OGrelaxed_tree.txt"
    tree_path.write_text(
        "(A_a|g1.t1:10,A_a|g9.t1:1,B_b|g2.t1:8,C_c|g3.t1:1,D_d|g4.t1:1);",
        encoding="utf-8",
    )
    (seq_dir / "OGrelaxed.fa").write_text(
        ">A_a|g1.t1\nMMMM\n>A_a|g9.t1\nMMMM\n>B_b|g2.t1\nMMMM\n>C_c|g3.t1\nMMMM\n>D_d|g4.t1\nMMMM\n",
        encoding="utf-8",
    )
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree_path}\n", encoding="utf-8")
    count_matrix = tmp_path / "counts.tsv"
    count_matrix.write_text(
        "Orthogroup\tA_a\tB_b\tC_c\tD_d\nOGrelaxed\t4\t2\t2\t2\n", encoding="utf-8"
    )

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=str(tree_list),
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        count_matrix=count_matrix,
        relaxed_max_copy=2,
        relaxed_max_multicopy_species=1,
        disable_count_copy_prefilter=True,
        out_csv=tmp_path / "audit.csv",
        targets_csv=tmp_path / "targets.csv",
    )

    audit = pd.read_csv(outputs["audit"])
    row = audit.set_index("orthogroup_id").loc["OGrelaxed"]
    assert row["orthology_filter_pass"] == np.True_
    assert row["relaxed_orthology_flag"] == np.True_
    assert row["multicopy_species"] == "A_a"
    assert row["raw_mean_copy"] == 2.5


def test_sequence_triage_import_does_not_load_jax_or_solver_stack():
    import subprocess
    import sys

    code = "import sys, orthoglmm.sequence_triage; print('jax' in sys.modules); print('orthoglmm.solver_core' in sys.modules); print('orthoglmm.solver_robust' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, text=True, capture_output=True
    )

    assert result.stdout.splitlines() == ["False", "False", "False"]
