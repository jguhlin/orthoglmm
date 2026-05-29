import numpy as np
import dendropy
import pandas as pd
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy import stats

from orthoglmm.sequence_triage import (
    _apply_fdr_and_recommendations,
    fasta_lengths,
    gene_copy_counts,
    orthogroup_sequence_path,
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
    assert species_gene_from_leaf_for_species("Ectemnius_lituratus_Ectlit|g3825.t1", ["Ectemnius_lituratus"]) == (
        "Ectemnius_lituratus",
        "g3825",
    )


def test_gene_copy_counts_collapse_transcript_isoforms():
    tree = _tree("(A_a|g1.t1,A_a|g1.t2,B_b|g2.t1);")

    counts = gene_copy_counts(tree, ["A_a", "B_b"])

    assert counts == {"A_a": 1, "B_b": 1}


def test_fasta_lengths_and_orthogroup_path_parse_orthofinder_files(tmp_path):
    seq_dir = tmp_path / "Orthogroup_Sequences"
    seq_dir.mkdir()
    fasta = seq_dir / "OG0001.fa"
    fasta.write_text(">A_a|g1.t1 description\nMKT\nAA\n>B_b|g2.t1\nMMMM\n", encoding="utf-8")

    assert orthogroup_sequence_path(seq_dir, "OG0001") == fasta
    assert fasta_lengths(fasta) == {"A_a|g1.t1": 5, "B_b|g2.t1": 4}


def test_sequence_length_for_label_matches_orthofinder_short_code_headers():
    lengths = {"Ectlit|g3825.t1": 123}

    assert sequence_length_for_label("Ectemnius_lituratus_Ectlit|g3825.t1", lengths) == 123


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_gene_copy_counts_property_counts_unique_genes_not_transcripts(data):
    n_species = data.draw(st.integers(min_value=1, max_value=6))
    species = [f"S{i}_sp" for i in range(n_species)]
    expected = {}
    leaves = []
    for sp in species:
        n_genes = data.draw(st.integers(min_value=0, max_value=4), label=f"{sp}_genes")
        expected[sp] = n_genes
        for gene_idx in range(n_genes):
            n_transcripts = data.draw(st.integers(min_value=1, max_value=4), label=f"{sp}_g{gene_idx}_tx")
            for tx_idx in range(n_transcripts):
                leaves.append(f"{sp}|g{gene_idx}.t{tx_idx}")
    if not leaves:
        leaves = ["Unmatched_sp|g0.t0"]

    tree = _tree("(" + ",".join(leaves) + ");")

    counts = gene_copy_counts(tree, species)

    assert counts == expected


def test_sequence_triage_gate1_allows_missing_single_copy_species(tmp_path):
    tree_path = tmp_path / "OGsingle_tree.txt"
    tree_path.write_text("(A_a|g1.t1:0.1,B_b|g2.t1:0.1,C_c|g3.t1:0.1,D_d|g4.t1:0.1);", encoding="utf-8")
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

    row = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir)

    assert row["orthology_filter_pass"] is True
    assert row["max_gene_copy"] == 1
    assert row["prevalence"] == 0.8
    assert row["length_sd_pass"] is True


def test_sequence_triage_gate1_rejects_paralogs_after_isoform_collapse(tmp_path):
    tree_path = tmp_path / "OGmulti_tree.txt"
    tree_path.write_text("(A_a|g1.t1:0.1,A_a|g1.t2:0.1,A_a|g9.t1:0.1,B_b|g2.t1:0.1);", encoding="utf-8")
    prep = {
        "species_list": ["A_a", "B_b"],
        "phenotype": np.array([1, 0], dtype=float),
        "phylo_cov": np.eye(2, dtype=float),
    }

    row = triage_gene_tree(tree_path, prep, min_prevalence=0.5)

    assert row["orthology_filter_pass"] is False
    assert row["max_gene_copy"] == 2
    assert row["recommendation"] == "ORTHOLOGY_FAIL"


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

    strict = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir)
    relaxed = triage_gene_tree(
        tree_path,
        prep,
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        relaxed_max_copy=2,
        relaxed_max_multicopy_species=1,
        rer_epsilon=0.0,
    )
    expected = stats.mannwhitneyu(np.array([10.0, 8.0]), np.array([1.0, 1.0]), alternative="greater")

    assert strict["orthology_filter_pass"] is False
    assert relaxed["orthology_filter_pass"] is True
    assert relaxed["strict_orthology_filter_pass"] is False
    assert relaxed["relaxed_orthology_filter_pass"] is True
    assert relaxed["relaxed_orthology_flag"] is True
    assert relaxed["n_multicopy_species"] == 1
    assert relaxed["multicopy_species"] == "A_a"
    assert "relaxed_orthology_used:n_multicopy_species=1" in relaxed["diagnostics"]
    np.testing.assert_allclose(relaxed["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(relaxed["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12)


def test_sequence_triage_gate2_flags_alignment_length_risk(tmp_path):
    tree_path = tmp_path / "OGrisk_tree.txt"
    tree_path.write_text("(A_a|g1.t1:0.1,B_b|g2.t1:0.1,C_c|g3.t1:0.1,D_d|g4.t1:0.1);", encoding="utf-8")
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

    row = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir)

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

    row = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir, rer_epsilon=0.0)
    expected = stats.mannwhitneyu(np.array([5.0, 2.0]), np.array([1.0, 1.0]), alternative="greater")

    np.testing.assert_allclose(row["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(row["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12)


def test_sequence_triage_path_rer_catches_shared_internal_signal(tmp_path):
    tree_path = tmp_path / "OGpath_tree.txt"
    tree_path.write_text("((A_a|g1.t1:0,B_b|g2.t1:0):10,(C_c|g3.t1:1,D_d|g4.t1:1):0);", encoding="utf-8")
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

    row = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir, rer_epsilon=0.0)
    expected_terminal = stats.mannwhitneyu(np.array([0.0, 0.0]), np.array([1.0, 1.0]), alternative="greater")
    expected_path = stats.mannwhitneyu(np.array([5.0, 5.0]), np.array([0.5, 0.5]), alternative="greater")

    np.testing.assert_allclose(row["rer_mannwhitney_p"], expected_terminal.pvalue, rtol=0, atol=1e-12)
    np.testing.assert_allclose(row["path_rer_mannwhitney_u"], expected_path.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(row["path_rer_mannwhitney_p"], expected_path.pvalue, rtol=0, atol=1e-12)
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

    row = triage_gene_tree(tree_path, prep, species_tree=species_tree, orthogroup_sequences_dir=seq_dir, rer_epsilon=0.0)
    expected = stats.mannwhitneyu(np.array([5.0]), np.array([1.0]), alternative="greater")

    np.testing.assert_allclose(row["rer_mannwhitney_u"], expected.statistic, rtol=0, atol=1e-12)
    np.testing.assert_allclose(row["rer_mannwhitney_p"], expected.pvalue, rtol=0, atol=1e-12)
    assert "rer_skipped_negative_terminal_branch_lengths:2" in row["diagnostics"]


def test_sequence_triage_stem_scan_records_best_enriched_clade(tmp_path):
    species = [f"S{i}_s" for i in range(12)]
    positives = species[:2]
    leaves = ",".join(f"{sp}|g{i}.t1:1" for i, sp in enumerate(species[2:], start=3))
    tree_path = tmp_path / "OGstem_tree.txt"
    tree_path.write_text(f"(({positives[0]}|g1.t1:0,{positives[1]}|g2.t1:0):10,{leaves});", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGstem.fa").write_text("".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)), encoding="utf-8")
    species_tree = _tree(f"(({positives[0]}:1,{positives[1]}:1):1," + ",".join(f"{sp}:1" for sp in species[2:]) + ");")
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
    assert any(stem_row["orthogroup_id"] == "OGstem" and stem_row["stem_enriched"] for stem_row in stem_rows)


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
    tree_path.write_text(f"(({species[0]}|g1.t1:0,{species[1]}|g2.t1:0):10,{leaves});", encoding="utf-8")
    tree_list = tmp_path / "trees.txt"
    tree_list.write_text(f"{tree_path}\n", encoding="utf-8")
    species_tree = tmp_path / "species.tre"
    species_tree.write_text(f"(({species[0]}:1,{species[1]}:1):1," + ",".join(f"{sp}:1" for sp in species[2:]) + ");", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    (seq_dir / "OGstem.fa").write_text("".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)), encoding="utf-8")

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
    assert "stem_rer" in str(audit.loc["OGstem", "sequence_signal_assays"]) or np.isfinite(audit.loc["OGstem", "stem_scan_p"])
    assert bool(stem["stem_enriched"].any())


def test_sequence_triage_records_raw_count_matrix_metadata(tmp_path):
    tree_path = tmp_path / "OGprestin_tree.txt"
    tree_path.write_text("((A_a|g1.t1:0.1,A_a|g1.t2:0.1):0.1,(B_b|g2.t1:0.1,B_b|g2.t2:0.1):0.1);")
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
    tree_good.write_text("(A_a|g1.t1:10,B_b|g2.t1:10,C_c|g3.t1:10,D_d|g4.t1:1,E_e|g5.t1:1,F_f|g6.t1:1);", encoding="utf-8")
    tree_risk = tmp_path / "OGrisk_tree.txt"
    tree_risk.write_text("(A_a|g1.t1:10,B_b|g2.t1:10,C_c|g3.t1:10,D_d|g4.t1:1,E_e|g5.t1:1,F_f|g6.t1:1);", encoding="utf-8")
    (seq_dir / "OGgood.fa").write_text(
        "".join(f">{sp}|g{i}.t1\n{'M' * 100}\n" for i, sp in enumerate(species, start=1)),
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


@settings(max_examples=80, deadline=None)
@given(st.data())
def test_sequence_triage_recommendation_property_uses_best_valid_assay_fdr(data):
    n_rows = data.draw(st.integers(min_value=1, max_value=20))
    p_strategy = st.one_of(
        st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(-0.1),
        st.just(1.1),
    )
    rows = []
    p_by_assay = {"terminal_rer": [], "path_rer": [], "stem_rer": []}
    for i in range(n_rows):
        terminal_p = data.draw(p_strategy, label=f"terminal_{i}")
        path_p = data.draw(p_strategy, label=f"path_{i}")
        stem_p = data.draw(p_strategy, label=f"stem_{i}")
        rows.append(
            {
                "orthogroup_id": f"OG{i:05d}",
                "orthology_filter_pass": True,
                "length_sd_pass": True,
                "rer_mannwhitney_p": terminal_p,
                "path_rer_mannwhitney_p": path_p,
                "stem_scan_p": stem_p,
            }
        )
        p_by_assay["terminal_rer"].append(terminal_p)
        p_by_assay["path_rer"].append(path_p)
        p_by_assay["stem_rer"].append(stem_p)

    out = _apply_fdr_and_recommendations(rows, prime_fdr_alpha=0.05, weak_fdr_alpha=0.10)
    expected_fdr = {
        "terminal_rer": bh_fdr(np.array(p_by_assay["terminal_rer"], dtype=float)),
        "path_rer": bh_fdr(np.array(p_by_assay["path_rer"], dtype=float)),
        "stem_rer": bh_fdr(np.array(p_by_assay["stem_rer"], dtype=float)),
    }

    assert "PRIME_HYPHY_TARGET" not in set(out["recommendation"])
    assert "WEAK_TARGET" not in set(out["recommendation"])
    for i, row in out.iterrows():
        valid = [(assay, expected_fdr[assay][i]) for assay in expected_fdr if np.isfinite(expected_fdr[assay][i])]
        if not valid:
            assert row["recommendation"] == "INSUFFICIENT_RER_DATA"
            assert not np.isfinite(row["best_sequence_signal_fdr"])
            assert row["sequence_signal_assays"] == ""
            continue
        best = min(fdr for _assay, fdr in valid)
        np.testing.assert_allclose(row["best_sequence_signal_fdr"], best, rtol=0, atol=1e-12)
        if best <= 0.05:
            assert row["recommendation"] == "PRIME_SEQUENCE_TARGET"
        elif best <= 0.10:
            assert row["recommendation"] == "WEAK_SEQUENCE_TARGET"
        else:
            assert row["recommendation"] == "NO_RATE_SIGNAL"
        expected_assays = ";".join(assay for assay, fdr in valid if fdr <= 0.10)
        assert row["sequence_signal_assays"] == expected_assays


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(seed=st.integers(min_value=0, max_value=2**16), n_perms=st.integers(min_value=1, max_value=30))
def test_sequence_triage_stem_label_shuffle_is_seed_deterministic(tmp_path, seed, n_perms):
    species = [f"S{i}_s" for i in range(12)]
    positives = species[:2]
    leaves = ",".join(f"{sp}|g{i}.t1:1" for i, sp in enumerate(species[2:], start=3))
    tree_path = tmp_path / "OGstem_tree.txt"
    tree_path.write_text(f"(({positives[0]}|g1.t1:0,{positives[1]}|g2.t1:0):10,{leaves});", encoding="utf-8")
    seq_dir = tmp_path / "seq"
    seq_dir.mkdir(exist_ok=True)
    (seq_dir / "OGstem.fa").write_text("".join(f">{sp}|g{i}.t1\nMMMM\n" for i, sp in enumerate(species, start=1)), encoding="utf-8")
    species_tree = _tree(f"(({positives[0]}:1,{positives[1]}:1):1," + ",".join(f"{sp}:1" for sp in species[2:]) + ");")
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
    count_matrix.write_text("Orthogroup\tA_a\tB_b\tC_c\nOGbad\t2\t1\t1\n", encoding="utf-8")

    outputs = run_sequence_triage(
        prep_npz=prep_npz,
        gene_tree_list=str(tree_list),
        species_tree=species_tree,
        orthogroup_sequences_dir=seq_dir,
        count_matrix=count_matrix,
        out_csv=tmp_path / "audit.csv",
        targets_csv=tmp_path / "targets.csv",
    )

    audit = pd.read_csv(outputs["audit"])
    assert audit["orthogroup_id"].tolist() == ["OGbad"]
    row = audit.iloc[0]
    assert row["recommendation"] == "ORTHOLOGY_FAIL"
    assert row["diagnostics"] == "orthology_filter_failed_count_matrix_prefilter"
    assert row["max_gene_copy"] == 2


def test_run_sequence_triage_can_disable_raw_count_copy_prefilter_for_relaxed_mode(tmp_path):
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
    count_matrix.write_text("Orthogroup\tA_a\tB_b\tC_c\tD_d\nOGrelaxed\t4\t2\t2\t2\n", encoding="utf-8")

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


def test_sequence_triage_import_does_not_load_jax_or_solver():
    import subprocess
    import sys

    code = "import sys, orthoglmm.sequence_triage; print('jax' in sys.modules); print('orthoglmm.solver' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], check=True, text=True, capture_output=True)

    assert result.stdout.splitlines() == ["False", "False"]
