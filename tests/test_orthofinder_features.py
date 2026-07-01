from __future__ import annotations

from pathlib import Path

import numpy as np

from orthoglmm.feature_matrix import (
    load_feature_bundle,
    mode_specs_for_feature,
    write_feature_bundle,
)
from orthoglmm.orthofinder_features import (
    HogParseOptions,
    HogParseRequest,
    OrthofinderFeatureOptions,
    OrthofinderFeatureRequest,
    hog_table_paths,
    load_orthofinder_features,
    parse_duplications,
    parse_hogs,
    parse_orthogroups,
    parse_xenologs,
)
from scripts.run_ridge_solver import _solve_for_feature_row


def _write_orthofinder_fixture(base: Path) -> None:
    (base / "Orthogroups").mkdir(parents=True)
    (base / "Orthogroups" / "Orthogroups.tsv").write_text(
        "Orthogroup\tA\tB\tC\n"
        "OG0001\tA_g1, A_g2\tB_g1\tC_g1\n"
        "OG0002\tA_x1\t\tC_x1\n"
    )
    hog_dir = base / "Phylogenetic_Hierarchical_Orthogroups"
    hog_dir.mkdir()
    (hog_dir / "N0.tsv").write_text(
        "HOG\tOG\tA\tB\tC\n"
        "HOG0001\tOG0001\tA_g1, A_g2\tB_g1\tC_g1\n"
        "HOG0001_dup\tOG0001\tA_g1, A_g2\tB_g1\tC_g1\n"
        "HOG0002\tOG0002\tA_x1\t\tC_x1\n"
    )
    dup_dir = base / "Gene_Duplication_Events"
    dup_dir.mkdir()
    (dup_dir / "Duplications.tsv").write_text(
        "Orthogroup\tSpecies Tree Node\tSupport\tType\tGenes 1\tGenes 2\n"
        "OG0001\tN1\t0.9\tTerminal\tA_g1\tA_g2\n"
        "OG0002\tN1\t0.8\tTerminal\tA_x1\tC_x1\n"
    )
    xen_dir = base / "Putative_Xenologs"
    xen_dir.mkdir()
    (xen_dir / "xenologs.tsv").write_text("A_g1\tC_g1\nA_x1\tC_x1\n")


def test_hog_parser_counts_and_prunes_redundant_masks(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)

    bundle = parse_hogs(tmp_path, ["A", "B", "C"], prune_similarity=0.95)

    assert bundle.counts["feature_id"].tolist() == [
        "HOG:N0:HOG0001",
        "HOG:N0:HOG0002",
    ]
    assert bundle.counts[["A", "B", "C"]].to_numpy().tolist() == [
        [2, 1, 1],
        [1, 0, 1],
    ]
    assert set(bundle.metadata["feature_type"]) == {"hog"}


def test_hog_parser_can_cap_representatives_per_parent(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)
    (tmp_path / "Phylogenetic_Hierarchical_Orthogroups" / "N1.tsv").write_text(
        "HOG\tOG\tA\tB\tC\n"
        "HOG0001_a\tOG0001\tA_g1\t\t\n"
        "HOG0001_b\tOG0001\t\tB_g1\t\n"
        "HOG0001_c\tOG0001\t\t\tC_g1\n"
    )

    bundle = parse_hogs(
        tmp_path, ["A", "B", "C"], prune_similarity=0.95, max_per_parent=2
    )

    og1 = bundle.metadata.loc[
        bundle.metadata["parent_orthogroup_id"].eq("OG0001"), "feature_id"
    ].tolist()
    assert len(og1) == 2


def test_hog_parser_accepts_request_object(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)
    request = HogParseRequest(
        results_dir=tmp_path,
        species_list=["A", "B", "C"],
        options=HogParseOptions(levels="N0", max_per_parent=1),
    )

    bundle = parse_hogs(request)

    assert set(bundle.metadata["source_level"]) == {"N0"}
    assert len(bundle.metadata["parent_orthogroup_id"].unique()) == len(bundle.counts)


def test_hog_level_selection_auto_all_and_explicit(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)
    (tmp_path / "Phylogenetic_Hierarchical_Orthogroups" / "N2.tsv").write_text(
        "HOG\tOG\tA\tB\tC\nHOG0003\tOG0003\tA_g1\t\t\n"
    )

    assert [p.stem for p in hog_table_paths(tmp_path, levels="auto")] == ["N0"]
    assert [p.stem for p in hog_table_paths(tmp_path, levels="N2")] == ["N2"]
    assert [p.stem for p in hog_table_paths(tmp_path, levels="all")] == ["N0", "N2"]


def test_orthogroup_parser_reads_flat_gene_counts(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)
    (tmp_path / "Orthogroups" / "Orthogroups.GeneCount.tsv").write_text(
        "Orthogroup\tA\tB\tC\tTotal\n" "OG0001\t2\t1\t1\t4\n" "OG0002\t1\t0\t1\t2\n"
    )

    bundle = parse_orthogroups(tmp_path, ["A", "B", "C"])

    assert bundle.counts["feature_id"].tolist() == ["OG0001", "OG0002"]
    assert bundle.counts[["A", "B", "C"]].to_numpy().tolist() == [
        [2.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
    ]
    assert set(bundle.metadata["feature_type"]) == {"orthogroup"}


def test_duplication_parser_emits_event_and_orthogroup_burden(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)

    bundle = parse_duplications(tmp_path, ["A", "B", "C"])

    rows = bundle.counts.set_index("feature_id")
    assert rows.loc["DUP:OG0001:1", ["A", "B", "C"]].tolist() == [1, 0, 0]
    assert rows.loc["DUP_OG:OG0001", ["A", "B", "C"]].tolist() == [1, 0, 0]
    meta = bundle.metadata.set_index("feature_id")
    assert meta.loc["DUP:OG0001:1", "feature_type"] == "duplication_event"
    assert meta.loc["DUP_OG:OG0001", "feature_type"] == "duplication_orthogroup"


def test_xenolog_parser_aggregates_putative_burdens(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path)

    bundle = parse_xenologs(tmp_path, ["A", "B", "C"])

    rows = bundle.counts.set_index("feature_id")
    assert rows.loc["XENOLOG_OG:OG0001", ["A", "B", "C"]].tolist() == [1, 0, 1]
    assert rows.loc["XENOLOG_OG:OG0002", ["A", "B", "C"]].tolist() == [1, 0, 1]
    assert set(bundle.metadata["feature_type"]) == {"xenolog_orthogroup"}


def test_orthofinder_feature_bundle_round_trips(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")
    (tmp_path / "Results" / "Orthogroups" / "Orthogroups.GeneCount.tsv").write_text(
        "Orthogroup\tA\tB\tC\tTotal\nOG0001\t2\t1\t1\t4\n"
    )
    bundle = load_orthofinder_features(tmp_path / "Results", ["A", "B", "C"])

    paths = write_feature_bundle(bundle, tmp_path / "out", source={"kind": "test"})
    feature_ids, counts, metadata = load_feature_bundle(
        paths["feature_matrix"],
        ["A", "B", "C"],
        metadata_path=paths["feature_metadata"],
    )

    assert len(feature_ids) == len(bundle.counts)
    assert counts.shape == (len(bundle.counts), 3)
    assert "OG0001" in feature_ids
    assert any(
        meta["feature_type"] == "duplication_event" for meta in metadata.values()
    )
    assert Path(paths["feature_manifest"]).exists()


def test_orthofinder_loader_accepts_options_object(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")
    options = OrthofinderFeatureOptions(
        include_orthogroups=False,
        include_hogs=True,
        include_duplications=False,
        include_xenologs=False,
        hog_levels="N0",
    )

    bundle = load_orthofinder_features(
        OrthofinderFeatureRequest(
            results_dir=tmp_path / "Results",
            species_list=["A", "B", "C"],
            options=options,
        )
    )

    assert set(bundle.metadata["feature_type"]) == {"hog"}
    assert bundle.counts["feature_id"].str.startswith("HOG:N0:").all()


def test_orthofinder_loader_keyword_overrides_preserve_compatibility(tmp_path: Path):
    _write_orthofinder_fixture(tmp_path / "Results")

    bundle = load_orthofinder_features(
        tmp_path / "Results",
        ["A", "B", "C"],
        include_orthogroups=False,
        include_hogs=False,
        include_duplications=True,
        include_xenologs=False,
    )

    assert set(bundle.metadata["feature_type"]) == {
        "duplication_event",
        "duplication_orthogroup",
    }


def test_feature_mode_specs_use_feature_type():
    dup_modes = mode_specs_for_feature(np.array([1, 0, 2]), "duplication_event")
    xen_modes = mode_specs_for_feature(np.array([1, 0, 2]), "xenolog_orthogroup")
    hog_modes = mode_specs_for_feature(np.array([1, 0, 2]), "hog")

    assert [m[0] for m in dup_modes] == ["duplication_presence", "duplication_count"]
    assert [m[0] for m in xen_modes] == ["xenolog_presence", "xenolog_count"]
    assert [m[0] for m in hog_modes] == ["presence_absence", "copy_number"]


def test_solve_for_feature_row_emits_dynamic_modes_without_refitting_shapes():
    prep = {
        "species_list": ["A", "B", "C"],
        "phenotype": np.array([1.0, 0.0, 1.0]),
        "phylo_cov": np.eye(3),
        "n_eff": 10.0,
        "busco": None,
        "covariates": None,
        "pc_covariates": None,
        "bridge_weights": np.ones(3),
    }

    def fake_solver(*_args, family, **_kwargs):
        return {
            "method": family,
            "beta": 1.0,
            "se_beta": 0.5,
            "z_beta": 2.0,
            "wald_p": 0.05,
            "converged": True,
        }

    rows = _solve_for_feature_row(
        feature_id="DUP:OG1:1",
        counts_row=np.array([1, 0, 2]),
        feature_metadata={
            "feature_type": "duplication_event",
            "parent_orthogroup_id": "OG1",
        },
        prep=prep,
        ridge_lambda=0.1,
        neff_threshold=15.0,
        rho=0.0,
        pad_length=0,
        predictor_source="feature_matrix",
        solver_func=fake_solver,
    )

    assert [row["test_mode"] for row in rows] == [
        "duplication_presence",
        "duplication_count",
    ]
    assert {row["feature_type"] for row in rows} == {"duplication_event"}
    assert {row["parent_orthogroup_id"] for row in rows} == {"OG1"}
