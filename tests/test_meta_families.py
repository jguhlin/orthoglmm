from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from orthoglmm import tools
from orthoglmm.feature_matrix import mode_specs_for_feature
from orthoglmm.matrix_store import build_matrix_cache
from orthoglmm.meta_families import (
    aggregate_og_links,
    make_meta_feature_matrices,
    parse_mmseqs_hits,
    read_orthogroup_genes,
    read_sequence_id_aliases,
    select_og_representatives,
    write_meta_family_table,
)


def _write_orthofinder_fixture(base: Path) -> Path:
    results = base / "Results"
    (results / "Orthogroups").mkdir(parents=True)
    (results / "Orthogroups" / "Orthogroups.tsv").write_text(
        "Orthogroup\tSpA\tSpB\tSpC\n"
        "OG0001\tA1, A2\tB1\t\n"
        "OG0002\tA3\tB2\tC2\n"
        "OG0003\t\tB3\tC3\n",
        encoding="utf-8",
    )
    (results / "Orthogroups" / "Orthogroups.GeneCount.tsv").write_text(
        "Orthogroup\tSpA\tSpB\tSpC\tTotal\n"
        "OG0001\t2\t1\t0\t3\n"
        "OG0002\t1\t1\t1\t3\n"
        "OG0003\t0\t1\t1\t2\n",
        encoding="utf-8",
    )
    return results


def _write_proteins(path: Path) -> None:
    path.write_text(
        ">A1 desc\n" + "M" * 40 + "\n"
        ">A2\n" + "M" * 70 + "\n"
        ">A3\n" + "M" * 60 + "\n"
        ">B1\n" + "M" * 35 + "\n"
        ">B2\n" + "M" * 55 + "\n"
        ">B3\n" + "M" * 90 + "\n"
        ">C2\n" + "M" * 50 + "\n"
        ">C3\n" + "M" * 45 + "\n",
        encoding="utf-8",
    )


def test_representative_selection_uses_longest_and_reports_missing(tmp_path: Path):
    results = _write_orthofinder_fixture(tmp_path)
    proteins = tmp_path / "proteins.faa"
    _write_proteins(proteins)

    genes = read_orthogroup_genes(results)
    reps, _, missing = select_og_representatives(
        results,
        proteins,
        small_og_threshold=3,
        large_representatives=2,
        min_length=30,
    )

    assert genes["OG0001"] == ["A1", "A2", "B1"]
    assert [(rep.og_id, rep.gene_id) for rep in reps if rep.og_id == "OG0001"] == [
        ("OG0001", "A2"),
        ("OG0001", "A1"),
    ]
    assert missing.empty


def test_representative_selection_maps_orthofinder_working_directory_ids(
    tmp_path: Path,
) -> None:
    results = _write_orthofinder_fixture(tmp_path)
    working = results / "WorkingDirectory"
    working.mkdir()
    (working / "SequenceIDs.txt").write_text(
        "0_0: A1\n" "0_1: A2\n" "1_0: B1\n" "1_1: B2\n" "2_0: C2\n" "2_1: C3\n",
        encoding="utf-8",
    )
    proteins = tmp_path / "orthofinder_working_proteins.faa"
    proteins.write_text(
        ">0_0\n" + "M" * 40 + "\n"
        ">0_1\n" + "M" * 70 + "\n"
        ">1_0\n" + "M" * 35 + "\n"
        ">1_1\n" + "M" * 55 + "\n"
        ">2_0\n" + "M" * 50 + "\n"
        ">2_1\n" + "M" * 45 + "\n",
        encoding="utf-8",
    )

    reps, protein_map, missing = select_og_representatives(
        results,
        proteins,
        small_og_threshold=3,
        large_representatives=2,
        min_length=30,
    )

    assert read_sequence_id_aliases(results)["0_1"] == "A2"
    assert [(rep.og_id, rep.gene_id) for rep in reps if rep.og_id == "OG0001"] == [
        ("OG0001", "A2"),
        ("OG0001", "A1"),
    ]
    assert protein_map["A2"].header == "0_1"
    assert set(missing["gene_id"]) == {"A3", "B3"}


def test_mmseqs_parser_filters_and_aggregates_edges(tmp_path: Path):
    hits = tmp_path / "hits.tsv"
    hits.write_text(
        "OG0001|A2\tOG0002|A3\t1e-20\t80\t0.8\t0.7\t100\t100\n"
        "OG0002|A3\tOG0001|A1\t1e-10\t70\t80\t70\t100\t100\n"
        "OG0001|A2\tOG0001|B1\t1e-20\t500\t1\t1\t100\t100\n"
        "OG0001|A2\tOG0003|B3\t1e-20\t40\t0.8\t0.8\t100\t100\n",
        encoding="utf-8",
    )

    parsed = parse_mmseqs_hits(hits, bitscore_min=50.0)
    links = aggregate_og_links(parsed)

    assert len(parsed) == 2
    row = links.iloc[0]
    assert row["query_og"] == "OG0001"
    assert row["target_og"] == "OG0002"
    assert row["weight"] == 0.8
    assert row["max_bitscore"] == 80.0


def test_mmseqs_parser_handles_empty_no_hit_output(tmp_path: Path):
    hits = tmp_path / "hits.tsv"
    hits.write_text("", encoding="utf-8")

    parsed = parse_mmseqs_hits(hits)
    links = aggregate_og_links(parsed)

    assert parsed.empty
    assert list(links.columns) == [
        "query_og",
        "target_og",
        "weight",
        "max_bitscore",
        "best_query",
        "best_target",
        "evalue",
        "query_coverage",
        "target_coverage",
    ]


def test_meta_feature_matrices_include_presence_copy_and_diversity(tmp_path: Path):
    results = _write_orthofinder_fixture(tmp_path)
    links = pd.DataFrame(
        {
            "query_og": ["OG0001", "OG0002"],
            "target_og": ["OG0002", "OG0003"],
            "weight": [0.8, 0.6],
        }
    )
    clusters = [["OG0001", "OG0002"], ["OG0003"]]
    meta_families = tmp_path / "og_meta_families.tsv"
    write_meta_family_table(
        clusters=clusters,
        links=links,
        out=meta_families,
        include_singletons=False,
    )

    outputs = make_meta_feature_matrices(
        orthofinder=results,
        meta_families=meta_families,
        out=tmp_path / "meta_features",
    )

    presence = pd.read_csv(outputs["meta_family_presence_matrix"], sep="\t")
    copy = pd.read_csv(outputs["meta_family_copy_burden_matrix"], sep="\t")
    diversity = pd.read_csv(outputs["meta_family_diversity_matrix"], sep="\t")
    metadata = pd.read_csv(outputs["meta_family_presence_metadata"], sep="\t")

    assert presence.loc[0, ["SpA", "SpB", "SpC"]].tolist() == [1, 1, 1]
    assert copy.loc[0, ["SpA", "SpB", "SpC"]].tolist() == [3, 2, 1]
    assert diversity.loc[0, ["SpA", "SpB", "SpC"]].tolist() == [2, 2, 1]
    assert metadata.loc[0, "feature_type"] == "meta_family_presence"
    assert metadata.loc[0, "member_ogs"] == "OG0001;OG0002"


def test_meta_feature_matrices_can_use_count_matrix_cache(tmp_path: Path):
    results = _write_orthofinder_fixture(tmp_path)
    counts = results / "Orthogroups" / "Orthogroups.GeneCount.tsv"
    cache = tmp_path / "counts.cache"
    build_matrix_cache(counts, cache, ["SpA", "SpB", "SpC"], chunksize=1)
    meta_families = tmp_path / "families.tsv"
    pd.DataFrame(
        {
            "meta_family_id": ["MF0000001"],
            "member_ogs": ["OG0001;OG0003"],
            "n_member_ogs": [2],
            "n_edges": [1],
            "mean_edge_weight": [0.5],
            "max_edge_weight": [0.5],
            "clustering_inflation": [2.0],
        }
    ).to_csv(meta_families, sep="\t", index=False)

    outputs = make_meta_feature_matrices(
        orthofinder=results,
        meta_families=meta_families,
        out=tmp_path / "meta_features",
        count_matrix_cache=cache,
    )

    copy = pd.read_csv(outputs["meta_family_copy_burden_matrix"], sep="\t")
    diversity = pd.read_csv(outputs["meta_family_diversity_matrix"], sep="\t")
    assert copy.loc[0, ["SpA", "SpB", "SpC"]].tolist() == [2, 2, 1]
    assert diversity.loc[0, ["SpA", "SpB", "SpC"]].tolist() == [1, 2, 1]


def test_meta_family_table_summarizes_edges_once_per_cluster(tmp_path: Path):
    links = pd.DataFrame(
        {
            "query_og": ["OG0001", "OG0002", "OG0003", "OG0001"],
            "target_og": ["OG0002", "OG0003", "OG0004", "OG0002"],
            "weight": [0.8, 0.6, 0.2, 0.9],
        }
    )
    clusters = [["OG0001", "OG0002", "OG0003"], ["OG0002", "OG0003", "OG0004"]]
    out = tmp_path / "meta_families.tsv"

    write_meta_family_table(clusters=clusters, links=links, out=out)

    result = pd.read_csv(out, sep="\t")
    assert result["n_edges"].tolist() == [2, 2]
    assert result["max_edge_weight"].tolist() == [0.9, 0.6]
    assert result["mean_edge_weight"].round(6).tolist() == [0.75, 0.4]


def test_meta_family_feature_types_have_single_expected_mode():
    assert [
        x[0] for x in mode_specs_for_feature([0, 1, 2], "meta_family_presence")
    ] == ["meta_family_presence"]
    assert [
        x[0] for x in mode_specs_for_feature([0, 1, 2], "meta_family_copy_burden")
    ] == ["meta_family_copy_burden"]
    assert [
        x[0] for x in mode_specs_for_feature([0, 1, 2], "meta_family_diversity")
    ] == ["meta_family_diversity"]


def test_meta_family_cli_with_fake_external_tools(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    results = _write_orthofinder_fixture(tmp_path)
    proteins = tmp_path / "proteins.faa"
    _write_proteins(proteins)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mmseqs = bin_dir / "mmseqs"
    mmseqs.write_text(
        "#!/usr/bin/env bash\n"
        "cat > \"$4\" <<'EOF'\n"
        "OG0001|A2\tOG0002|A3\t1e-20\t80\t0.8\t0.8\t100\t100\n"
        "OG0002|A3\tOG0003|B3\t1e-20\t70\t0.8\t0.8\t100\t100\n"
        "EOF\n",
        encoding="utf-8",
    )
    mcl = bin_dir / "mcl"
    mcl.write_text(
        "#!/usr/bin/env bash\n"
        "out=''\n"
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = \'-o\' ]; then shift; out="$1"; fi\n'
        "  shift\n"
        "done\n"
        "printf 'OG0001 OG0002\\nOG0003\\n' > \"$out\"\n",
        encoding="utf-8",
    )
    mmseqs.chmod(0o755)
    mcl.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{tmp_path}:{os.environ.get('PATH', '')}")

    reps = tmp_path / "og_reps.faa"
    tools.main(
        [
            "make-og-reps",
            "--orthofinder",
            str(results),
            "--proteins",
            str(proteins),
            "--out",
            str(reps),
        ]
    )
    links = tmp_path / "links.tsv"
    tools.main(
        [
            "build-og-links",
            "--og-reps",
            str(reps),
            "--out",
            str(links),
        ]
    )
    families = tmp_path / "families.tsv"
    tools.main(
        [
            "cluster-og-links",
            "--links",
            str(links),
            "--out",
            str(families),
        ]
    )
    tools.main(
        [
            "make-meta-features",
            "--orthofinder",
            str(results),
            "--meta-families",
            str(families),
            "--out",
            str(tmp_path / "meta_features"),
        ]
    )

    out = capsys.readouterr().out
    assert "Wrote OG representatives" in out
    assert "Wrote OG links" in out
    assert "Wrote OG meta-families" in out
    assert (tmp_path / "meta_features" / "meta_family_presence.tsv").exists()


def test_scan_wrapper_dry_run_passes_feature_type_without_metadata_sidecar(
    tmp_path: Path, capsys
):
    matrix = tmp_path / "meta_family_presence.tsv"
    matrix.write_text("feature_id\tSpA\tSpB\nMF0000001\t1\t0\n", encoding="utf-8")
    tools.main(
        [
            "scan",
            "--prep-npz",
            str(tmp_path / "prep.npz"),
            "--feature-matrix",
            str(matrix),
            "--feature-type",
            "meta_family_presence",
            "--matrix-cache",
            str(tmp_path / "features.cache"),
            "--matrix-read-batch-size",
            "7",
            "--solver-backend",
            "pc_ridge",
            "--out-csv",
            str(tmp_path / "stats.csv"),
            "--out-meta",
            str(tmp_path / "solver_meta.json"),
            "--dry-run",
        ]
    )

    out = capsys.readouterr().out
    assert "Dry run: would run ridge solver" in out
    assert "--feature-type meta_family_presence" in out
    assert "--matrix-cache" in out
    assert "--matrix-read-batch-size 7" in out
    assert "--solver-backend pc_ridge" in out
    assert not (tmp_path / "stats.feature_metadata.tsv").exists()
