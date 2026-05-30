from pathlib import Path

import pandas as pd

from scripts.summarize_candidates import (
    build_parser,
    choose_rich_candidates_path,
    load_summary_tables,
    main,
    write_summary_tables,
)


def test_choose_rich_candidates_path_prefers_existing_rich_file(tmp_path: Path):
    rich = tmp_path / "rich.csv"
    simple = tmp_path / "simple.csv"
    rich.write_text("orthogroup_id\nOG1\n", encoding="utf-8")

    assert choose_rich_candidates_path(rich, simple) == rich


def test_choose_rich_candidates_path_falls_back_to_simple_file(tmp_path: Path):
    rich = tmp_path / "missing_rich.csv"
    simple = tmp_path / "simple.csv"

    assert choose_rich_candidates_path(rich, simple) == simple


def test_load_summary_tables_uses_rich_when_present(tmp_path: Path):
    genome = tmp_path / "genome.csv"
    simple = tmp_path / "simple.csv"
    rich = tmp_path / "rich.csv"
    pd.DataFrame({"orthogroup_id": ["OG0"]}).to_csv(genome, index=False)
    pd.DataFrame({"orthogroup_id": ["OG_simple"]}).to_csv(simple, index=False)
    pd.DataFrame({"orthogroup_id": ["OG_rich"]}).to_csv(rich, index=False)

    gw, candidates = load_summary_tables(genome, simple, rich)

    assert gw["orthogroup_id"].tolist() == ["OG0"]
    assert candidates["orthogroup_id"].tolist() == ["OG_rich"]


def test_load_summary_tables_uses_simple_when_rich_missing(tmp_path: Path):
    genome = tmp_path / "genome.csv"
    simple = tmp_path / "simple.csv"
    rich = tmp_path / "rich.csv"
    pd.DataFrame({"orthogroup_id": ["OG0"]}).to_csv(genome, index=False)
    pd.DataFrame({"orthogroup_id": ["OG_simple"]}).to_csv(simple, index=False)

    _gw, candidates = load_summary_tables(genome, simple, rich)

    assert candidates["orthogroup_id"].tolist() == ["OG_simple"]


def test_write_summary_tables_creates_expected_outputs(tmp_path: Path):
    gw = pd.DataFrame({"orthogroup_id": ["OG1"], "p": [0.1]})
    rich = pd.DataFrame({"orthogroup_id": ["OG2"], "annotation": ["x"]})
    out_dir = tmp_path / "nested" / "summary"

    outputs = write_summary_tables(gw, rich, out_dir)

    assert set(outputs) == {"genome_wide", "top_candidates_rich"}
    assert pd.read_csv(outputs["genome_wide"])["orthogroup_id"].tolist() == ["OG1"]
    assert pd.read_csv(outputs["top_candidates_rich"])["orthogroup_id"].tolist() == [
        "OG2"
    ]


def test_main_writes_summaries_and_reports_output_dir(tmp_path: Path, capsys):
    genome = tmp_path / "genome.csv"
    simple = tmp_path / "simple.csv"
    out_dir = tmp_path / "summary"
    pd.DataFrame({"orthogroup_id": ["OG1"]}).to_csv(genome, index=False)
    pd.DataFrame({"orthogroup_id": ["OG2"]}).to_csv(simple, index=False)
    args = build_parser().parse_args(
        [
            "--genome-wide",
            str(genome),
            "--top-simple",
            str(simple),
            "--out-dir",
            str(out_dir),
        ]
    )

    main(args)

    assert pd.read_csv(out_dir / "top_candidates_rich.csv")[
        "orthogroup_id"
    ].tolist() == ["OG2"]
    assert f"Wrote summaries to {out_dir}" in capsys.readouterr().out
