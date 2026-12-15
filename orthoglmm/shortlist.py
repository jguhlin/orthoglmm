"""Exploratory feature and family reports from one trait's fitted scores."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pandas.io.common import get_handle


def ranked_views(table):
    keys = ["orthogroup_id", "test_mode"]
    if table[keys].isna().any().any() or table.duplicated(keys).any():
        raise ValueError("Expected one identified row per feature and test mode")
    table = table.copy()
    table["z_score"] = pd.to_numeric(table.z_score, errors="coerce")
    eligible = np.isfinite(table.z_score)
    if "solver_testable" in table:
        eligible &= table.solver_testable.astype(str).str.lower().isin(["true", "1", "1.0"])
    table = table.loc[eligible].copy()
    table["abs_z"] = table.z_score.abs()
    parent = table.get("parent_orthogroup_id", table.orthogroup_id)
    table["family_id"] = parent.replace(["", "nan", "None"], pd.NA).fillna(table.orthogroup_id)
    table.sort_values(["abs_z", *keys], ascending=[False, True, True], inplace=True)
    views = {}
    for name, rows in (("features", table), ("families", table.drop_duplicates("family_id"))):
        rows = rows.copy()
        for method in ("min", "max"):
            rows["tie_" + method] = rows.abs_z.rank(method=method, ascending=False).astype(int)
        rows = rows.head(1000).copy()
        rows["rank"] = np.arange(1, len(rows)+1)
        views[name] = rows
    return views


COUNTS = ["positive_carriers", "positive_taxa", "negative_carriers", "negative_taxa"]


def _matrix_reader(stream, sep):
    if sep == "auto":
        first_line = stream.readline()
        if not first_line.strip():
            raise ValueError("Feature matrix is empty")
        try:
            sep = csv.Sniffer().sniff(first_line, delimiters=",\t;").delimiter
        except csv.Error as exc:
            raise ValueError("Cannot detect feature matrix delimiter") from exc
        stream.seek(0)
    reader = csv.reader(stream, delimiter=sep.replace("\\t", "\t"))
    header = next(reader, None)
    if not header:
        raise ValueError("Feature matrix is empty")
    if len(set(header)) != len(header):
        raise ValueError("Duplicate feature matrix columns")
    return reader, header


def _selected_presence(row, indices, width, seen):
    feature = row[0]
    if feature in seen or len(row) != width:
        raise ValueError(f"Duplicate or malformed matrix row {feature}")
    try:
        values = np.array([float(row[i]) for i in indices])
    except ValueError as exc:
        raise ValueError(f"Invalid counts for {feature}") from exc
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid counts for {feature}")
    return values > 0


def carrier_counts(matrix, prep_path, sep, wanted):
    with np.load(prep_path, allow_pickle=True) as prep:
        species = list(map(str, prep["species_list"]))
        y = prep["phenotype"].reshape(-1)
    if len(set(species)) != len(species) or len(y) != len(species):
        raise ValueError("Invalid prep species alignment")
    result = {}
    if not np.isin(y, [0, 1]).all():
        return result
    with get_handle(matrix, "r", compression="infer") as handles:
        reader, header = _matrix_reader(handles.handle, sep)
        if set(species).difference(header[1:]):
            return result
        indices = [header.index(s) for s in species]
        for row in reader:
            if not row or row[0] not in wanted:
                continue
            present = _selected_presence(row, indices, len(header), result)
            result[row[0]] = [sum(present & (y == 1)), sum(y == 1),
                              sum(present & (y == 0)), sum(y == 0)]
    return result


def cmd_shortlist(args):
    path = Path(args.results)
    if bool(args.prep_npz) != bool(args.feature_matrix):
        raise ValueError("Supply --prep-npz and --feature-matrix together")
    wanted_columns = {"orthogroup_id", "test_mode", "z_score", "solver_testable",
                      "parent_orthogroup_id", "feature_type", "trait_origins_covered",
                      "trait_origins_with_gain"}
    if path.suffix == ".parquet":
        columns = wanted_columns.intersection(pq.ParquetFile(path).schema_arrow.names)
        table = pd.read_parquet(path, columns=sorted(columns))
    else:
        table = pd.read_csv(path, sep="\t" if ".tsv" in path.suffixes else ",",
                            usecols=wanted_columns.__contains__,
                            dtype={"orthogroup_id": str, "test_mode": str})
    views = ranked_views(table)
    wanted = set().union(*(r.orthogroup_id for r in views.values()))
    counts = carrier_counts(args.feature_matrix, args.prep_npz, args.feature_matrix_sep,
                            wanted) if args.prep_npz else {}
    evidence = pd.DataFrame.from_dict(counts, orient="index", columns=COUNTS).astype("Int64")
    columns = ["rank", "tie_min", "tie_max", "orthogroup_id", "test_mode", "family_id",
               "feature_type", "z_score", "abs_z", *COUNTS, "trait_origins_covered",
               "trait_origins_with_gain"]
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as staging:
        for name, rows in views.items():
            report = rows.join(evidence, on="orthogroup_id").reindex(columns=columns)
            for k in (100, 1000):
                report.head(k).to_csv(Path(staging)/f"shortlist_{name}_top{k}.tsv",
                                      sep="\t", index=False, na_rep="NA")
        for file in Path(staging).iterdir():
            file.replace(out/file.name)
