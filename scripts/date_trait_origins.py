"""CLI for dating trait origins on phylogenetic trees.

This script estimates when traits first appeared on phylogenetic trees,
using node age calculation and ancestral state reconstruction.

Input:
- Species tree in Newick format
- Trait mapping (species -> trait values)
- Optional fossil calibrations (node -> ages in MYA)

Output:
- Trait origin node and age
- Ancestral state reconstructions
- Summary statistics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from orthoglmm.dating import (
    date_trait_origin,
    DatingResult,
)


def _detect_table_sep(path: Path) -> str:
    """Return the expected delimiter for a small CSV/TSV-style input."""
    return "\t" if path.suffix in {".tsv", ".txt"} else ","


def load_trait_mapping(
    trait_file: str, trait_column: str | None = None
) -> dict[str, float]:
    """Load trait mapping from CSV or TSV file.

    Parameters
    ----------
    trait_file : str
        Path to trait file (CSV/TSV).
    trait_column : str, optional
        Name of column containing trait values.
        If not provided, uses the second column.

    Returns
    -------
    dict
        Mapping from species names to trait values.
    """
    path = Path(trait_file)
    if not path.exists():
        raise FileNotFoundError(f"Trait file not found: {trait_file}")

    # Read file
    df = pd.read_csv(path, sep=_detect_table_sep(path))

    # Determine columns
    if len(df.columns) < 2:
        raise ValueError(f"Trait file must have at least 2 columns: {trait_file}")

    species_col = df.columns[0]
    if trait_column is None:
        trait_col = df.columns[1]
    else:
        if trait_column not in df.columns:
            raise ValueError(f"Trait column '{trait_column}' not found in {trait_file}")
        trait_col = trait_column

    # Create mapping
    trait_map = dict(zip(df[species_col].astype(str), df[trait_col]))

    return trait_map


def load_calibrations(cal_file: str) -> dict[str, float]:
    """Load fossil calibrations from JSON or CSV file.

    Parameters
    ----------
    cal_file : str
        Path to calibrations file.

    Returns
    -------
    dict
        Mapping from node labels to ages in MYA.
    """
    path = Path(cal_file)
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {cal_file}")

    if path.suffix == ".json":
        with open(path, "r") as f:
            calibrations = json.load(f)
    else:
        df = pd.read_csv(path, sep=_detect_table_sep(path))

        if len(df.columns) < 2:
            raise ValueError(
                f"Calibration file must have at least 2 columns: {cal_file}"
            )

        calibrations = dict(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(float)))

    return calibrations


def trait_species_count(
    trait_map: dict[str, float],
    *,
    threshold: float = 0.5,
) -> tuple[int, int]:
    """Count trait-positive and total species from a species-to-trait map."""
    return sum(1 for value in trait_map.values() if float(value) > threshold), len(
        trait_map
    )


def dating_result_payload(result: DatingResult) -> dict[str, object]:
    """Convert a dating result to the stable JSON output payload."""
    return {
        "origin_node": result.origin_node,
        "origin_age": float(result.origin_age),
        "origin_age_unit": result.origin_age_unit,
        "n_species_with_trait": result.n_species_with_trait,
        "n_species_total": result.n_species_total,
        "species_in_clade": sorted(result.species_in_clade),
        "calibration_info": result.calibration_info,
    }


def _format_state_value(state: object) -> str:
    """Format an ancestral-state value for text or CSV output."""
    if isinstance(state, list):
        return ",".join(map(str, state))
    return str(state)


def _format_optional_float(value: object, digits: int) -> str:
    """Format numeric metadata while preserving missing values as N/A."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def ancestral_state_rows(result: DatingResult) -> list[dict[str, object]]:
    """Convert reconstructed ancestral states to CSV-ready rows."""
    rows = []
    for node_id, state_info in result.ancestral_states.items():
        state = state_info["state"]
        rows.append(
            {
                "node": node_id,
                "state": _format_state_value(state),
                "certainty": (
                    0.0 if isinstance(state, list) else state_info.get("certainty", 1.0)
                ),
            }
        )
    return rows


def write_dating_outputs(
    result: DatingResult,
    output: str | Path,
    *,
    save_ancestral: bool = False,
) -> dict[str, Path]:
    """Write dating outputs and return the paths that were created."""
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    json_path = out_path.with_suffix(".json")
    with json_path.open("w") as f:
        json.dump(dating_result_payload(result), f, indent=2)

    written = {"json": json_path}
    if save_ancestral:
        ancestral_path = out_path.parent / f"{out_path.stem}_ancestral.csv"
        pd.DataFrame(ancestral_state_rows(result)).to_csv(ancestral_path, index=False)
        written["ancestral"] = ancestral_path

    return written


def _load_dating_inputs(
    args: argparse.Namespace,
) -> tuple[dict[str, float], dict[str, float] | None]:
    print(f"Loading trait mapping from: {args.trait_file}")
    trait_map = load_trait_mapping(args.trait_file, args.trait_column)
    print(f"  Loaded {len(trait_map)} species")

    n_with_trait, n_total = trait_species_count(trait_map)
    print(f"  Species with trait: {n_with_trait}/{n_total}")

    calibrations = None
    if args.calibrations:
        print(f"Loading fossil calibrations from: {args.calibrations}")
        calibrations = load_calibrations(args.calibrations)
        print(f"  Loaded {len(calibrations)} calibration points")
    return trait_map, calibrations


def _print_run_header(args: argparse.Namespace, calibrations: dict | None) -> None:
    print(f"\nRunning dating analysis on tree: {args.tree}")
    print(f"  Method: {args.method}")
    print(f"  Age unit: {'MYA (absolute)' if calibrations else 'relative'}")


def _print_result_summary(result: DatingResult) -> None:
    print(f"\n{'='*60}")
    print("TRAIT ORIGIN RESULTS")
    print(f"{'='*60}")

    print("\nOrigin Information:")
    print(f"  Origin node: {result.origin_node}")
    print(f"  Origin age: {result.origin_age:.2f} {result.origin_age_unit}")
    print(f"  Species in originating clade: {len(result.species_in_clade)}")
    print(
        f"  Species with trait: {result.n_species_with_trait}/{result.n_species_total}"
    )
    _print_origin_clade(result)
    _print_calibration_info(result)


def _print_origin_clade(result: DatingResult) -> None:
    if not result.species_in_clade:
        return
    print("\n  Species in clade:")
    for species in sorted(result.species_in_clade):
        print(f"    - {species}")


def _print_calibration_info(result: DatingResult) -> None:
    if not result.calibration_info:
        return
    print("\nCalibration Information:")
    print(
        f"  Number of calibration points: {result.calibration_info.get('n_calibrations', 'N/A')}"
    )
    r_squared = _format_optional_float(
        result.calibration_info.get("r_squared"),
        digits=3,
    )
    slope = _format_optional_float(result.calibration_info.get("slope"), digits=2)
    intercept = _format_optional_float(
        result.calibration_info.get("intercept"),
        digits=2,
    )
    print(f"  R²: {r_squared}")
    print(f"  Scaling: age = {slope} * distance + {intercept}")


def _print_ancestral_states(result: DatingResult, trait_map: dict[str, float]) -> None:
    print("\nAncestral States (internal nodes):")
    for node_id, state_info in sorted(result.ancestral_states.items()):
        if not _should_print_ancestral_node(node_id, trait_map):
            continue
        print(f"  {node_id}: {_ancestral_state_display(state_info['state'])}")


def _should_print_ancestral_node(node_id: str, trait_map: dict[str, float]) -> bool:
    return node_id.startswith("internal") or node_id not in trait_map


def _ancestral_state_display(state: object) -> str:
    if isinstance(state, list):
        return f"[{','.join(map(str, state))}]"
    return _format_state_value(state)


def _print_saved_outputs(
    written_paths: dict[str, Path], *, save_ancestral: bool
) -> None:
    print(f"\nSaved results to: {written_paths['json']}")
    if save_ancestral:
        print(f"Saved ancestral states to: {written_paths['ancestral']}")


def _print_completion_banner() -> None:
    print(f"\n{'='*60}")
    print("Dating analysis complete!")
    print(f"{'='*60}")


def main(args: argparse.Namespace) -> None:
    """Main entry point for dating CLI."""

    trait_map, calibrations = _load_dating_inputs(args)
    _print_run_header(args, calibrations)
    result = date_trait_origin(
        tree_newick=args.tree,
        trait_map=trait_map,
        calibration_dict=calibrations,
        method=args.method,
    )
    _print_result_summary(result)
    if args.show_ancestral:
        _print_ancestral_states(result, trait_map)
    written_paths = write_dating_outputs(
        result,
        args.output,
        save_ancestral=args.save_ancestral,
    )
    _print_saved_outputs(written_paths, save_ancestral=args.save_ancestral)
    _print_completion_banner()


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for dating CLI."""
    p = argparse.ArgumentParser(
        description="Date trait origins on phylogenetic trees",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--tree", required=True, help="Species tree in Newick format")
    p.add_argument(
        "--trait-file",
        required=True,
        help="Trait mapping file (CSV/TSV with species and trait columns)",
    )
    p.add_argument(
        "--trait-column",
        default=None,
        help="Name of trait column (uses second column if not specified)",
    )
    p.add_argument(
        "--calibrations",
        default=None,
        help="Fossil calibrations file (JSON or CSV with node->age mapping)",
    )
    p.add_argument(
        "--method",
        choices=["fitch", "ml"],
        default="fitch",
        help="Ancestral state reconstruction method",
    )
    p.add_argument(
        "--output",
        default="trait_origins.json",
        help="Output path for results (JSON format)",
    )
    p.add_argument(
        "--save-ancestral",
        action="store_true",
        help="Save ancestral states to CSV",
    )
    p.add_argument(
        "--show-ancestral",
        action="store_true",
        help="Print ancestral states to stdout",
    )

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
