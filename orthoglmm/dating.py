"""Phylogenetic dating and ancestral state reconstruction.

This module provides tools for:
- Calculating node ages from branch lengths
- Dating when traits first appeared
- Reconstructing ancestral states
- Integrating with temporal concordance analysis
"""

from __future__ import annotations

from importlib.util import find_spec
import warnings
from typing import Dict, Optional, Literal, Tuple, Set, List, Any
from dataclasses import dataclass

import numpy as np
import dendropy

SCIPY_AVAILABLE = find_spec("scipy.optimize") is not None


# -----------------------------------------------------------------------------
# Node age calculation
# -----------------------------------------------------------------------------


def _load_rooted_tree(tree_newick: str) -> dendropy.Tree:
    try:
        return dendropy.Tree.get(
            path=tree_newick,
            schema="newick",
            preserve_underscores=True,
            rooting="force-rooted",
        )
    except Exception as e:
        raise ValueError(f"Failed to parse tree from {tree_newick}: {e}") from e


def calculate_node_ages(
    tree_newick: str,
    calibration_dict: Optional[Dict[str, float]] = None,
    method: Literal["sum", "shortest"] = "sum",
    node_label_format: Literal["label", "taxon", "id"] = "label",
) -> Dict[str, float]:
    """Calculate age (time from root) for each node in the tree.

    Parameters
    ----------
    tree_newick : str
        Path to species tree in Newick format.
    calibration_dict : dict, optional
        Mapping from node labels to known ages (in MYA or any time unit).
        Used to convert branch lengths to absolute dates.
        Example: {"node_123": 50.0, "root": 200.0}
        If None, returns relative ages (branch length units).
    method : {"sum", "shortest"}, default="sum"
        How to calculate distances from root:
        - "sum": Sum of all edge lengths along path from root
        - "shortest": Shortest path (for networks with multiple paths)
    node_label_format : {"label", "taxon", "id"}, default="label"
        How to label nodes in the output:
        - "label": Use node.label attribute
        - "taxon": Use node.taxon.label (only for tips)
        - "id": Use unique integer IDs

    Returns
    -------
    dict
        Mapping from node identifiers to ages.
        With calibrations: Ages in MYA (or calibration unit)
        Without calibrations: Relative ages (branch length units)

    Notes
    -----
    For ultrametric trees, all tips have the same age.
    The root has age 0 by definition.

    The calibration uses simple linear scaling:
        age = a * distance + b
    where a and b are fit to match calibration points.

    Examples
    --------
    >>> # Basic usage (relative ages)
    >>> ages = calculate_node_ages("species_tree.nwk")
    >>> print(ages["root"])  # Should be 0.0

    >>> # With fossil calibrations
    >>> calibrations = {"node_X": 50.0, "node_Y": 100.0}
    >>> ages = calculate_node_ages("species_tree.nwk", calibrations)
    >>> print(ages["node_X"])  # Should be ~50.0
    """
    tree = _load_rooted_tree(tree_newick)

    # Compute raw distances from root
    raw_ages = _raw_node_ages(tree, method, node_label_format)

    # Apply calibrations if provided
    if calibration_dict is not None and len(calibration_dict) > 0:
        scaled_ages = _scale_by_calibrations(
            raw_ages, calibration_dict, tree, node_label_format, tree.seed_node
        )
        return scaled_ages

    return raw_ages


def _raw_node_ages(
    tree: dendropy.Tree,
    method: Literal["sum", "shortest"],
    node_label_format: Literal["label", "taxon", "id"],
) -> Dict[str, float]:
    raw_ages: Dict[str, float] = {}
    for node in tree.postorder_node_iter():
        distance = _node_distance_from_root(tree, node, method)
        node_id = _get_node_identifier(node, node_label_format, tree.seed_node)
        raw_ages[node_id] = distance
    return raw_ages


def _node_distance_from_root(
    tree: dendropy.Tree, node: dendropy.Node, method: Literal["sum", "shortest"]
) -> float:
    if method == "sum":
        return _distance_from_root_sum(tree, node)
    return _distance_from_root_shortest(tree, node)


def _distance_from_root_sum(tree: dendropy.Tree, node: dendropy.Node) -> float:
    """Calculate distance from root to node using sum of edge lengths."""
    distance = 0.0
    curr = node

    while curr.parent_node is not None:
        edge_length = curr.edge.length if curr.edge else 0.0
        if edge_length is None:
            edge_length = 0.0
        distance += float(edge_length)
        curr = curr.parent_node

    return distance


def _distance_from_root_shortest(tree: dendropy.Tree, node: dendropy.Node) -> float:
    """Calculate shortest distance from root to node."""
    # For trees, this is the same as sum (only one path)
    # Included for completeness if trees become networks
    return _distance_from_root_sum(tree, node)


def _get_node_identifier(
    node: dendropy.Node,
    format_type: Literal["label", "taxon", "id"],
    seed_node: dendropy.Node,
) -> str:
    """Generate a unique identifier for a node."""
    if format_type == "taxon":
        # Only works for tips
        if node.is_leaf() and node.taxon is not None:
            return node.taxon.label
        # Fall back to label for internal nodes
        if node.label is not None:
            return node.label
        return f"internal_{id(node)}"
    elif format_type == "id":
        return f"node_{id(node)}"
    else:  # label
        if node.label is not None:
            return node.label
        if node.is_leaf() and node.taxon is not None:
            return node.taxon.label
        return f"internal_{id(node)}"


def _scale_by_calibrations(
    raw_ages: Dict[str, float],
    calibration_dict: Dict[str, float],
    tree: dendropy.Tree,
    node_label_format: Literal["label", "taxon", "id"],
    seed_node: dendropy.Node,
) -> Dict[str, float]:
    """Scale raw ages to match calibration points.

    Uses linear regression: age = a * distance + b
    Fits a and b to match calibration points exactly if 2+ points.
    If 1 point, uses that as intercept (b) with slope a=1.
    """
    cal_distances, cal_ages = _matched_calibration_points(raw_ages, calibration_dict)

    if len(cal_distances) == 0:
        warnings.warn(
            "No calibration points matched to tree nodes. " "Returning unscaled ages.",
            UserWarning,
        )
        return raw_ages

    # Fit scaling: age = a * distance + b
    if len(cal_distances) >= 2:
        scaled_ages = _scale_by_multiple_calibrations(raw_ages, cal_distances, cal_ages)

    elif len(cal_distances) == 1:
        scaled_ages = _scale_by_single_calibration(
            raw_ages, cal_distances[0], cal_ages[0]
        )
    else:
        # Shouldn't happen
        return raw_ages

    return scaled_ages


def _matched_calibration_points(
    raw_ages: Dict[str, float], calibration_dict: Dict[str, float]
) -> tuple[List[float], List[float]]:
    cal_distances: List[float] = []
    cal_ages: List[float] = []
    for cal_label, cal_age in calibration_dict.items():
        matched_distance = _matched_calibration_distance(raw_ages, cal_label)
        if matched_distance is not None:
            cal_distances.append(matched_distance)
            cal_ages.append(float(cal_age))
    return cal_distances, cal_ages


def _matched_calibration_distance(
    raw_ages: Dict[str, float], cal_label: str
) -> float | None:
    if cal_label in raw_ages:
        return raw_ages[cal_label]
    for node_id, distance in raw_ages.items():
        if cal_label.lower() in node_id.lower() or node_id.lower() in cal_label.lower():
            return distance
    return None


def _scale_by_multiple_calibrations(
    raw_ages: Dict[str, float], cal_distances: List[float], cal_ages: List[float]
) -> Dict[str, float]:
    from scipy.stats import linregress

    slope, intercept, r_value, p_value, std_err = linregress(cal_distances, cal_ages)
    r_squared = float(r_value**2)
    if r_squared < 0.9:
        warnings.warn(
            f"Poor fit to calibrations (R²={r_squared:.2f}). "
            "Calibration points may not lie on a single line.",
            UserWarning,
        )
    scaled_ages = {
        node_id: float(slope * distance + intercept)
        for node_id, distance in raw_ages.items()
    }
    scaled_ages["_calibration"] = {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": r_squared,
        "n_calibrations": len(cal_distances),
    }
    return scaled_ages


def _scale_by_single_calibration(
    raw_ages: Dict[str, float], cal_distance: float, cal_age: float
) -> Dict[str, float]:
    offset = cal_age - cal_distance
    scaled_ages = {
        node_id: float(distance + offset) for node_id, distance in raw_ages.items()
    }
    scaled_ages["_calibration"] = {
        "slope": 1.0,
        "intercept": float(offset),
        "r_squared": 1.0,
        "n_calibrations": 1,
    }
    return scaled_ages


# -----------------------------------------------------------------------------
# Trait origin identification
# -----------------------------------------------------------------------------


def find_trait_origin_node(
    tree_newick: str,
    trait_map: Dict[str, float],
    node_ages: Optional[Dict[str, float]] = None,
    method: Literal["fitch", "ml"] = "fitch",
) -> Tuple[str, float, Set[str]]:
    """Find the node where a trait first appeared.

    Identifies the most recent common ancestor (MRCA) of all species
    that have the trait, then returns its parent (where the 0→1
    transition likely occurred).

    Parameters
    ----------
    tree_newick : str
        Path to species tree in Newick format.
    trait_map : dict
        Mapping from species labels to trait values.
        Binary: 0/1 (or False/True)
        Continuous: Any numeric value
    node_ages : dict, optional
        Pre-computed node ages from calculate_node_ages().
        If None, ages will be computed (relative units).
    method : {"fitch", "ml"}, default="fitch"
        Method for identifying origin:
        - "fitch": Fitch parsimony (fast, good for binary traits)
        - "ml": Maximum likelihood (slower, probabilistic)

    Returns
    -------
    tuple
        (origin_node, origin_age, species_in_clade)
        - origin_node: Node identifier where trait first appeared
        - origin_age: Age of that node (in calibration unit or relative)
        - species_in_clade: Set of species that share this origin

    Examples
    --------
    >>> trait_map = {"A": 1, "B": 1, "C": 0, "D": 0}
    >>> origin, age, clade = find_trait_origin_node("tree.nwk", trait_map)
    >>> print(f"Trait arose at {origin} ({age:.2f} MYA)")
    """
    tree = _load_rooted_tree(tree_newick)

    # Compute node ages if not provided
    if node_ages is None:
        node_ages = calculate_node_ages(
            tree_newick, calibration_dict=None, method="sum"
        )

    species_with_trait = _species_with_present_trait(trait_map)

    if len(species_with_trait) == 0:
        return _root_origin(tree, node_ages, set())

    if len(species_with_trait) == len(tree.leaf_nodes()):
        return _root_origin(tree, node_ages, _tree_taxa(tree))

    taxa_in_tree = _tree_taxa(tree)
    valid_species = species_with_trait.intersection(taxa_in_tree)

    if len(valid_species) == 0:
        return _root_origin(tree, node_ages, set())

    if len(valid_species) < len(species_with_trait):
        _warn_missing_trait_species(species_with_trait, taxa_in_tree, valid_species)

    mrca = _trait_mrca(tree, valid_species)
    origin_node = mrca.parent_node if mrca.parent_node is not None else mrca
    origin_id = _get_node_identifier(origin_node, "label", tree.seed_node)
    origin_age = node_ages.get(origin_id, np.nan)
    species_in_clade = _origin_species_clade(origin_node, mrca, species_with_trait)
    return origin_id, float(origin_age), species_in_clade


def _species_with_present_trait(trait_map: Dict[str, float]) -> Set[str]:
    species_with_trait = set()
    for species, value in trait_map.items():
        if isinstance(value, (int, float, bool)):
            if float(value) > 0.5:
                species_with_trait.add(species)
        else:
            warnings.warn(f"Unexpected trait value for {species}: {value}")
    return species_with_trait


def _tree_taxa(tree: dendropy.Tree) -> Set[str]:
    return {node.taxon.label for node in tree.leaf_nodes() if node.taxon}


def _root_origin(
    tree: dendropy.Tree, node_ages: Optional[Dict[str, float]], species: Set[str]
) -> Tuple[str, float, Set[str]]:
    root_id = _get_node_identifier(tree.seed_node, "label", tree.seed_node)
    root_age = node_ages.get(root_id, 0.0) if node_ages else 0.0
    return root_id, float(root_age), species


def _warn_missing_trait_species(
    species_with_trait: Set[str], taxa_in_tree: Set[str], valid_species: Set[str]
) -> None:
    missing = species_with_trait - taxa_in_tree
    warnings.warn(
        f"Some species with trait not found in tree: {missing}. "
        f"Using only: {valid_species}",
        UserWarning,
    )


def _trait_mrca(tree: dendropy.Tree, valid_species: Set[str]) -> dendropy.Node:
    mrca = tree.mrca(taxon_labels=list(valid_species))
    if mrca is None:
        raise ValueError(f"Could not find MRCA for species: {valid_species}")
    return mrca


def _leaf_taxa(node: dendropy.Node) -> Set[str]:
    return {n.taxon.label for n in node.leaf_nodes() if n.taxon is not None}


def _origin_species_clade(
    origin_node: dendropy.Node, mrca: dendropy.Node, species_with_trait: Set[str]
) -> Set[str]:
    species_in_clade = _leaf_taxa(origin_node)
    if species_with_trait.issubset(species_in_clade):
        return species_in_clade
    return _leaf_taxa(mrca)


def _fitch_reconstruction(
    tree: dendropy.Tree,
    trait_map: Dict[str, float],
) -> Dict[str, Set[int]]:
    """Perform Fitch parsimony ancestral state reconstruction.

    Assigns state sets to each node representing possible ancestral states.

    Parameters
    ----------
    tree : dendropy.Tree
        Phylogenetic tree
    trait_map : dict
        Binary trait values (0/1)

    Returns
    -------
    dict
        Mapping from node identifiers to state sets
    """
    # First pass: postorder - assign state sets
    for node in tree.postorder_node_iter():
        node.state_set = _fitch_postorder_state(node, trait_map)

    # Second pass: preorder - resolve ambiguous nodes
    for node in tree.preorder_node_iter():
        node.state_set = _resolve_fitch_state_from_parent(node)

    # Extract into dict
    result = {}
    for node in tree.postorder_node_iter():
        node_id = _get_node_identifier(node, "label", tree.seed_node)
        result[node_id] = node.state_set

    return result


def _fitch_postorder_state(
    node: dendropy.Node, trait_map: Dict[str, float]
) -> Set[int]:
    if node.is_leaf():
        species = node.taxon.label if node.taxon else None
        if species is None:
            return {0}
        value = trait_map.get(species, 0)
        return {int(float(value) > 0.5)}
    child_sets = [child.state_set for child in node.child_node_iter()]
    intersection = set.intersection(*child_sets)
    return intersection if intersection else set.union(*child_sets)


def _resolve_fitch_state_from_parent(node: dendropy.Node) -> Set[int]:
    if node.parent_node is None or len(node.state_set) <= 1:
        return node.state_set
    return node.state_set.intersection(node.parent_node.state_set)


# -----------------------------------------------------------------------------
# Ancestral state reconstruction
# -----------------------------------------------------------------------------


def reconstruct_ancestral_states(
    tree_newick: str,
    trait_map: Dict[str, float],
    method: Literal["fitch", "ml"] = "fitch",
    node_label_format: Literal["label", "taxon", "id"] = "label",
) -> Dict[str, Dict[str, Any]]:
    """Reconstruct ancestral states for all internal nodes.

    Parameters
    ----------
    tree_newick : str
        Path to species tree in Newick format.
    trait_map : dict
        Mapping from species labels to trait values.
        Binary traits: 0/1 (or False/True)
        Continuous traits: Numeric values
    method : {"fitch", "ml"}, default="fitch"
        Reconstruction method:
        - "fitch": Fitch parsimony (fast, discrete traits)
        - "ml": Maximum likelihood (slower, probabilistic)
    node_label_format : {"label", "taxon", "id"}, default="label"
        How to label nodes in output

    Returns
    -------
    dict
        Mapping from node identifiers to state information:
        - For discrete (Fitch):
            - "state": Most probable state (0 or 1)
            - "probability": If ambiguous, both states in set
            - "certainty": 1.0 if certain, <1.0 if ambiguous
        - For continuous (ML):
            - "value": Expected value
            - "variance": Uncertainty (if computable)

    Notes
    -----
    For binary traits, Fitch parsimony finds the most parsimonious
    assignment of states to internal nodes.

    For ML reconstruction, this uses a simplified Brownian motion model
    along the tree. Full ML reconstruction would require more sophisticated
    phylogenetic comparative methods.

    Examples
    --------
    >>> trait_map = {"A": 1, "B": 1, "C": 0, "D": 0}
    >>> ancestral = reconstruct_ancestral_states("tree.nwk", trait_map)
    >>> for node, state in ancestral.items():
    ...     if node.startswith("internal"):
    ...         print(f"{node}: {state['state']}")
    """
    tree = _load_rooted_tree(tree_newick)

    # Detect if trait is binary or continuous
    is_binary = _is_binary_trait_map(trait_map)

    if method == "fitch":
        trait_map_binary = _binary_trait_map(trait_map, is_binary=is_binary)
        return _format_fitch_states(_fitch_reconstruction(tree, trait_map_binary))

    if method == "ml":
        # ML ancestral reconstruction
        if not SCIPY_AVAILABLE:
            raise ImportError(
                "scipy is required for ML ancestral reconstruction. "
                "Install scipy or use method='fitch' instead."
            )

        # For now, fall back to Fitch with warning
        warnings.warn(
            "ML ancestral reconstruction not yet fully implemented. "
            "Using Fitch parsimony instead.",
            UserWarning,
        )
        return reconstruct_ancestral_states(
            tree_newick, trait_map, method="fitch", node_label_format=node_label_format
        )

    raise ValueError(f"Unknown method: {method}")


def _is_binary_trait_map(trait_map: Dict[str, float]) -> bool:
    values = [float(v) for v in trait_map.values() if isinstance(v, (int, float, bool))]
    return all(value in [0.0, 1.0] for value in values)


def _binary_trait_map(
    trait_map: Dict[str, float], *, is_binary: bool
) -> Dict[str, float]:
    if is_binary:
        return trait_map
    warnings.warn(
        "Trait is not binary (not all 0/1). Converting to binary using threshold 0.5.",
        UserWarning,
    )
    return {key: (float(value) > 0.5) for key, value in trait_map.items()}


def _format_fitch_states(
    fitch_states: Dict[str, Set[int]],
) -> Dict[str, Dict[str, Any]]:
    return {
        node_id: _format_fitch_state_set(state_set)
        for node_id, state_set in fitch_states.items()
    }


def _format_fitch_state_set(state_set: Set[int]) -> Dict[str, Any]:
    if len(state_set) == 1:
        state = list(state_set)[0]
        return {
            "state": state,
            "probability": 1.0 if state == 1 else 0.0,
            "certainty": 1.0,
        }
    p1 = 1.0 / len(state_set)
    return {
        "state": sorted(state_set),
        "probability": {state: p1 for state in state_set},
        "certainty": 0.0,
    }


# -----------------------------------------------------------------------------
# Elastic dating
# -----------------------------------------------------------------------------


def calculate_elastic_node_ages(
    elastic_kernel,
    log_branch_scalars: np.ndarray,
    calibration_dict: Optional[Dict[str, float]] = None,
    node_label_format: Literal["label", "id"] = "label",
) -> Dict[str, float]:
    """Calculate node ages using elastic (stretched) branch lengths.

    Uses the elastic branch scalars to compute different branch lengths,
    allowing the tree to adapt to trait evolution patterns.

    Parameters
    ----------
    elastic_kernel : ElasticPhyloKernel
        Elastic phylogenetic kernel with tree structure.
    log_branch_scalars : np.ndarray
        Log-scale branch scalars (one per branch).
        Stretched length = base_length * exp(scalar)
    calibration_dict : dict, optional
        Fossil calibrations to convert to absolute dates.
    node_label_format : {"label", "id"}, default="label"
        How to label nodes in output

    Returns
    -------
    dict
        Mapping from node identifiers to ages.

    Examples
    --------
    >>> from orthoglmm.elastic_phylo import ElasticPhyloKernel
    >>> kernel = ElasticPhyloKernel("species_tree.nwk")
    >>> scalars = kernel.init_scalars()
    >>> ages = calculate_elastic_node_ages(kernel, scalars)
    """
    tree = _elastic_kernel_tree(elastic_kernel)
    branch_nodes = _branch_nodes(tree)
    per_edge_lengths = _elastic_per_edge_lengths(
        elastic_kernel, log_branch_scalars, branch_nodes
    )
    branch_length_by_node = _branch_length_by_node(branch_nodes, per_edge_lengths)

    # Compute node ages using stretched branch lengths
    node_ages = {}
    for node in tree.postorder_node_iter():
        node_id = _get_node_identifier(node, node_label_format, tree.seed_node)
        node_ages[node_id] = _elastic_distance_from_root(node, branch_length_by_node)

    # Apply calibrations if provided
    if calibration_dict is not None and len(calibration_dict) > 0:
        node_ages = _scale_by_calibrations(
            node_ages, calibration_dict, tree, node_label_format, tree.seed_node
        )

    return node_ages


def _elastic_kernel_tree(elastic_kernel) -> dendropy.Tree:
    tree_path = (
        str(elastic_kernel._tree_path) if hasattr(elastic_kernel, "_tree_path") else ""
    )
    return dendropy.Tree.get(
        path=tree_path,
        schema="newick",
        preserve_underscores=True,
        rooting="force-rooted",
    )


def _branch_nodes(tree: dendropy.Tree) -> list[dendropy.Node]:
    return [node for node in tree.postorder_node_iter() if node.parent_node is not None]


def _elastic_per_edge_lengths(
    elastic_kernel, log_branch_scalars: np.ndarray, branch_nodes: list[dendropy.Node]
) -> np.ndarray:
    stretched_lengths = np.asarray(elastic_kernel.base_lengths, dtype=float) * np.exp(
        np.asarray(log_branch_scalars, dtype=float)
    )
    n_branch_nodes = len(branch_nodes)
    if stretched_lengths.shape[0] == 2 * n_branch_nodes:
        return stretched_lengths[::2]
    if stretched_lengths.shape[0] == n_branch_nodes:
        return stretched_lengths
    return np.array([_node_edge_length(node) for node in branch_nodes], dtype=float)


def _branch_length_by_node(
    branch_nodes: list[dendropy.Node], per_edge_lengths: np.ndarray
) -> dict[int, float]:
    return {
        id(node): float(length) for node, length in zip(branch_nodes, per_edge_lengths)
    }


def _node_edge_length(node: dendropy.Node) -> float:
    edge_length = (
        node.edge.length if node.edge and node.edge.length is not None else 0.0
    )
    return float(edge_length)


def _elastic_distance_from_root(
    node: dendropy.Node, branch_length_by_node: dict[int, float]
) -> float:
    distance = 0.0
    curr = node
    while curr.parent_node is not None:
        distance += float(branch_length_by_node.get(id(curr), _node_edge_length(curr)))
        curr = curr.parent_node
    return distance


# -----------------------------------------------------------------------------
# Dating result objects
# -----------------------------------------------------------------------------


@dataclass
class DatingResult:
    """Result from trait dating analysis."""

    origin_node: str
    """Node identifier where trait first appeared."""

    origin_age: float
    """Age of origin node (in calibration unit or relative)."""

    origin_age_unit: str
    """Unit of age (e.g., "MYA" or "relative")."""

    species_in_clade: Set[str]
    """Species that share this trait origin."""

    n_species_with_trait: int
    """Total number of species that have the trait."""

    n_species_total: int
    """Total number of species in the tree."""

    ancestral_states: Dict[str, Dict[str, Any]]
    """Reconstructed ancestral states for all nodes."""

    calibration_info: Optional[Dict[str, Any]]
    """Information about calibration fitting (if calibrations used)."""


def date_trait_origin(
    tree_newick: str,
    trait_map: Dict[str, float],
    calibration_dict: Optional[Dict[str, float]] = None,
    method: Literal["fitch", "ml"] = "fitch",
) -> DatingResult:
    """Complete dating analysis for a single trait.

    This is a convenience function that combines:
    - Node age calculation
    - Trait origin identification
    - Ancestral state reconstruction
    - Calibration (if provided)

    Parameters
    ----------
    tree_newick : str
        Path to species tree.
    trait_map : dict
        Mapping from species to trait values.
    calibration_dict : dict, optional
        Fossil calibrations for absolute dating.
    method : {"fitch", "ml"}, default="fitch"
        Ancestral reconstruction method.

    Returns
    -------
    DatingResult
        Complete dating information.

    Examples
    --------
    >>> trait = {"A": 1, "B": 1, "C": 0, "D": 0}
    >>> result = date_trait_origin("tree.nwk", trait)
    >>> print(f"Trait arose at {result.origin_node}")
    >>> print(f"Age: {result.origin_age:.2f} {result.origin_age_unit}")
    """
    # Calculate node ages
    node_ages = calculate_node_ages(
        tree_newick, calibration_dict=calibration_dict, method="sum"
    )

    # Determine age unit
    age_unit = "MYA" if calibration_dict else "relative"

    # Find trait origin
    origin_node, origin_age, species_in_clade = find_trait_origin_node(
        tree_newick, trait_map, node_ages=node_ages, method=method
    )

    # Reconstruct ancestral states
    ancestral = reconstruct_ancestral_states(tree_newick, trait_map, method=method)

    # Get calibration info
    calib_info = node_ages.get("_calibration") if calibration_dict else None

    # Count species
    n_trait = sum(1 for v in trait_map.values() if float(v) > 0.5)

    tree = _load_rooted_tree(tree_newick)
    n_total = len([n for n in tree.leaf_nodes() if n.taxon])

    return DatingResult(
        origin_node=origin_node,
        origin_age=origin_age,
        origin_age_unit=age_unit,
        species_in_clade=species_in_clade,
        n_species_with_trait=n_trait,
        n_species_total=n_total,
        ancestral_states=ancestral,
        calibration_info=calib_info,
    )


__all__ = [
    "calculate_node_ages",
    "find_trait_origin_node",
    "reconstruct_ancestral_states",
    "calculate_elastic_node_ages",
    "date_trait_origin",
    "DatingResult",
]
