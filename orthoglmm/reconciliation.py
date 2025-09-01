"""
Module for gene tree-species tree reconciliation using ETE3.
"""

import argparse
import sys
from ete3 import PhyloTree

def reconcile_and_count_events(species_tree_file: str, gene_tree_file: str, quiet: bool = False):
    """
    Reconciles a gene tree with a species tree and counts duplication and loss events.

    Args:
        species_tree_file: Path to the species tree file (Newick format).
        gene_tree_file: Path to the gene tree file (Newick format).
        quiet: If True, suppress printed output.

    Returns:
        A dictionary mapping species names to their duplication and loss counts, or an empty dictionary on failure.
    """
    try:
        species_tree = PhyloTree(species_tree_file)
        gene_tree = PhyloTree(gene_tree_file, format=1)
    except Exception as e:
        if not quiet:
            print(f"Error: Could not load trees for {gene_tree_file}. Details: {e}", file=sys.stderr)
        return {}

    gene_leaf_to_species = {}
    species_in_species_tree = {name.strip() for name in species_tree.get_leaf_names()}

    for leaf_name in gene_tree.get_leaf_names():
        species_id = leaf_name.strip().split('|')[0]
        parts = species_id.split('_')
        for i in range(len(parts), 0, -1):
            potential_match = '_'.join(parts[:i])
            if potential_match in species_in_species_tree:
                gene_leaf_to_species[leaf_name] = potential_match
                break

    parsed_species_in_gene_tree = set(gene_leaf_to_species.values())
    common_species = species_in_species_tree.intersection(parsed_species_in_gene_tree)

    if not common_species:
        if not quiet:
            print(f"Warning: No common species found between trees for {gene_tree_file}. Skipping.", file=sys.stderr)
        return {}

    species_tree.prune(common_species, preserve_branch_length=True)
    leaves_to_keep = [leaf for leaf, sp in gene_leaf_to_species.items() if sp in common_species]
    gene_tree.prune(leaves_to_keep, preserve_branch_length=True)

    for leaf in gene_tree.iter_leaves():
        if leaf.name in gene_leaf_to_species:
            leaf.name = gene_leaf_to_species[leaf.name]

    try:
        recon_tree, events = gene_tree.reconcile(species_tree, return_events=True)
    except Exception as e:
        if not quiet:
            print(f"Error: Reconciliation failed for {gene_tree_file}. Details: {e}", file=sys.stderr)
        return {}

    species_events = {sp: {"duplications": 0, "losses": 0} for sp in species_tree.get_leaf_names()}

    for ev in events:
        if ev.etype == 'D':
            for leaf in ev.leaves:
                if leaf.name in species_events:
                    species_events[leaf.name]["duplications"] += 1
        elif ev.etype == 'L':
            if ev.species in species_events:
                species_events[ev.species]["losses"] += 1

    if not quiet:
        print(f"Reconciliation complete for {gene_tree_file}")
        print("Species,Duplications,Losses")
        for sp, counts in species_events.items():
            print(f"{sp},{counts['duplications']},{counts['losses']}")

    return species_events

def main():
    parser = argparse.ArgumentParser(
        description="Reconcile a gene tree with a species tree and count events.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species_tree", required=True, help="Path to the species tree file.")
    parser.add_argument("--gene_tree", required=True, help="Path to the gene tree file.")
    
    args = parser.parse_args()

    reconcile_and_count_events(args.species_tree, args.gene_tree, quiet=False)

if __name__ == "__main__":
    main()