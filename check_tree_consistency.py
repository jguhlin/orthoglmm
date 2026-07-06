"""
Diagnostic script to check for name consistency between a species tree and a gene tree.
"""

import argparse
import dendropy

def check_consistency(species_tree_file: str, gene_tree_file: str):
    """
    Compares the leaf names between a species tree and a gene tree to find inconsistencies.

    Args:
        species_tree_file: Path to the species tree file (Newick format).
        gene_tree_file: Path to the gene tree file (Newick format).
    """
    try:
        species_tree = dendropy.Tree.get(path=species_tree_file, schema="newick")
    except Exception as e:
        print(f"Error loading species tree {species_tree_file}: {e}")
        return

    try:
        gene_tree = dendropy.Tree.get(path=gene_tree_file, schema="newick")
    except Exception as e:
        print(f"Error loading gene tree {gene_tree_file}: {e}")
        return

    # --- Parsing Logic ---
    def leaf_label(leaf) -> str:
        if leaf.taxon is not None and leaf.taxon.label is not None:
            return leaf.taxon.label
        return leaf.label or ""

    species_in_species_tree = {leaf_label(leaf).strip() for leaf in species_tree.leaf_node_iter()}
    
    parsed_gene_tree_species = set()
    for leaf in gene_tree.leaf_node_iter():
        leaf_name = leaf_label(leaf)
        species_id = leaf_name.strip().split('|')[0]
        
        # Use a robust matching strategy
        parts = species_id.split('_')
        match_found = False
        for i in range(len(parts), 0, -1):
            potential_match = '_'.join(parts[:i])
            if potential_match in species_in_species_tree:
                parsed_gene_tree_species.add(potential_match)
                match_found = True
                break
        if not match_found:
            # If no match was found by shortening, add the original ID
            parsed_gene_tree_species.add(species_id)

    # --- Reporting ---
    common_species = species_in_species_tree.intersection(parsed_gene_tree_species)
    gene_tree_only = parsed_gene_tree_species - species_in_species_tree
    species_tree_only = species_in_species_tree - parsed_gene_tree_species

    print("--- Tree Consistency Report ---")
    print(f"Species Tree File: {species_tree_file}")
    print(f"Gene Tree File: {gene_tree_file}")
    print("\n")

    if gene_tree_only:
        print(f"[PROBLEM] {len(gene_tree_only)} species found in the gene tree are NOT in the species tree:")
        for name in sorted(list(gene_tree_only)):
            print(f"  - {name}")
    else:
        print("[OK] All species in the gene tree were found in the species tree.")

    print("\n")

    if species_tree_only:
        print(f"[INFO] {len(species_tree_only)} species in the species tree are NOT in the gene tree:")
        # To avoid spamming, we show only a few
        for name in sorted(list(species_tree_only))[:10]:
            print(f"  - {name}")
        if len(species_tree_only) > 10:
            print(f"  (...and {len(species_tree_only) - 10} more)")

    print("\n")

    if common_species:
        print(f"[INFO] {len(common_species)} species are common to both trees.")
    
    print("--- End of Report ---")

def main():
    parser = argparse.ArgumentParser(
        description="Check for name consistency between a species tree and a gene tree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species_tree", default="species_tree.nwk", help="Path to the species tree file.")
    parser.add_argument("--gene_tree", required=True, help="Path to the gene tree file.")
    
    args = parser.parse_args()

    check_consistency(args.species_tree, args.gene_tree)

if __name__ == "__main__":
    main()
