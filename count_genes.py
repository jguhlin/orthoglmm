"""
Calculates the number of genes per species for a given orthogroup gene tree.
"""

import argparse
import pandas as pd
from collections import Counter
import dendropy

def count_genes_per_species(species_tree_file: str, gene_tree_file: str, output_file: str):
    """
    Counts the number of genes (leaves) per species in a gene tree.

    Args:
        species_tree_file: Path to the species tree for getting the full species list.
        gene_tree_file: Path to the gene tree file (Newick format).
        output_file: Path to save the output CSV file.
    """
    try:
        species_tree = dendropy.Tree.get(path=species_tree_file, schema="newick")
        def leaf_label(leaf) -> str:
            if leaf.taxon is not None and leaf.taxon.label is not None:
                return leaf.taxon.label
            return leaf.label or ""
        species_in_species_tree = {leaf_label(leaf).strip() for leaf in species_tree.leaf_node_iter()}
    except Exception as e:
        print(f"Error loading species tree {species_tree_file}: {e}")
        return

    try:
        gene_tree = dendropy.Tree.get(path=gene_tree_file, schema="newick")
    except Exception as e:
        print(f"Error loading gene tree {gene_tree_file}: {e}")
        return

    # --- Parsing and Counting ---
    species_counts = Counter()
    for leaf in gene_tree.leaf_node_iter():
        leaf_name = leaf_label(leaf)
        species_id = leaf_name.strip().split('|')[0]
        
        # Use the robust matching strategy
        parts = species_id.split('_')
        match_found = False
        for i in range(len(parts), 0, -1):
            potential_match = '_'.join(parts[:i])
            if potential_match in species_in_species_tree:
                species_counts[potential_match] += 1
                match_found = True
                break
        if not match_found:
            # This case should be rare given the diagnostic, but we log it.
            print(f"Warning: Could not map leaf '{leaf_name}' to any species in the species tree.")

    # --- Create a DataFrame with all species ---
    # This ensures the output has a row for every species, with a count of 0 if not in the gene tree.
    all_species_df = pd.DataFrame(list(species_in_species_tree), columns=["species"])
    counts_df = pd.DataFrame(species_counts.items(), columns=["species", "gene_count"])
    
    merged_df = pd.merge(all_species_df, counts_df, on="species", how="left").fillna(0)
    merged_df["gene_count"] = merged_df["gene_count"].astype(int)

    # --- Save to CSV ---
    merged_df.to_csv(output_file, index=False)
    print(f"Successfully saved gene counts for {len(merged_df)} species to {output_file}")

def main():
    parser = argparse.ArgumentParser(
        description="Count genes per species in a gene tree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species_tree", default="species_tree.nwk", help="Path to the species tree file.")
    parser.add_argument("--gene_tree", required=True, help="Path to the gene tree file.")
    parser.add_argument("--output_csv", required=True, help="Path for the output CSV file.")
    
    args = parser.parse_args()

    count_genes_per_species(args.species_tree, args.gene_tree, args.output_csv)

if __name__ == "__main__":
    main()
