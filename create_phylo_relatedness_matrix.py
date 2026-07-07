
import argparse

from orthoglmm.phylo_relatedness import create_relatedness_matrix

def main():
    parser = argparse.ArgumentParser(
        description="Create a phylogenetic relatedness matrix from a species tree.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--species_tree", default="species_tree.nwk",
                        help="Path to the input species tree file in Newick format.")
    parser.add_argument("--output_matrix", default="phylo_relatedness_matrix.tsv",
                        help="Path for the output phylogenetic relatedness matrix file.")
    parser.add_argument("--output_species", default="species_list.txt",
                        help="Path for the output species list file.")
    
    args = parser.parse_args()

    create_relatedness_matrix(
        args.species_tree, 
        args.output_matrix, 
        args.output_species
    )

if __name__ == "__main__":
    main()
