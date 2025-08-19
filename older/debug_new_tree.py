#!/usr/bin/env python3
"""Debug the new species tree to understand format and species overlap"""

import dendropy
import numpy as np

def debug_new_tree():
    """Debug the new species tree format and overlap with existing data"""
    
    print("🔍 Debugging New Species Tree (jun18_stag_tree.tre)")
    
    # Load new tree
    new_tree = dendropy.Tree.get(path="data/jun18_stag_tree.tre", schema="newick", preserve_underscores=True)
    new_species = [leaf.taxon.label for leaf in new_tree.leaf_nodes()]
    
    print(f"   New tree species: {len(new_species)}")
    print(f"   First 10 species: {new_species[:10]}")
    
    # Load original species list
    with open('species_names.txt', 'r') as f:
        original_species = [line.strip() for line in f]
    
    print(f"\n   Original species: {len(original_species)}")
    print(f"   First 10 species: {original_species[:10]}")
    
    # Check overlap
    new_set = set(new_species)
    orig_set = set(original_species)
    overlap = new_set & orig_set
    
    print(f"\n📊 Species Overlap Analysis:")
    print(f"   Overlap: {len(overlap)} species")
    print(f"   New tree only: {len(new_set - orig_set)}")
    print(f"   Original only: {len(orig_set - new_set)}")
    
    if len(overlap) > 0:
        print(f"   Example overlap species: {list(overlap)[:5]}")
    
    # Check species name formats
    print(f"\n🔍 Species Name Format Analysis:")
    
    # Check for underscores
    new_underscores = sum(1 for sp in new_species if '_' in sp)
    orig_underscores = sum(1 for sp in original_species if '_' in sp)
    
    print(f"   New tree species with underscores: {new_underscores}/{len(new_species)}")
    print(f"   Original species with underscores: {orig_underscores}/{len(original_species)}")
    
    # Check if they're the same format
    if len(overlap) == 0:
        print(f"\n❌ No overlap - checking for format differences...")
        
        # Try various transformations
        transformations = {
            'lowercase': lambda x: x.lower(),
            'uppercase': lambda x: x.upper(),
            'replace_space_underscore': lambda x: x.replace(' ', '_'),
            'replace_underscore_space': lambda x: x.replace('_', ' '),
            'first_two_parts': lambda x: '_'.join(x.split('_')[:2]) if '_' in x else x,
        }
        
        for name, transform in transformations.items():
            new_transformed = set(transform(sp) for sp in new_species)
            orig_transformed = set(transform(sp) for sp in original_species)
            overlap_transformed = new_transformed & orig_transformed
            
            if len(overlap_transformed) > len(overlap):
                print(f"   Transform '{name}': {len(overlap_transformed)} overlaps")
                if len(overlap_transformed) > 0:
                    print(f"     Example: {list(overlap_transformed)[:3]}")

def check_new_tree_covariance():
    """Check what happens when we generate covariance matrix from new tree"""
    print(f"\n🧮 Checking New Tree Covariance Matrix Generation...")
    
    # Load new tree
    new_tree = dendropy.Tree.get(path="data/jun18_stag_tree.tre", schema="newick", preserve_underscores=True)
    new_species = [leaf.taxon.label for leaf in new_tree.leaf_nodes()]
    
    print(f"   Tree has {len(new_species)} species")
    print(f"   Would generate {len(new_species)}x{len(new_species)} covariance matrix")
    
    # Check for duplicates
    unique_species = set(new_species)
    if len(unique_species) < len(new_species):
        print(f"   ⚠️ WARNING: Tree has duplicate species names!")
        print(f"   Unique species: {len(unique_species)}")
    
    # Check tree structure
    print(f"   Total nodes: {len(new_tree.nodes())}")
    print(f"   Internal nodes: {len(new_tree.internal_nodes())}")
    print(f"   Tree height: {new_tree.max_distance_from_root()}")
    
    # Check branch lengths
    branch_lengths = []
    for edge in new_tree.edges():
        if edge.length is not None:
            branch_lengths.append(edge.length)
    
    if branch_lengths:
        print(f"   Branch lengths: min={min(branch_lengths):.6f}, max={max(branch_lengths):.6f}")
        print(f"   Negative branches: {sum(1 for bl in branch_lengths if bl < 0)}")
    else:
        print(f"   ❌ No branch lengths found!")

def main():
    debug_new_tree()
    check_new_tree_covariance()
    
    print(f"\n🎯 Summary:")
    print(f"   The new tree likely has different species than the original covariance matrix")
    print(f"   Need to either:")
    print(f"   1. Generate new covariance matrix from new tree")
    print(f"   2. Use subset of species that overlap")
    print(f"   3. Map species names if formats differ")

if __name__ == "__main__":
    main()