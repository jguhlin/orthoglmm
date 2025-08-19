#!/usr/bin/env python3
"""
Create matched dataset with only species that have both phylogenetic and phenotype data
"""

import pandas as pd
import numpy as np

def main():
    print("🔧 Creating matched dataset...")
    
    # Load phenotype data
    phenos = pd.read_csv('GC_master.csv', sep='\t')
    phenos.columns = [col.strip() for col in phenos.columns]
    pheno_species = set(phenos['Species'])
    
    # Load species list from new tree
    with open('species_names_new.txt', 'r') as f:
        tree_species = [line.strip() for line in f]
    
    # Find species that exist in both
    matched_species = [s for s in tree_species if s in pheno_species]
    print(f"   Species in tree: {len(tree_species)}")
    print(f"   Species in phenotype data: {len(pheno_species)}")
    print(f"   Species in both: {len(matched_species)}")
    
    # Create mapping from original to matched indices
    original_indices = [tree_species.index(s) for s in matched_species]
    
    # Load original covariance matrix
    P_full = np.loadtxt('covariance_matrix_new.txt')
    
    # Subset covariance matrix
    P_matched = P_full[np.ix_(original_indices, original_indices)]
    
    # Save matched files
    with open('species_names_matched.txt', 'w') as f:
        for species in matched_species:
            f.write(f"{species}\n")
    
    np.savetxt('covariance_matrix_matched.txt', P_matched, fmt="%.10f")
    
    print(f"   ✅ Matched species list: species_names_matched.txt ({len(matched_species)} species)")
    print(f"   ✅ Matched covariance matrix: covariance_matrix_matched.txt ({P_matched.shape[0]}x{P_matched.shape[1]})")
    
    # Check conditioning
    cond_original = np.linalg.cond(P_full)
    cond_matched = np.linalg.cond(P_matched)
    print(f"\n📊 Matrix conditioning:")
    print(f"   Original condition number: {cond_original:.2e}")
    print(f"   Matched condition number: {cond_matched:.2e}")
    
    eigenvals = np.linalg.eigvals(P_matched)
    print(f"   Min eigenvalue: {eigenvals.min():.2e}")
    print(f"   Max eigenvalue: {eigenvals.max():.2e}")
    
    print("\n🎉 Matched dataset created successfully!")

if __name__ == "__main__":
    main()