#!/usr/bin/env python3
import pandas as pd

# Load phenotype data
phenos = pd.read_csv('GC_master.csv', sep='\t')
phenos.columns = [col.strip() for col in phenos.columns]

# Load species list
with open('species_names_new.txt', 'r') as f:
    species_new = [line.strip() for line in f]

# Find missing species
pheno_species = set(phenos['Species'])
missing_in_pheno = [s for s in species_new if s not in pheno_species]

print(f'Species in new tree: {len(species_new)}')
print(f'Species in phenotype data: {len(pheno_species)}')
print(f'Missing in phenotype data: {len(missing_in_pheno)}')
for species in missing_in_pheno:
    print(f'  - {species}')