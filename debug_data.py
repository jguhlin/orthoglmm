#!/usr/bin/env python3
import pandas as pd
import numpy as np
from pathlib import Path

# Load data like the CLI does
phenos = pd.read_csv('GC_master.csv', sep='\t')
phenos.columns = [col.strip() for col in phenos.columns]

with open('species_names_new.txt', 'r') as f:
    species_list = [line.strip() for line in f]

# Load covariance matrix
P = np.loadtxt('covariance_matrix_new.txt')

print("Data diagnostics:")
print(f"Species in list: {len(species_list)}")
print(f"Covariance matrix shape: {P.shape}")
print(f"Matrix has NaN: {np.any(np.isnan(P))}")
print(f"Matrix has inf: {np.any(np.isinf(P))}")
print(f"Matrix min/max: {P.min():.2e} / {P.max():.2e}")

# Check phenotype data
eusocial_values = []
missing_count = 0

for species in species_list:
    matches = phenos[phenos['Species'] == species]
    if len(matches) == 0:
        missing_count += 1
        eusocial_values.append(0)  # Default imputation
    else:
        val = matches['Eusocial'].iloc[0]
        if val == 'Yes':
            eusocial_values.append(1)
        else:
            eusocial_values.append(0)

y = np.array(eusocial_values, dtype=float)
print(f"Phenotype vector:")
print(f"  Shape: {y.shape}")
print(f"  Missing species: {missing_count}")
print(f"  Unique values: {np.unique(y)}")
print(f"  Mean: {y.mean():.3f}")
print(f"  Has NaN: {np.any(np.isnan(y))}")
print(f"  Has inf: {np.any(np.isinf(y))}")

# Check conditioning
print(f"Matrix condition number: {np.linalg.cond(P):.2e}")
eigenvals = np.linalg.eigvals(P)
print(f"Min eigenvalue: {eigenvals.min():.2e}")
print(f"Max eigenvalue: {eigenvals.max():.2e}")
print(f"Negative eigenvalues: {np.sum(eigenvals < 0)}")