# Eusociality GWAS Pipeline Usage Guide

## Overview

This pipeline implements a comprehensive 4-stage phylogenetic GWAS workflow to identify genes associated with eusociality transitions in Hymenoptera. It processes ~200,000 orthogroups across ~470 species using a "Filter → Characterize → Prioritize" strategy.

## Quick Start

### 1. Test with Simulated Data
```bash
# Run complete pipeline with test data
pixi run python eusociality_gwas_pipeline.py --test
```

### 2. Quick Validation
```bash
# Fast test validating each stage independently
pixi run python test_pipeline_simple.py
```

### 3. Production Run
```bash
# Run with real datasets
pixi run python eusociality_gwas_pipeline.py \
  --tree data/jun18_stag_tree.tre \
  --phenotype your_phenotype_data.csv \
  --orthogroups your_orthogroup_matrix.csv \
  --n50 your_n50_data.csv
```

## Pipeline Stages

### 🎯 Stage 0: Data Preparation
- **Phylogenetic Covariance Matrix**: Built from species tree with spectral regularization
- **Whitening Setup**: Cholesky decomposition for phylogenetic correction
- **Data Loading**: Phenotype, orthogroups, and genome quality (N50) data

### 🎯 Stage 1: Dual Screening (~200K → ~2K orthogroups)
- **Chi-squared Test**: Fast, non-phylogenetic screening
- **Whitened Logistic Regression**: Phylogenetically-aware screening
- **Selection Rule**: `min(p_nonphylo, p_phylo) < 0.01`

### 🎯 Stage 2: Rigorous Modeling (~2K → ~50 orthogroups)
- **Path A - Bayesian PMM**: Individual phylogenetic mixed models with N50 confounders
- **Path B - Elastic Net**: Multivariate selection with stability selection
- **Both paths** account for phylogenetic non-independence and genome quality

### 🎯 Stage 3: Evolutionary Node-Centric Testing (Key Missing Component!)
- **Ancestral State Reconstruction**: IQ-TREE analysis for each orthogroup
- **Gain/Loss Event Detection**: Identify high-confidence transitions (PP thresholds)
- **Sister-Clade Contrast Tests**: Test if transitions coincide with sociality changes
- **Node-Specific P-values**: Fisher exact tests for each evolutionary event

### 🎯 Stage 4: Final Prioritization
- **Multi-Evidence Scoring**: Integrates PMM + Elastic Net + Node tests
- **Weighted Ranking**: Node tests get highest weight (3 points vs 2)
- **Top 10-20 Candidates**: Ready for functional validation

## Command Line Options

```bash
python eusociality_gwas_pipeline.py [OPTIONS]

Required for Real Data:
  --tree PATH          Newick species tree file
  --phenotype PATH     Binary eusociality data (CSV)
  --orthogroups PATH   Orthogroup presence/absence matrix (CSV)
  --n50 PATH          Scaffold N50 genome quality scores (CSV)

Testing:
  --test              Run with simulated data (overrides other options)

Optional:
  --output DIR        Output directory (default: gwas_results)
  --stage1-threshold  Screening p-value threshold (default: 0.01)
  --stage2-max-genes  Max genes for PMM analysis (default: None = all candidates)
  --help              Show help message
```

## Data Format Requirements

### Species Tree (`species_tree.tre`)
```
Standard Newick format with species names matching data files:
((Species_001:0.1,Species_002:0.1):0.05,Species_003:0.15);
```

### Phenotype Data (`phenotype.csv`)
```csv
species,eusociality
Species_001,1
Species_002,0  
Species_003,1
```

### Orthogroup Matrix (`orthogroups.csv`)
```csv
species,OG0000001,OG0000002,OG0000003
Species_001,1,0,1
Species_002,0,1,1
Species_003,1,1,0
```

### N50 Quality Data (`n50.csv`)
```csv
species,scaffold_n50
Species_001,1250000
Species_002,890000
Species_003,2100000
```

## Running Individual Stages

### Stage 0-1: Screening Only
```python
from eusociality_gwas_pipeline import EusocialityGWASPipeline

# Initialize and prepare
pipeline = EusocialityGWASPipeline("data/species_tree.tre")
pipeline.stage0_prepare_phylogenetic_matrices(species_list)
pipeline.stage0_load_data(y_phenotype, X_orthogroups, X_n50)

# Run screening
candidates = pipeline.stage1_combine_screens(p_threshold=0.01)
print(f"Found {len(candidates)} candidate orthogroups")

# Save for later stages
import pickle
with open('candidates.pkl', 'wb') as f:
    pickle.dump(candidates, f)
```

### Stage 2: Rigorous Modeling Only
```python
# Load previous results
with open('candidates.pkl', 'rb') as f:
    pipeline.stage1_candidates = pickle.load(f)

# Bayesian PMM (slower, more rigorous)
pmm_results = pipeline.stage2_path_a_bayesian_pmm(max_genes=50)

# Elastic Net (faster, good for discovery)
elastic_results = pipeline.stage2_path_b_elastic_net(n_stability_samples=20)
```

### Stage 3: Node-Centric Testing (⚠️ NEEDS COMPLETION)
```python
# Current implementation only prepares ASR inputs
top_genes = pipeline.stage3_prepare_for_asr(top_n=50)

# Complete ASR workflow implemented:
stage3_results = pipeline.stage3_complete_node_centric_analysis(top_n=50)

# This runs:
# 1. IQ-TREE on each gene's PHYLIP file
# 2. Parses ancestral state probabilities  
# 3. Identifies gain/loss events (PP thresholds)
# 4. Runs sister-clade contrast tests
# 5. Computes node-specific p-values with FDR correction
```

## Missing Implementation: Node-Centric Testing

### What Should Happen in Stage 3

1. **For each top orthogroup**:
   ```bash
   # Run ASR with IQ-TREE
   iqtree -s gene_XYZ.phy -te species_tree.tre -m GTR2+FO+G4 -asr -nt AUTO
   ```

2. **Parse IQ-TREE output** (`.state` files) to extract node probabilities

3. **Identify evolutionary events**:
   - **Gain event**: Parent node PP < 0.2, Child node PP > 0.8  
   - **Loss event**: Parent node PP > 0.8, Child node PP < 0.2

4. **For each event node**:
   - Find sister clade
   - Count eusocial vs solitary species in descendant vs sister clades
   - Run Fisher's exact test on 2×2 contingency table

5. **Score genes** based on significant transitions (p < 0.05 gets +3 points)

### Why This Matters

This tests the **core biological hypothesis**: that orthogroup gains/losses at specific phylogenetic nodes coincide with transitions into/out of eusociality. It's not just about presence/absence correlation, but about **evolutionary causality**.

## Cluster Deployment

For production runs with 200K orthogroups:

### Stage 1: Distributed Screening
```bash
#!/bin/bash
#SBATCH --array=0-199
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

# Process 1000 orthogroups per job
START_IDX=$((SLURM_ARRAY_TASK_ID * 1000))
END_IDX=$(((SLURM_ARRAY_TASK_ID + 1) * 1000))

python screening_batch.py --start $START_IDX --end $END_IDX
```

### Stage 3: Parallel ASR
```bash
#!/bin/bash  
#SBATCH --array=1-50
#SBATCH --cpus-per-task=4

# Run IQ-TREE on each top gene
GENE_ID=$(sed -n "${SLURM_ARRAY_TASK_ID}p" top_genes.txt)
iqtree -s asr_inputs/gene_${GENE_ID}.phy -te species_tree.tre -m GTR2+FO+G4 -asr -nt 4
```

## Output Files

```
gwas_results/
├── stage1_candidates.pkl           # ~2K candidate orthogroups
├── stage2_pmm_results.pkl          # Bayesian PMM results
├── stage2_elastic_results.pkl      # Elastic Net stable genes
├── stage3_asr_results/             # ASR outputs (MISSING)
│   ├── gene_XYZ.phy.state         # IQ-TREE ancestral states
│   └── node_test_results.csv       # Sister-clade test results
└── final_prioritization.csv        # Top candidates for validation
```

## Monitoring Progress

```bash
# Run with full logging
pixi run python eusociality_gwas_pipeline.py --test 2>&1 | tee pipeline.log

# Monitor screening progress
tail -f pipeline.log | grep "screening:"

# Check intermediate results
ls -la gwas_results/
```

## Complete Implementation ✅

✅ **The pipeline now includes the complete Stage 3 node-centric testing workflow**. This is the most scientifically important component that distinguishes this approach from simple association testing.

**Fully implemented components:**
1. ✅ **IQ-TREE execution and output parsing** - Automated ASR with result parsing
2. ✅ **Gain/loss event detection algorithms** - PP threshold-based event identification  
3. ✅ **Sister-clade identification and contrast testing** - Fisher's exact tests on contingency tables
4. ✅ **Node test results integration** - Highest weighted scoring (3 points) in final prioritization

This provides true evolutionary analysis of gain/loss events coinciding with sociality transitions, testing the core biological hypothesis that specific evolutionary events in orthogroups coincide with transitions into/out of eusociality.

### 🎯 **Key Innovation: Node-Specific Testing**

Unlike simple orthogroup association tests, this pipeline can detect **which specific part of an orthogroup's evolutionary tree** is relevant for eusociality:

- **Multi-copy orthogroups**: For orthogroups with many gene copies per species, we can identify which specific gain/loss events (at which nodes) associate with sociality
- **Complex evolutionary histories**: Can distinguish between ancient vs. recent gains, lineage-specific losses, etc.
- **Causal inference**: Tests for evolutionary events that **precede** or **coincide with** sociality transitions, not just correlation

**Example**: An orthogroup might be present in most species, but a specific **loss event** in the Halictus lineage (which coincides with social reversion) might be the biologically relevant signal.