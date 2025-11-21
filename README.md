# OrthoGLMM: Phylogenetic GWAS Pipeline for Eusociality Research

## Filter + Verify mode (v2)

We now ship a two-tier pipeline: fast ridge screening (weighted by bridge residuals) + deep verification heuristics.

Quick run (single trait):

```bash
nextflow run main.nf -profile pixi \
  --mode filter_verify \
  --n_null 10000 \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --gene_trees "data/OG*_tree.txt" \
  --species_list species_names_new.txt \
  --cov_matrix covariance_matrix_new_regularized.txt \
  --species_tree SpeciesTree.tre \
  --covariate_columns "GC" \
  --busco_column "BUSCO" \
  --top_n 2000
```

Key knobs:
- `--mode filter_verify` enables the new DAG (legacy mode unchanged).
- Covariates: `--covariate_columns` (defaults to GC), `--busco_column` optional.
- Bridge weights: on by default; PC fallback kicks in automatically when n_eff is low.
- Temporal concordance: pass target branches with `--target_branches "NodeA,NodeB"` to classify events (Synchronous / Pre-adaptation / Consolidation / Clade-Linked).
- Empirical guard: if effective sample size is tiny or solver z-scores are over-dispersed, calibration auto-switches to an empirical mid-p against λ-matched nulls. p-values are then discrete with a floor of ~1/(n_null+1) (default n_null=10,000; adjust via `--n-null` in the calibrate step).
- Null simulations: `--n_null` controls the number of lambda-matched null draws (defaults to 10,000). For mixed traits (some sparse, some dense) keep 10,000–20,000 for smoother empirical p-steps; runtime cost is modest.

Outputs per trait (under `--output_dir`):
- `calibrated_genome_wide_stats.csv` (beta, se, z, calibrated p/FDR, weighted/unweighted z, model tags)
- `top_candidates_rich.csv` (rank, heuristics: convergence, specificity, bridge impact, LOCO, λ-quantile, dosage, RF rank, temporal_concordance/event_classification, module_id)

## 🎯 **NEW: Complete Eusociality GWAS Pipeline**

**Comprehensive 4-stage workflow for identifying genes associated with eusociality transitions in Hymenoptera**

This repository now includes a complete phylogenetic GWAS pipeline that identifies genes whose **specific evolutionary events** (gains/losses at phylogenetic nodes) coincide with transitions into/out of eusociality.

### Quick Start with the New Pipeline

```bash
# Test the complete 4-stage pipeline with built-in validation
pixi run python eusociality_gwas_pipeline.py --test

# Run with real data
pixi run python eusociality_gwas_pipeline.py \
  --tree data/species_tree.tre \
  --phenotype data/phenotype.csv \
  --orthogroups data/orthogroups.csv \
  --n50 data/n50.csv
```

**Key Innovation**: Unlike simple association tests, this pipeline identifies **which specific evolutionary events** (at which phylogenetic nodes) are relevant for eusociality - enabling analysis of complex orthogroups with multiple gene copies.

### Pipeline Stages Overview

- **Stage 0**: Phylogenetic matrix preparation with spectral regularization  
- **Stage 1**: Dual screening (200K → 2K orthogroups) using Chi-squared + whitened logistic regression
- **Stage 2**: Rigorous modeling (2K → 50 orthogroups) with Bayesian PMM + Elastic Net  
- **Stage 3**: Evolutionary analysis (50 → top candidates) with IQ-TREE ASR + sister-clade tests
- **Stage 4**: Multi-evidence prioritization for functional validation

### Complete Implementation Features

✅ **No Placeholders**: Every component fully implemented with proper statistical inference  
✅ **Built-in Validation**: PMM controls + corbiculate bee evolutionary tests  
✅ **Production Ready**: Handles 200K+ orthogroups with cluster deployment  
✅ **Complete Results Export**: All p-values, Benjamini–Hochberg FDR-adjusted q-values, effect sizes, evolutionary events

### Testing & Validation

The pipeline includes comprehensive built-in validation tests:

```bash
# Quick component validation (< 5 minutes)
pixi run python test_pipeline_simple.py

# Full pipeline test with validation (15-30 minutes)  
pixi run python eusociality_gwas_pipeline.py --test

# Expected validation results:
# ✅ All matrix validations pass
# ✅ PMM positive control: beta_gene > 0, beta_n50 < 0  
# ✅ PMM negative control: credible interval overlaps zero
# ✅ Corbiculate bee test: detects simulated gain event
# ✅ Signal detection: 5/5 planted signals found in test data
```

### Running with Real Data

```bash
# Required data format (CSV files):
# - phenotype.csv: species,eusociality (0/1)
# - orthogroups.csv: species,OG0000001,OG0000002,... (0/1 presence/absence)
# - n50.csv: species,scaffold_n50 (genome quality)
# - species_tree.tre: Newick format phylogenetic tree

pixi run python eusociality_gwas_pipeline.py \
  --tree data/jun18_stag_tree.tre \
  --phenotype your_phenotype.csv \
  --orthogroups your_orthogroups.csv \
  --n50 your_n50_data.csv \
  --output results/
```

### Expected Runtime & Output

| Stage | Input Size | Runtime | Output |
|-------|------------|---------|--------|
| Stage 0 | Species tree | < 1 min | Phylogenetic matrices |
| Stage 1 | 200K orthogroups | 10-30 min | ~2K candidates |
| Stage 2 | 2K candidates | 1-4 hours | ~50 top genes |
| Stage 3 | 50 top genes | 2-6 hours | Evolutionary events |
| Stage 4 | All evidence | < 1 min | Final ranked list |

**Output Files**:
- `gwas_results/final_prioritization.csv` - Top candidates ranked by evidence
- `gwas_results/stage3_node_test_results.csv` - Sister-clade contrast test results
- `gwas_results/stage*_results.pkl` - Complete analysis results

### Multiple Testing Correction

Aggregated orthogroup results include raw `<effect>_pval` columns and Benjamini–Hochberg adjusted `<effect>_fdr` values that control the false-discovery rate across orthogroups.

### Documentation

- **[Complete Usage Guide](README_PIPELINE_USAGE.md)**: Detailed instructions, examples, cluster deployment
- **[Implementation Summary](IMPLEMENTATION_SUMMARY.md)**: Technical overview and validation results
- **[Scientific Methodology](NEXT_TRY.md)**: Full specification and biological rationale

---

## 📚 **OrthoGLMM Core Library**

OrthoGLMM is also a Python library for fitting generalized linear mixed models (GLMMs) with phylogenetic relatedness. It provides tools for:

1. Loading and processing phylogenetic trees
2. Building phylogenetic relatedness matrices  
3. Fitting null models with phylogenetic random effects
4. Testing orthogroups in the context of phylogenetic relatedness
5. **Complete eusociality GWAS pipeline** with node-centric evolutionary testing

## Installation

```bash
# Using pixi (recommended)
pixi install

# Or using uv
uv sync
```

## Quick Start

### Basic Library Usage

```python
import numpy as np
import jax
import jax.numpy as jnp
from orthoglmm.phylo_relatedness import load_phylogenetic_tree, build_cophenetic_matrix, convert_distances_to_covariances, project_to_psd
from orthoglmm.null_model import fit_null_model
from orthoglmm.lmm import test_one_orthogroup

# Load phylogenetic tree
tree_path = "SpeciesTree.tre"
tree = load_phylogenetic_tree(tree_path)
species = [taxon.label for taxon in tree.taxon_namespace]

# Build cophenetic matrix
D = build_cophenetic_matrix(tree)

# Convert distances to covariances
G = convert_distances_to_covariances(D)

# Project to PSD
P = project_to_psd(jnp.array(G))

# Generate some example data
n = P.shape[0]
X_cov = jnp.ones((n, 1))  # Intercept only
y = jnp.random.normal(size=n)

# Fit null model
null_fit = fit_null_model(
    y=jnp.array(y),
    P=P,
    species=np.array(species),
    X_cov=X_cov,
    outcome="gaussian",
    method="SVI"
)

# Generate orthogroup data
og = jnp.random.normal(size=n)

# Test one orthogroup
samples = test_one_orthogroup(
    og=og,
    y=jnp.array(y),
    null_fit=null_fit,
    logistic=False
)
```

## Phylogenetic GWAS CLI Tool

For large-scale phylogenetic GWAS analysis of gene families, use the included CLI tool:

### Single Gene Family Analysis

```bash
# Test a single gene family
pixi run python phylo_gwas_cli.py \
    --phenotype phenotype_data.csv \
    --phylo-matrix covariance_matrix.txt \
    --species-list species_names.txt \
    --gene-tree OG0001234_tree.txt \
    --output-prefix OG0001234_results \
    --phenotype-column Eusocial \
    --verbose
```

### Required Input Files

1. **Phenotype file** (`--phenotype`): CSV/TSV with species names and phenotype columns
   - Must contain a species column (detected automatically: 'Species', 'Taxon', 'Organism')
   - Phenotype column specified with `--phenotype-column`
   - Supports binary (Yes/No, True/False, 1/0) and numeric phenotypes

2. **Phylogenetic relatedness matrix** (`--phylo-matrix`): Square matrix file (space/tab-delimited)
   - Rows and columns correspond to species in species list

---

## Orthogroup Analysis Runner (pipeline.py)

Use `orthoglmm/pipeline.py` to analyze a single orthogroup with robust defaults and explicit control over inference stability. Presets help simplify common runs.

Example:

```
pixi run python orthoglmm/pipeline.py \
  --orthogroup_id OG0002328 \
  --gene_tree_dir . \
  --species_list species_names.txt \
  --cov_matrix covariance_matrix.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial \
  --species_tree SpeciesTree.tre \
  --vi-guide-presence lowrank:8 --vi-guide-counts lowrank:8 \
  --beta-prior gaussian --beta-prior-sd 0.5 --likelihood-power 0.9 \
  --svi-steps 4000 \
  --svi-step-size 0.001 \
  --mvn-jitter 1e-3 \
  --posterior-samples 5000
```

### Presets
You can bundle sensible settings using `--preset`:

- `fast-screen`: presence-only, fewer SVI steps/samples, no node tests or canaries.
- `robust-main`: high-quality main tests (presence + counts), skip node tests.
- `full-discovery`: default behavior; runs everything configured by flags.
- `debug`: minimal steps/samples, verbose logging, light PPC.

Example fast screen:

```
pixi run python orthoglmm/pipeline.py \
  --preset fast-screen \
  --orthogroup_id OG0002328 \
  --gene_tree_dir . \
  --species_list species_names.txt \
  --cov_matrix covariance_matrix.txt \
  --phenotype_file GC_master.csv \
  --phenotype_column Eusocial
```

### Calibrated p-values (isotonic mapping)

For production runs we avoid per‑OG permutations by calibrating a z‑statistic to p via an isotonic map built from a null suite. This yields stable, monotone p‑values without rerunning canaries.

1) Build the calibrator from a null suite (recommended: parametric canaries, ≥30 OGs × 100–1000 repeats):

```
# Option A: use the helper script to run a null + build + report
bash null_test.sh

# Option B: build from one or more existing null directories (combine runs)
pixi run python analysis/build_isotonic_calibrator.py \
  --null-dir null_suite --null-dir null_suite_extra \
  --out calibrator_zbeta.json
```

2) Use the calibrator in pipeline runs (adds p_calibrated_isotonic to JSON):

```
pixi run python orthoglmm/pipeline.py ... --calibration-file calibrator_zbeta.json
```

3) Aggregate and compute FDR on calibrated p (even if pipeline didn’t add it):

```
pixi run python orthoglmm/concat_results.py \
  --results_glob 'results/OG*.json' \
  --summary_csv results/summary_main_tests.csv \
  --nodes_csv results/summary_node_tests.csv \
  --metrics_csv results/summary_metrics.csv \
  --calibrator calibrator_zbeta.json
```

4) QQ plots (now include λGC in titles and ‘calibrated iso’ curves):

```
pixi run python -m orthoglmm.qq_plots \
  --summary_csv results/summary_main_tests.csv \
  --nodes_csv results/summary_node_tests.csv \
  --outdir results/qq_plots
```

When to rebuild calibrator_zbeta.json
- Any material change to inference that affects the null distribution:
  - Priors (e.g., beta prior scale, variance priors), guides (meanfield vs low‑rank), or likelihood tempering (--likelihood-power)
  - Large changes to SVI budget (steps/samples) or model family defaults
  - Species set or covariance/relatedness matrix changes
  - Switching null permutation scheme (iid/clade/param) for the null suite
- Otherwise, you can reuse the same calibrator across batches.

The calibrator file is small and checked into the repo as calibrator_zbeta.json for convenience. If you update it, commit the new version and re‑run concat_results + qq_plots to refresh calibrated outputs.
pixi run python -m orthoglmm.tools summarize-og OG0002328.json --markdown
```

If installed as a package, you can also call the console script:

```
orthoglmm-tools --help
```

See `METHODOLOGY.md` for a cohesive narrative of the modeling and calibration choices.

Robust tuning flags:
- `--svi-steps`: number of SVI iterations (default 4000)
- `--svi-step-size`: Adam step size (default 0.001)
- `--mvn-jitter`: diagonal jitter added to phylogenetic MVNs (default 1e-3)
- `--posterior-samples`: draws from the variational guide (default 5000)

Output JSON schema (schema_version = 2):
- Human-readable keys:
  - `gene_presence_enrichment`: Logistic PMM; keys include `effect_logit`, `ci_logit`, `odds_ratio`, `ci_or`, `phylo_var_mean`, `convergence`.
  - `gene_copynumber_enrichment`: Poisson PMM; `effect_log_rate`, `ci_log_rate`, `rate_ratio`, `ci_rate_ratio`, `phylo_var_mean`, `convergence`.
  - `gene_duplication_enrichment` and `gene_loss_enrichment`: Poisson PMM with same fields as above (when applicable).
  - `phenotype_vs_gene_random_slope`: Logistic PMM with phylogenetic random slopes; includes slope/intercept variances.
- Node tests (`node_tests`): per clade, includes `clade_effect`, `clade_ci_low`, `clade_ci_high`, `clade_odds_ratio`, `clade_or_ci_low`, `clade_or_ci_high`, plus convergence info.
- Backward-compatible flat keys (e.g. `pa_enrichment_effect`) are also populated for legacy consumers.

Notes on effect scales:
- Logistic models: `effect_logit` is the log-odds coefficient; `odds_ratio = exp(effect_logit)` with 95% CI.
- Poisson models: `effect_log_rate` is the log-rate coefficient; `rate_ratio = exp(effect_log_rate)` with 95% CI.

---

## Concatenate Results and QC (λGC)

Use `orthoglmm/concat_results.py` to combine many `OG*.json` files into tidy CSVs and compute a genomic-control style λGC per test.

Examples:

```
# Concatenate per-OG JSON into tidy tables
pixi run python -m orthoglmm.concat_results \
  --results_glob 'OG*.json' \
  --summary_csv summary_main_tests.csv \
  --nodes_csv summary_node_tests.csv \
  --metrics_csv summary_metrics.csv

# Outputs
# - summary_main_tests.csv: one row per OG per main test
#   columns: orthogroup_id, test, family, effect, ci_low, ci_high,
#            ratio, ratio_point, ratio_ci_low, ratio_ci_high,
#            phylo_var_mean, convergence_stalled, stabilization_iter, final_loss,
#            z, pval, fdr
# - summary_node_tests.csv: clade-level results for node tests
# - summary_metrics.csv: per-test λGC and counts
```

λGC metric (quality control across many OGs):
- We compute Wald z = effect / SE, with SE ≈ (CI_high − CI_low) / (2 × 1.96), then λGC = median(z²)/0.456 (1 df).
- Interpretation:
  - ≈ 1: well-calibrated
  - > 1: inflation (possible unmodeled structure / underestimated variance)
  - < 1: conservative

   - Typically a covariance matrix from phylogenetic relationships

3. **Species list** (`--species-list`): One species name per line
   - Order must match phylogenetic matrix rows/columns

4. **Gene tree** (`--gene-tree`): Newick format tree file
   - Contains subset of species that have the gene family
   - Used for hierarchical testing of internal nodes

### Large-Scale Batch Processing (200k+ Orthogroups)

For genome-wide analysis across hundreds of thousands of orthogroups:

#### 1. Setup Directory Structure

```bash
# Create organized directory structure
mkdir -p phylo_gwas_results/{logs,individual_results,summary_tables,global_null}

# Your orthogroup trees should be in a directory like:
# orthogroup_trees/OG0000001_tree.txt
# orthogroup_trees/OG0000002_tree.txt
# ... (200k+ files)
```

#### 2. Generate Global Null Model (Run Once)

```bash
# Fit the global null model once - reuse across ALL orthogroups
pixi run python phylo_gwas_cli.py \
    --phenotype phenotype_data.csv \
    --phylo-matrix covariance_matrix.txt \
    --species-list species_names.txt \
    --gene-tree orthogroup_trees/OG0000001_tree.txt \
    --output-prefix phylo_gwas_results/global_null/global_null \
    --phenotype-column Eusocial \
    --global-null-model phylo_gwas_results/global_null/global_null_model.pkl \
    --verbose

echo "Global null model saved to: phylo_gwas_results/global_null/global_null_model.pkl"
echo "This will be reused for all 200k+ orthogroups!"
```

#### 3. Create Batch Processing Script

```bash
# Create batch processing script
cat > run_phylo_gwas_batch.sh << 'EOF'
#!/bin/bash

# Configuration
PHENOTYPE_FILE="phenotype_data.csv"
PHYLO_MATRIX="covariance_matrix.txt" 
SPECIES_LIST="species_names.txt"
PHENOTYPE_COLUMN="Eusocial"
GLOBAL_NULL_MODEL="phylo_gwas_results/global_null/global_null_model.pkl"
TREE_DIR="orthogroup_trees"
RESULTS_DIR="phylo_gwas_results/individual_results"
LOGS_DIR="phylo_gwas_results/logs"

# Array job parameters (adjust for your cluster)
TASK_ID=${SLURM_ARRAY_TASK_ID:-1}
BATCH_SIZE=100  # Process 100 orthogroups per job

# Calculate which orthogroups to process
START_IDX=$(( (TASK_ID - 1) * BATCH_SIZE + 1 ))
END_IDX=$(( TASK_ID * BATCH_SIZE ))

echo "Processing orthogroups $START_IDX to $END_IDX"

# Process batch of orthogroups
for i in $(seq $START_IDX $END_IDX); do
    # Format orthogroup ID with leading zeros
    OG_ID=$(printf "OG%07d" $i)
    TREE_FILE="$TREE_DIR/${OG_ID}_tree.txt"
    
    # Skip if tree file doesn't exist
    if [[ ! -f "$TREE_FILE" ]]; then
        echo "Skipping $OG_ID - tree file not found"
        continue
    fi
    
    echo "Processing $OG_ID..."
    
    # Run phylo GWAS
    pixi run python phylo_gwas_cli.py \
        --phenotype "$PHENOTYPE_FILE" \
        --phylo-matrix "$PHYLO_MATRIX" \
        --species-list "$SPECIES_LIST" \
        --gene-tree "$TREE_FILE" \
        --output-prefix "$RESULTS_DIR/$OG_ID" \
        --phenotype-column "$PHENOTYPE_COLUMN" \
        --global-null-model "$GLOBAL_NULL_MODEL" \
        --svi-steps 3000 \
        --num-draws 500 \
        --min-node-size 3 \
        2>&1 | tee "$LOGS_DIR/${OG_ID}.log"
    
    # Check if analysis completed successfully
    if [[ $? -eq 0 ]] && [[ -f "$RESULTS_DIR/${OG_ID}_results.csv" ]]; then
        echo "✅ $OG_ID completed successfully"
    else
        echo "❌ $OG_ID failed - check $LOGS_DIR/${OG_ID}.log"
    fi
done

echo "Batch $TASK_ID completed"
EOF

chmod +x run_phylo_gwas_batch.sh
```

#### 4. Submit Array Jobs (SLURM example)

```bash
# Create SLURM submission script
cat > submit_phylo_gwas.sbatch << 'EOF'
#!/bin/bash
#SBATCH --job-name=phylo_gwas
#SBATCH --array=1-2000          # 200k orthogroups / 100 per job = 2000 jobs
#SBATCH --time=2:00:00          # 2 hours per batch
#SBATCH --mem=8G                # 8GB RAM per job
#SBATCH --cpus-per-task=4       # 4 CPUs per job
#SBATCH --output=phylo_gwas_results/logs/batch_%A_%a.out
#SBATCH --error=phylo_gwas_results/logs/batch_%A_%a.err

# Run the batch processing script
./run_phylo_gwas_batch.sh
EOF

# Submit the array job
sbatch submit_phylo_gwas.sbatch
```

#### 5. Monitor Progress and Handle Failures

```bash
# Monitor job progress
cat > monitor_jobs.sh << 'EOF'
#!/bin/bash

RESULTS_DIR="phylo_gwas_results/individual_results"
LOGS_DIR="phylo_gwas_results/logs"

echo "📊 Phylogenetic GWAS Progress Report"
echo "=================================="

# Count completed analyses
COMPLETED=$(find $RESULTS_DIR -name "*_results.csv" | wc -l)
echo "✅ Completed: $COMPLETED orthogroups"

# Count failed analyses  
FAILED=$(find $LOGS_DIR -name "*.log" -exec grep -l "Error:" {} \; | wc -l)
echo "❌ Failed: $FAILED orthogroups"

# Show recent failures
echo ""
echo "Recent failures:"
find $LOGS_DIR -name "*.log" -exec grep -l "Error:" {} \; | tail -5 | while read logfile; do
    og_id=$(basename $logfile .log)
    echo "  - $og_id: $(grep "Error:" $logfile | head -1)"
done

# Estimate time remaining
TOTAL_EXPECTED=200000
if [[ $COMPLETED -gt 0 ]]; then
    PERCENT_DONE=$(echo "scale=2; $COMPLETED * 100 / $TOTAL_EXPECTED" | bc)
    echo ""
    echo "📈 Progress: $PERCENT_DONE% complete ($COMPLETED / $TOTAL_EXPECTED)"
fi

echo ""
echo "🔍 Check detailed logs in: $LOGS_DIR/"
echo "📁 Results are in: $RESULTS_DIR/"
EOF

chmod +x monitor_jobs.sh

# Run monitoring
./monitor_jobs.sh
```

#### 6. Merge Results and Identify Significant Associations

```bash
# Create results aggregation script
cat > aggregate_results.py << 'EOF'
#!/usr/bin/env python3
"""
Aggregate phylogenetic GWAS results across all orthogroups
"""

import pandas as pd
import numpy as np
import glob
import os
from pathlib import Path
import argparse

def aggregate_phylo_gwas_results(results_dir, output_prefix, p_threshold=0.05):
    """Aggregate results from all orthogroup analyses"""
    
    print("🔍 Aggregating phylogenetic GWAS results...")
    
    # Find all result files
    result_files = glob.glob(f"{results_dir}/*_results.csv")
    print(f"Found {len(result_files)} result files")
    
    if len(result_files) == 0:
        print("❌ No result files found!")
        return
    
    all_results = []
    failed_files = []
    
    for file_path in result_files:
        try:
            # Extract orthogroup ID from filename
            og_id = Path(file_path).stem.replace('_results', '')
            
            # Read results
            df = pd.read_csv(file_path)
            df['orthogroup_id'] = og_id
            
            all_results.append(df)
            
        except Exception as e:
            failed_files.append((file_path, str(e)))
            continue
    
    if failed_files:
        print(f"⚠️  Failed to read {len(failed_files)} files")
        with open(f"{output_prefix}_failed_files.txt", 'w') as f:
            for file_path, error in failed_files:
                f.write(f"{file_path}\t{error}\n")
    
    # Combine all results
    print("📊 Combining results...")
    combined_df = pd.concat(all_results, ignore_index=True)
    
    # Save complete results
    combined_df.to_csv(f"{output_prefix}_all_results.csv", index=False)
    print(f"💾 All results saved: {output_prefix}_all_results.csv")
    
    # Analyze significance patterns
    print("\n📈 SIGNIFICANCE ANALYSIS")
    print("=" * 50)
    
    # Root test significance
    root_tests = combined_df[combined_df['test_type'] == 'root_test']
    root_significant = root_tests[root_tests['p_bayes'] < p_threshold]
    
    print(f"🎯 ROOT TESTS (Gene Family Presence/Absence):")
    print(f"   Total orthogroups tested: {len(root_tests)}")
    print(f"   Significant (p < {p_threshold}): {len(root_significant)} ({len(root_significant)/len(root_tests)*100:.1f}%)")
    
    # Internal node significance
    internal_tests = combined_df[combined_df['test_type'] == 'internal_node']
    internal_significant = internal_tests[internal_tests['p_bayes'] < p_threshold]
    
    print(f"\n🔍 INTERNAL NODE TESTS (Phylogenetic Clades):")
    print(f"   Total nodes tested: {len(internal_tests)}")
    print(f"   Significant (p < {p_threshold}): {len(internal_significant)} ({len(internal_significant)/len(internal_tests)*100:.1f}%)")
    
    # Orthogroups with ANY significant association
    orthogroups_with_significance = combined_df[combined_df['p_bayes'] < p_threshold]['orthogroup_id'].nunique()
    total_orthogroups = combined_df['orthogroup_id'].nunique()
    
    print(f"\n🏆 OVERALL SUMMARY:")
    print(f"   Orthogroups with ANY significant association: {orthogroups_with_significance}/{total_orthogroups} ({orthogroups_with_significance/total_orthogroups*100:.1f}%)")
    
    # Top significant associations
    print(f"\n🔥 TOP SIGNIFICANT ASSOCIATIONS:")
    top_significant = combined_df[combined_df['p_bayes'] < p_threshold].sort_values('p_bayes').head(20)
    
    print(f"{'Orthogroup':<15} {'Test Type':<15} {'Test Label':<40} {'Effect':<8} {'P-value':<10}")
    print("-" * 90)
    
    for _, row in top_significant.iterrows():
        test_label = row.get('test_label', row.get('node_label', 'unknown'))[:38]
        print(f"{row['orthogroup_id']:<15} {row['test_type']:<15} {test_label:<40} {row['mean_effect']:>7.3f} {row['p_bayes']:>9.2e}")
    
    # Save filtered results
    significant_results = combined_df[combined_df['p_bayes'] < p_threshold]
    significant_results.to_csv(f"{output_prefix}_significant_results.csv", index=False)
    print(f"\n💾 Significant results saved: {output_prefix}_significant_results.csv")
    
    # Save summary by orthogroup
    orthogroup_summary = combined_df.groupby('orthogroup_id').agg({
        'p_bayes': ['min', 'count'],
        'mean_effect': lambda x: x[combined_df.loc[x.index, 'p_bayes'].idxmin()],  # Effect of most significant test
        'test_type': lambda x: list(x.unique())
    }).round(6)
    
    orthogroup_summary.columns = ['min_p_value', 'num_tests', 'best_effect', 'test_types']
    orthogroup_summary['significant'] = orthogroup_summary['min_p_value'] < p_threshold
    orthogroup_summary = orthogroup_summary.sort_values('min_p_value')
    
    orthogroup_summary.to_csv(f"{output_prefix}_orthogroup_summary.csv")
    print(f"💾 Orthogroup summary saved: {output_prefix}_orthogroup_summary.csv")
    
    return combined_df, significant_results, orthogroup_summary

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate phylogenetic GWAS results")
    parser.add_argument("--results-dir", required=True, help="Directory containing individual result files")
    parser.add_argument("--output-prefix", required=True, help="Output file prefix")
    parser.add_argument("--p-threshold", type=float, default=0.05, help="P-value threshold for significance")
    
    args = parser.parse_args()
    
    aggregate_phylo_gwas_results(args.results_dir, args.output_prefix, args.p_threshold)
EOF

chmod +x aggregate_results.py
```

#### 7. Run Final Analysis

```bash
# Aggregate all results
pixi run python aggregate_results.py \
    --results-dir phylo_gwas_results/individual_results \
    --output-prefix phylo_gwas_results/summary_tables/genome_wide_results \
    --p-threshold 0.05

# This creates:
# - genome_wide_results_all_results.csv (all tests)
# - genome_wide_results_significant_results.csv (p < 0.05 only)  
# - genome_wide_results_orthogroup_summary.csv (best result per orthogroup)

echo "🎉 Phylogenetic GWAS analysis complete!"
echo "📊 Check results in: phylo_gwas_results/summary_tables/"
```

#### 8. Advanced Analysis Options

```bash
# Multiple testing correction with Bonferroni
pixi run python -c "
import pandas as pd
import numpy as np

# Load results
df = pd.read_csv('phylo_gwas_results/summary_tables/genome_wide_results_all_results.csv')

# Apply Bonferroni correction
n_tests = len(df)
bonferroni_threshold = 0.05 / n_tests
df['bonferroni_significant'] = df['p_bayes'] < bonferroni_threshold

print(f'Bonferroni threshold: {bonferroni_threshold:.2e}')
print(f'Bonferroni significant tests: {df[\"bonferroni_significant\"].sum()}')

# Save with correction
df.to_csv('phylo_gwas_results/summary_tables/genome_wide_results_with_corrections.csv', index=False)
"

# Generate summary statistics
pixi run python -c "
import pandas as pd
import matplotlib.pyplot as plt

# Load orthogroup summary
summary = pd.read_csv('phylo_gwas_results/summary_tables/genome_wide_results_orthogroup_summary.csv')

print('📊 FINAL SUMMARY STATISTICS')
print('=' * 40)
print(f'Total orthogroups analyzed: {len(summary)}')
print(f'Orthogroups with significant associations: {summary[\"significant\"].sum()}')
print(f'Percentage significant: {summary[\"significant\"].mean()*100:.2f}%')
print(f'Median p-value: {summary[\"min_p_value\"].median():.2e}')
print(f'Most significant p-value: {summary[\"min_p_value\"].min():.2e}')
"
```

### Output Files Explained

Each orthogroup analysis produces:
- `{OGID}_results.csv`: Summary table with all test results
- `{OGID}_full_results.pkl`: Complete results including posterior samples

The aggregated analysis produces:
- `genome_wide_results_all_results.csv`: All individual tests across all orthogroups
- `genome_wide_results_significant_results.csv`: Only significant associations
- `genome_wide_results_orthogroup_summary.csv`: Best result per orthogroup

### Performance Considerations

- **Memory**: Each job uses ~8GB RAM for typical datasets
- **Runtime**: ~1-2 minutes per orthogroup (highly variable by tree size)
- **Storage**: ~50KB per orthogroup result file (10GB total for 200k orthogroups)
- **Global null model reuse**: Saves ~30 seconds per orthogroup
- **Parallelization**: Scale array jobs based on cluster capacity

## Nextflow Pipeline Integration

For Nextflow users, we provide a dedicated post-hoc aggregation script and example pipeline:

### Post-hoc Result Combination

After running individual orthogroup analyses through Nextflow, combine results using:

```bash
# Combine all results from Nextflow output
python combine_phylo_gwas_results.py \
    --results-pattern "phylo_gwas_output/*/OG*_results.csv" \
    --output-prefix combined_results/genome_wide_analysis \
    --p-threshold 0.05 \
    --max-workers 8 \
    --compute-fdr \
    --verbose

# Or from a specific directory
python combine_phylo_gwas_results.py \
    --results-dir phylo_gwas_output \
    --output-prefix combined_results/genome_wide_analysis \
    --verbose
```

### Output Files from Combination

The combination script produces comprehensive output files:

- **`genome_wide_analysis_all_results.csv`**: All individual tests across all orthogroups
- **`genome_wide_analysis_significant_results.csv`**: Only significant associations (p < threshold)
- **`genome_wide_analysis_orthogroup_summary.csv`**: Best result per orthogroup (critical for prioritization)
- **`genome_wide_analysis_summary_statistics.csv`**: Overall analysis statistics
- **`genome_wide_analysis_analysis_report.txt`**: Human-readable comprehensive report
- **`genome_wide_analysis_failed_files.txt`**: Log of any failed analyses (if any)

### Example Nextflow Pipeline

See `nextflow_example.nf` for a complete pipeline that:
1. Generates a global null model (once)
2. Runs phylogenetic GWAS on each orthogroup in parallel  
3. Combines all results for genome-wide analysis

```bash
# Run the example pipeline
nextflow run nextflow_example.nf \
    --phenotype_file phenotype_data.csv \
    --phylo_matrix covariance_matrix.txt \
    --species_list species_names.txt \
    --orthogroup_trees "orthogroup_trees/*.txt" \
    --phenotype_column Eusocial \
    --output_dir phylo_gwas_results
```

### Key Features of the Combination Script

- **Parallel Processing**: Uses multiple workers to read result files efficiently
- **Robust Error Handling**: Tracks and reports failed analyses
- **Comprehensive Statistics**: Detailed breakdown by test type and significance levels  
- **Memory Efficient**: Processes large datasets without loading everything into memory
- **FDR Correction**: Optional False Discovery Rate corrections for multiple testing
- **Flexible Input**: Accepts glob patterns or directory paths
- **Rich Output**: Multiple file formats for different downstream analyses

### Scaling Considerations

For 200k+ orthogroups:
- **Combination time**: ~5-10 minutes for 200k orthogroups on 8 cores
- **Memory usage**: ~2-4GB RAM during combination
- **Output size**: ~500MB for combined results (200k orthogroups)
- **Parallel processing**: Scales linearly with number of CPU cores

### Advanced Nextflow Integration Details

#### Multi-level Testing Strategy

The CLI tool and combination script handle the complexity of testing **both orthogroups AND their internal nodes**:

1. **Root Test**: Gene family presence vs absence across ALL species
   - Tests whether having this gene family associates with the phenotype
   - Uses all species (those with and without the gene family)

2. **Internal Node Tests**: Phylogenetic clade associations  
   - Tests specific evolutionary clades within the gene family tree
   - Uses only species that HAVE the gene family
   - Tests whether being in specific clades correlates with phenotype

#### Complete Nextflow Workflow Example

```bash
# 1. Prepare your data structure
mkdir -p {orthogroup_trees,phylo_gwas_output}

# Your orthogroup trees should be named like:
# orthogroup_trees/OG0000001_tree.txt
# orthogroup_trees/OG0000002_tree.txt
# ... (200k+ files)

# 2. Create Nextflow configuration
cat > nextflow.config << 'EOF'
process {
    executor = 'slurm'
    queue = 'your_queue'
    
    withName:GENERATE_GLOBAL_NULL {
        cpus = 4
        memory = '16 GB'
        time = '1h'
    }
    
    withName:PHYLO_GWAS_ORTHOGROUP {
        cpus = 4
        memory = '8 GB' 
        time = '30m'
        errorStrategy = 'retry'
        maxRetries = 2
    }
    
    withName:COMBINE_RESULTS {
        cpus = 8
        memory = '16 GB'
        time = '2h'
    }
}

params {
    max_forks = 500  // Adjust based on cluster capacity
}
EOF

# 3. Run the complete pipeline
nextflow run nextflow_example.nf \
    --phenotype_file GC_master.csv \
    --phylo_matrix covariance_matrix.txt \
    --species_list species_names.txt \
    --orthogroup_trees "orthogroup_trees/OG*.txt" \
    --phenotype_column Eusocial \
    --output_dir phylo_gwas_output \
    -c nextflow.config \
    -resume
```

#### Understanding the Output Structure

After Nextflow completion, you'll have:

```
phylo_gwas_output/
├── global_null/
│   └── global_null_model.pkl          # Reused across all orthogroups
├── individual_results/
│   ├── OG0000001_results.csv          # 200k+ individual result files
│   ├── OG0000001_full_results.pkl     # Full posterior samples
│   ├── OG0000002_results.csv
│   └── ...
└── combined_results/
    ├── genome_wide_all_results.csv           # ALL tests (root + internal nodes)
    ├── genome_wide_significant_results.csv   # Only significant (p < 0.05)
    ├── genome_wide_orthogroup_summary.csv    # Best result per orthogroup
    ├── genome_wide_summary_statistics.csv    # Overall statistics
    ├── genome_wide_analysis_report.txt       # Human-readable report
    └── genome_wide_failed_files.txt          # Failed analyses (if any)
```

#### Key Insights from Combined Results

The **`genome_wide_orthogroup_summary.csv`** is your most important file for prioritization:

```csv
orthogroup_id,min_p_value,num_tests,num_significant,best_test_type,best_test_label,best_effect,significant,has_significant_root,has_significant_internal
OG0001234,2.34e-15,87,45,internal_node,clade:Apis_mellifera+Bombus_impatiens,1.245,True,False,True
OG0005678,1.45e-12,23,12,root_test,OG0005678_presence,-0.834,True,True,True
...
```

This tells you:
- **Which orthogroups** have ANY significant association
- **What type of test** was most significant (root vs internal node)
- **Which specific clade** (if internal node test)
- **Effect direction** (positive/negative association with phenotype)
- **Whether root test significant** (gene family presence matters)
- **Whether internal nodes significant** (specific clades matter)

#### Interpreting Results for Biological Discovery

1. **Root-significant orthogroups**: Gene families where presence/absence correlates with phenotype
   - Look for: Gene ontology enrichment
   - Consider: Essential vs accessory genes

2. **Internal-node-significant orthogroups**: Gene families where specific evolutionary clades matter
   - Look for: Clade-specific functional divergence  
   - Consider: Neo-functionalization events

3. **Both-significant orthogroups**: Most interesting for detailed follow-up
   - Both gene family evolution AND presence/absence matter
   - Prime candidates for experimental validation

#### Performance Monitoring During Large Runs

```bash
# Monitor progress during pipeline execution
watch -n 60 'echo "Completed: $(find phylo_gwas_output/individual_results -name "*_results.csv" | wc -l) / 200000 orthogroups"'

# Check for failed jobs
find phylo_gwas_output/individual_results -name "*.log" -exec grep -l "Error:" {} \; | wc -l

# Estimate completion time
echo "$(find phylo_gwas_output/individual_results -name "*_results.csv" | wc -l) completed so far"
```

#### Troubleshooting Common Issues

1. **Out of memory errors**: Reduce `--num-draws` and `--svi-steps` for smaller trees
2. **Tree parsing failures**: Check Newick format and species name matching
3. **Slow global null model**: This is normal - reused across all orthogroups saves time overall
4. **Many non-significant results**: Expected - most gene families won't associate with phenotype
5. **NaN ELBO values**: Indicates numerical instability during SVI. The pipeline warns and
   removes these from the recorded trajectory; consider tightening priors or checking the
   covariance matrix if this persists

#### Post-Analysis Prioritization Strategy

```bash
# Extract top candidate orthogroups for follow-up
pixi run python -c "
import pandas as pd

# Load orthogroup summary
df = pd.read_csv('phylo_gwas_output/combined_results/genome_wide_orthogroup_summary.csv')

# Priority 1: Genome-wide significant with Bonferroni correction
bonferroni_threshold = 0.05 / len(df)
priority1 = df[df['min_p_value'] < bonferroni_threshold]
print(f'Priority 1 (Bonferroni significant): {len(priority1)} orthogroups')

# Priority 2: Strong signal (p < 1e-6) with both root and internal significance  
priority2 = df[(df['min_p_value'] < 1e-6) & df['has_significant_root'] & df['has_significant_internal']]
print(f'Priority 2 (Strong + both test types): {len(priority2)} orthogroups')

# Priority 3: Consistent internal node signals (many significant internal nodes)
priority3 = df[(df['min_p_value'] < 1e-4) & (df['num_significant'] > df['num_tests'] * 0.5)]
print(f'Priority 3 (Consistent internal signals): {len(priority3)} orthogroups')

# Save prioritized lists
priority1.to_csv('priority1_orthogroups.csv', index=False)
priority2.to_csv('priority2_orthogroups.csv', index=False)  
priority3.to_csv('priority3_orthogroups.csv', index=False)
"
```

## Modules

### Phylogenetic Relatedness

- `load_phylogenetic_tree(tree_path: str) -> dendropy.Tree`: Load a phylogenetic tree from a file.
- `build_cophenetic_matrix(tree: dendropy.Tree) -> np.ndarray`: Build a cophenetic matrix of MRCA-distances from a phylogenetic tree.
- `convert_distances_to_covariances(D: np.ndarray) -> np.ndarray`: Convert distances to covariances under Brownian Motion model.
- `project_to_psd(P: jnp.ndarray, epsilon: float = 1e-4) -> jnp.ndarray`: Project a matrix to the Positive Semi-Definite (PSD) cone.

### Null Model

- `fit_null_model(...)`: Fit the baseline null model with phylogenetic random effect.

### Linear Mixed Models

- `phylo_ordinal(...)`: Phylogenetic ordinal model.
- `phylo_multinomial(...)`: Phylogenetic multinomial model.
- `test_one_orthogroup(...)`: Test one orthogroup in the model.
