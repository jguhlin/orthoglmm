#!/usr/bin/env nextflow
/*
 * Phylogenetic GWAS Pipeline with Spectral Regularization
 * 
 * This pipeline implements the spectral regularization approach for
 * phylogenetic GWAS across hundreds of thousands of orthogroups.
 * 
 * Usage:
 *   nextflow run nextflow_spectral.nf \
 *     --phenotype_file GC_master.csv \
 *     --phylo_matrix covariance_matrix.txt \
 *     --species_list species_names.txt \
 *     --orthogroup_dir data/orthogroups \
 *     --output_dir results
 */

// Pipeline parameters
params.phenotype_file = "GC_master.csv"
params.phylo_matrix = "covariance_matrix.txt"
params.species_list = "species_names.txt"
params.orthogroup_dir = "data/orthogroups"
params.output_dir = "results"
params.eigenval_threshold = 0.01
params.min_clade_size = 3
params.max_nodes_per_og = null  // Test all nodes by default
params.batch_size = 100  // Process orthogroups in batches

// Spectral regularization process
process spectralRegularization {
    publishDir "${params.output_dir}/matrices", mode: 'copy'
    
    input:
    path phylo_matrix
    
    output:
    path "covariance_regularized.txt", emit: regularized_matrix
    path "regularization_info.json", emit: reg_info
    
    script:
    """
    python ${projectDir}/spectral_regularization.py \
        --input ${phylo_matrix} \
        --output covariance_regularized.txt \
        --threshold ${params.eigenval_threshold} \
        --save-info regularization_info.json
    """
}

// Split orthogroups into batches
process createBatches {
    input:
    path orthogroup_dir
    
    output:
    path "og_batches/*.txt", emit: batches
    
    script:
    """
    mkdir -p og_batches
    
    # Find all orthogroup tree files
    find ${orthogroup_dir} -name "OG*.txt" -o -name "OG*.tre" | sort > all_orthogroups.txt
    
    # Split into batches
    split -l ${params.batch_size} -d -a 6 all_orthogroups.txt og_batches/batch_
    
    # Add .txt extension
    for f in og_batches/batch_*; do
        mv "\$f" "\${f}.txt"
    done
    """
}

// Process a batch of orthogroups
process processBatch {
    publishDir "${params.output_dir}/batch_results", mode: 'copy'
    
    tag "${batch.baseName}"
    
    input:
    path batch
    path phenotype_file
    path regularized_matrix
    path species_list
    
    output:
    path "${batch.baseName}_results.csv", emit: results
    path "${batch.baseName}_summary.txt", emit: summary
    
    script:
    """
    # Process each orthogroup in the batch
    mkdir -p temp_results
    
    while read -r og_file; do
        og_name=\$(basename "\$og_file" | sed 's/\\.[^.]*\$//')
        
        echo "Processing \$og_name..."
        
        python ${projectDir}/phylo_gwas_spectral_fixed.py \
            --phenotype ${phenotype_file} \
            --phylo-matrix ${regularized_matrix} \
            --species-list ${species_list} \
            --gene-tree "\$og_file" \
            --output-prefix "temp_results/\$og_name" \
            --min-clade-size ${params.min_clade_size} \
            ${params.max_nodes_per_og ? "--max-nodes ${params.max_nodes_per_og}" : ""} \
            || echo "Failed: \$og_name" >> failed_ogs.txt
    done < ${batch}
    
    # Combine results for this batch
    echo "orthogroup,test_label,test_type,n_total,n_with_gene,n_without_gene,mean_effect,ci_lower,ci_upper,p_bayes_raw,p_corrected,strong_evidence,effective_dof,matrix_condition" > ${batch.baseName}_results.csv
    
    for result_file in temp_results/*_spectral_fixed_results.csv; do
        if [ -f "\$result_file" ]; then
            og_name=\$(basename "\$result_file" | sed 's/_spectral_fixed_results.csv\$//')
            tail -n +2 "\$result_file" | sed "s/^/\$og_name,/" >> ${batch.baseName}_results.csv
        fi
    done
    
    # Create summary
    total=\$(wc -l < ${batch})
    processed=\$(ls temp_results/*_spectral_fixed_results.csv 2>/dev/null | wc -l)
    failed=\$([ -f failed_ogs.txt ] && wc -l < failed_ogs.txt || echo 0)
    
    echo "Batch: ${batch.baseName}" > ${batch.baseName}_summary.txt
    echo "Total orthogroups: \$total" >> ${batch.baseName}_summary.txt
    echo "Successfully processed: \$processed" >> ${batch.baseName}_summary.txt
    echo "Failed: \$failed" >> ${batch.baseName}_summary.txt
    """
}

// Aggregate all results
process aggregateResults {
    publishDir "${params.output_dir}", mode: 'copy'
    
    input:
    path "batch_results/*_results.csv"
    path "batch_results/*_summary.txt"
    
    output:
    path "all_phylo_gwas_results.csv", emit: all_results
    path "significant_results.csv", emit: significant
    path "pipeline_summary.txt", emit: summary
    path "result_statistics.json", emit: statistics
    
    script:
    """
    # Combine all batch results
    echo "orthogroup,test_label,test_type,n_total,n_with_gene,n_without_gene,mean_effect,ci_lower,ci_upper,p_bayes_raw,p_corrected,strong_evidence,effective_dof,matrix_condition" > all_phylo_gwas_results.csv
    
    for f in batch_results/*_results.csv; do
        tail -n +2 "\$f" >> all_phylo_gwas_results.csv
    done
    
    # Extract significant results
    python -c "
import pandas as pd

# Load results
results = pd.read_csv('all_phylo_gwas_results.csv')

# Filter significant
significant = results[
    (results['p_corrected'] < 0.05) & 
    (results['strong_evidence'] == True)
]

# Save
significant.to_csv('significant_results.csv', index=False)

# Calculate statistics
stats = {
    'total_tests': len(results),
    'total_orthogroups': results['orthogroup'].nunique(),
    'significant_tests': len(significant),
    'significant_orthogroups': significant['orthogroup'].nunique(),
    'significance_rate': len(significant) / len(results) if len(results) > 0 else 0,
    'mean_effective_dof': results['effective_dof'].mean(),
    'mean_matrix_condition': results['matrix_condition'].mean()
}

# Root vs internal node stats
root_tests = results[results['test_type'].str.contains('root')]
internal_tests = results[results['test_type'].str.contains('internal')]

stats['root_tests'] = {
    'total': len(root_tests),
    'significant': len(root_tests[root_tests['p_corrected'] < 0.05]),
    'rate': len(root_tests[root_tests['p_corrected'] < 0.05]) / len(root_tests) if len(root_tests) > 0 else 0
}

stats['internal_tests'] = {
    'total': len(internal_tests),
    'significant': len(internal_tests[internal_tests['p_corrected'] < 0.05]),
    'rate': len(internal_tests[internal_tests['p_corrected'] < 0.05]) / len(internal_tests) if len(internal_tests) > 0 else 0
}

import json
with open('result_statistics.json', 'w') as f:
    json.dump(stats, f, indent=2)

print(f'Total tests: {stats[\"total_tests\"]}')
print(f'Significant: {stats[\"significant_tests\"]} ({stats[\"significance_rate\"]:.1%})')
print(f'Orthogroups with significant hits: {stats[\"significant_orthogroups\"]}')
"
    
    # Create summary
    echo "=== Phylogenetic GWAS Pipeline Summary ===" > pipeline_summary.txt
    echo "" >> pipeline_summary.txt
    
    # Batch summaries
    echo "Batch Processing:" >> pipeline_summary.txt
    cat batch_results/*_summary.txt >> pipeline_summary.txt
    echo "" >> pipeline_summary.txt
    
    # Overall statistics
    echo "Overall Results:" >> pipeline_summary.txt
    python -c "
import json
with open('result_statistics.json') as f:
    stats = json.load(f)
    
print(f'Total tests performed: {stats[\"total_tests\"]}')
print(f'Total orthogroups tested: {stats[\"total_orthogroups\"]}')
print(f'Significant tests: {stats[\"significant_tests\"]} ({stats[\"significance_rate\"]:.1%})')
print(f'Orthogroups with significant hits: {stats[\"significant_orthogroups\"]}')
print(f'Mean effective DOF: {stats[\"mean_effective_dof\"]:.1f}')
print(f'Mean matrix condition: {stats[\"mean_matrix_condition\"]:.2e}')
print()
print(f'Root node tests: {stats[\"root_tests\"][\"total\"]} total, {stats[\"root_tests\"][\"significant\"]} significant ({stats[\"root_tests\"][\"rate\"]:.1%})')
print(f'Internal node tests: {stats[\"internal_tests\"][\"total\"]} total, {stats[\"internal_tests\"][\"significant\"]} significant ({stats[\"internal_tests\"][\"rate\"]:.1%})')
" >> pipeline_summary.txt
    """
}

// Visualization and reporting
process createReport {
    publishDir "${params.output_dir}/report", mode: 'copy'
    
    input:
    path results
    path statistics
    path reg_info
    
    output:
    path "phylo_gwas_report.html"
    path "*.png"
    
    script:
    """
    python ${projectDir}/create_spectral_report.py \
        --results ${results} \
        --statistics ${statistics} \
        --reg-info ${reg_info} \
        --output phylo_gwas_report.html
    """
}

// Main workflow
workflow {
    // Regularize phylogenetic matrix
    regularized = spectralRegularization(file(params.phylo_matrix))
    
    // Create batches
    batches = createBatches(file(params.orthogroup_dir))
    
    // Process batches in parallel
    batch_results = processBatch(
        batches.flatten(),
        file(params.phenotype_file),
        regularized.regularized_matrix,
        file(params.species_list)
    )
    
    // Aggregate results
    aggregated = aggregateResults(
        batch_results.results.collect(),
        batch_results.summary.collect()
    )
    
    // Create report
    createReport(
        aggregated.significant,
        aggregated.statistics,
        regularized.reg_info
    )
}

// Workflow completion
workflow.onComplete {
    println "Pipeline completed!"
    println "Results saved to: ${params.output_dir}"
    println "Significant results: ${params.output_dir}/significant_results.csv"
    println "Full report: ${params.output_dir}/report/phylo_gwas_report.html"
}