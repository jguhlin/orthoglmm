#!/usr/bin/env nextflow

/*
 * Phylogenetic GWAS Pipeline for Orthofinder Gene Families
 * 
 * This pipeline runs phylogenetic GWAS analysis across all orthogroups
 * and combines results for genome-wide analysis
 */

nextflow.enable.dsl = 2

// Parameters
params.phenotype_file = "phenotype_data.csv"
params.phylo_matrix = "covariance_matrix.txt"
params.species_list = "species_names.txt"
params.phenotype_column = "Eusocial"
params.orthogroup_trees = "orthogroup_trees/*.txt"
params.output_dir = "phylo_gwas_results"
params.global_null_model = null  // Will be generated if not provided
params.svi_steps = 3000
params.num_draws = 500
params.min_node_size = 3
params.p_threshold = 0.05

// Process to generate global null model (run once)
process GENERATE_GLOBAL_NULL {
    publishDir "${params.output_dir}/global_null", mode: 'copy'
    
    input:
    path phenotype_file
    path phylo_matrix
    path species_list
    path sample_tree  // Just use first tree as example
    
    output:
    path "global_null_model.pkl"
    
    script:
    """
    python ${projectDir}/phylo_gwas_cli.py \\
        --phenotype ${phenotype_file} \\
        --phylo-matrix ${phylo_matrix} \\
        --species-list ${species_list} \\
        --gene-tree ${sample_tree} \\
        --output-prefix global_null \\
        --phenotype-column ${params.phenotype_column} \\
        --global-null-model global_null_model.pkl \\
        --svi-steps ${params.svi_steps} \\
        --num-draws ${params.num_draws} \\
        --verbose
    """
}

// Main process to analyze each orthogroup
process PHYLO_GWAS_ORTHOGROUP {
    tag "${orthogroup_id}"
    publishDir "${params.output_dir}/individual_results", mode: 'copy'
    
    input:
    path phenotype_file
    path phylo_matrix
    path species_list
    path global_null_model
    tuple val(orthogroup_id), path(gene_tree)
    
    output:
    tuple val(orthogroup_id), path("${orthogroup_id}_results.csv"), path("${orthogroup_id}_full_results.pkl")
    
    script:
    """
    python ${projectDir}/phylo_gwas_cli.py \\
        --phenotype ${phenotype_file} \\
        --phylo-matrix ${phylo_matrix} \\
        --species-list ${species_list} \\
        --gene-tree ${gene_tree} \\
        --output-prefix ${orthogroup_id} \\
        --phenotype-column ${params.phenotype_column} \\
        --global-null-model ${global_null_model} \\
        --svi-steps ${params.svi_steps} \\
        --num-draws ${params.num_draws} \\
        --min-node-size ${params.min_node_size}
    """
}

// Process to combine all results
process COMBINE_RESULTS {
    publishDir "${params.output_dir}/combined_results", mode: 'copy'
    
    input:
    path "results/*"  // All CSV result files
    
    output:
    path "genome_wide_*"
    
    script:
    """
    python ${projectDir}/combine_phylo_gwas_results.py \\
        --results-pattern "results/*_results.csv" \\
        --output-prefix genome_wide \\
        --p-threshold ${params.p_threshold} \\
        --max-workers ${task.cpus} \\
        --compute-fdr \\
        --verbose
    """
}

// Main workflow
workflow {
    // Input channels
    phenotype_ch = Channel.fromPath(params.phenotype_file)
    phylo_matrix_ch = Channel.fromPath(params.phylo_matrix)
    species_list_ch = Channel.fromPath(params.species_list)
    
    // Orthogroup trees channel
    orthogroup_trees_ch = Channel
        .fromPath(params.orthogroup_trees)
        .map { file -> 
            def orthogroup_id = file.baseName.replaceAll('_tree', '')
            [orthogroup_id, file]
        }
    
    // Generate or use existing global null model
    if (params.global_null_model) {
        global_null_ch = Channel.fromPath(params.global_null_model)
    } else {
        // Take first tree as sample for global null model generation
        sample_tree_ch = orthogroup_trees_ch.first().map { it[1] }
        
        global_null_ch = GENERATE_GLOBAL_NULL(
            phenotype_ch,
            phylo_matrix_ch, 
            species_list_ch,
            sample_tree_ch
        )
    }
    
    // Run phylogenetic GWAS for each orthogroup
    results_ch = PHYLO_GWAS_ORTHOGROUP(
        phenotype_ch,
        phylo_matrix_ch,
        species_list_ch,
        global_null_ch,
        orthogroup_trees_ch
    )
    
    // Collect all CSV results for combining
    csv_results_ch = results_ch.map { orthogroup_id, csv_file, pkl_file -> csv_file }
    
    // Combine all results
    COMBINE_RESULTS(csv_results_ch.collect())
}