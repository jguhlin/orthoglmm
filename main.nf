#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// ---
// --- Main pipeline parameters ---
// ---
params.gene_trees       = "data/OG*_tree.txt"
params.phenotype_file   = "GC_master.csv"
params.species_list     = "species_names_new.txt"
params.cov_matrix       = "covariance_matrix_new_regularized.txt"
params.phenotype_column = "Eusocial"
params.species_tree     = "SpeciesTree.tre"
params.output_dir       = "nextflow_results"

// Robust inference tuning (passed through to pipeline.py)
params.svi_steps         = 4000
params.svi_step_size     = 0.001
params.mvn_jitter        = 1e-3
params.posterior_samples = 5000
params.run_node_tests    = true
params.min_clade_size    = 10

// ---
// --- Workflow Definition ---
// ---
workflow {
    // 1. Create a channel that emits each orthogroup tree file
    Channel
        .fromPath(params.gene_trees)
        .ifEmpty { error "No gene tree files found matching: ${params.gene_trees}" }
        .set { ch_gene_trees }

    // 2. Run the analysis for each orthogroup in parallel
    run_pipeline(ch_gene_trees)

    // 3. Concatenate JSONs into tidy CSVs using the built-in tool
    concat_results(run_pipeline.out.results)
}

// ---
// --- Process Definition ---
// ---
process run_pipeline {
    publishDir "${params.output_dir}/logs/${task.process.toLowerCase()}/", mode: 'copy', pattern: ".command.*"
    publishDir "${params.output_dir}/results/", mode: 'copy', pattern: "*.json"

    input:
    path gene_tree

    output:
    path "*.json", emit: results

    script:
    def orthogroup_id = gene_tree.name.replace("_tree.txt", "")
    """
    pixi run python orthoglmm/pipeline.py \
        --orthogroup_id ${orthogroup_id} \
        --gene_tree_dir . \
        --species_list ${baseDir}/${params.species_list} \
        --cov_matrix ${baseDir}/${params.cov_matrix} \
        --phenotype_file ${baseDir}/${params.phenotype_file} \
        --phenotype_column ${params.phenotype_column} \
        --species_tree ${baseDir}/${params.species_tree} \
        --svi-steps ${params.svi_steps} \
        --svi-step-size ${params.svi_step_size} \
        --mvn-jitter ${params.mvn_jitter} \
        --posterior-samples ${params.posterior_samples} \
        ${params.run_node_tests ? '--run-node-tests' : '--no-run-node-tests'} \
        --min_clade_size ${params.min_clade_size} \
        --output_file ${orthogroup_id}.json
    """
}

process concat_results {
    publishDir "${params.output_dir}/", mode: 'copy', pattern: "summary_*.csv"

    input:
    path jsons

    output:
    path "summary_*.csv"

    when:
    jsons.size() > 0

    script:
    """
    python -m orthoglmm.concat_results \
      --results_glob "*.json" \
      --summary_csv summary_main_tests.csv \
      --nodes_csv summary_node_tests.csv \
      --metrics_csv summary_metrics.csv
    """
}
