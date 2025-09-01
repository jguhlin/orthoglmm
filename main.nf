#!/usr/bin/env nextflow
nextflow.enable.dsl=2

// ---
// --- Main pipeline parameters ---
// ---
params.gene_trees = "data/OG*.txt"
params.phenotype_file = "GC_master.csv"
params.species_list = "species_names_new.txt"
params.cov_matrix = "covariance_matrix_new_regularized.txt"
params.phenotype_column = "Eusocial"
params.output_dir = "nextflow_results"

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

    // 3. Collect the JSON results and create a summary CSV
    ch_gene_trees.collect()
        .map { it -> it.name.replace("_tree.txt", "") }
        .set { ch_ortho_ids }

    run_pipeline.out.results
        .join(ch_ortho_ids)
        .map { result_file, ortho_id ->
            def result_json = new groovy.json.JsonSlurper().parseText(result_file.text)
            result_json.orthogroup_id = ortho_id
            return result_json
        }
        .collect()
        .map { results_list ->
            // Convert list of JSON objects to a CSV file
            def header = "orthogroup_id,pa_effect,pa_ci_low,pa_ci_high,cn_effect,cn_ci_low,cn_ci_high,error\n"
            def csv_lines = results_list.collect {
                res ->
                [   res.orthogroup_id,
                    res.pa_effect ?: 'NA',
                    res.pa_ci_low ?: 'NA',
                    res.pa_ci_high ?: 'NA',
                    res.cn_effect ?: 'NA',
                    res.cn_ci_low ?: 'NA',
                    res.cn_ci_high ?: 'NA',
                    res.error ? "\"${res.error}\"" : 'NA'
                ].join(",")
            }
            return header + csv_lines.join("\n")
        }
        .set { ch_csv_content }

    // 4. Save the final CSV file
    ch_csv_content.view { it -> file("${params.output_dir}/summary_results.csv").write(it) }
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
    python orthoglmm/pipeline.py \
        --orthogroup_id ${orthogroup_id} \
        --gene_tree_dir .
        --phenotype_file ${baseDir}/${params.phenotype_file} \
        --species_list ${baseDir}/${params.species_list} \
        --cov_matrix ${baseDir}/${params.cov_matrix} \
        --phenotype_column ${params.phenotype_column} > ${orthogroup_id}.json
    """
}
