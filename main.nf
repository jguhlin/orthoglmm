#!/usr/bin/env nextflow
nextflow.enable.dsl=2

params.mode = params.mode ?: 'legacy'
// filter/verify params
params.trait            = params.trait ?: params.phenotype_column
params.traits_csv       = params.traits_csv ?: null
params.busco_column     = params.busco_column ?: 'BUSCO'
params.covariate_columns = params.covariate_columns ?: 'GC'
params.bridge_scale     = params.bridge_scale ?: 5.0
params.bridge_r2_disable = params.bridge_r2_disable ?: 0.95
params.gene_tree_glob   = params.gene_trees
params.top_n            = params.top_n ?: 2000
params.n_null           = params.n_null ?: 200000
params.target_branches  = params.target_branches ?: ''
// Optional count-matrix for matrix-mode solver runs (no gene trees)
params.count_matrix     = params.count_matrix ?: null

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
params.node_posterior_samples = 500
params.run_node_tests    = true
params.min_clade_size    = 10
params.max_node_tests    = 200
params.enable_qc         = true

// ---
// --- Workflow Definition ---
// ---
workflow {
    if (params.mode == 'legacy' || params.mode == 'legacy_matrix') {
        // Original per-OG workflow
        if (params.mode == 'legacy_matrix') {
            if (!params.count_matrix) {
                error "params.count_matrix must be set when mode == 'legacy_matrix'"
            }
            // In matrix mode we don't stream trees; instead, read family IDs from the matrix header.
            Channel
                .fromPath(params.count_matrix)
                .ifEmpty { error "Count matrix not found: ${params.count_matrix}" }
                .map { file(cm) ->
                    def header = cm.readLines().first()
                    // first column is ID; skip header when building channel of IDs
                    def ids = cm.readLines()
                        .findAll { it && !it.startsWith(header) }
                        .collect { it.split('\t')[0] }
                    ids
                }
                .flatten()
                .set { ch_families }

            run_pipeline_matrix(ch_families)
        } else {
            Channel
                .fromPath(params.gene_trees)
                .ifEmpty { error "No gene tree files found matching: ${params.gene_trees}" }
                .set { ch_gene_trees }

            run_pipeline(ch_gene_trees)
        }

        if (params.enable_qc) {
            if (params.mode == 'legacy') {
                analyze_og(ch_gene_trees)
                concat_qc(analyze_og.out.qc)
            }
        }

        if (params.mode == 'legacy') {
            concat_results(run_pipeline.out.results)
        } else {
            concat_results(run_pipeline_matrix.out.results)
        }
    } else {
        // Filter + Verify workflow
        if (params.traits_csv) {
            Channel
                .fromPath(params.traits_csv)
                .splitCsv(header:true)
                .map { row ->
                    def t = row.trait ?: row.trait_name ?: row.phenotype_column ?: params.trait
                    def pf = file(row.phenotype_file ?: params.phenotype_file)
                    [t, pf]
                }
                .set { ch_traits }
        } else {
            Channel.of([params.trait, file(params.phenotype_file)]).set { ch_traits }
        }

        ch_prep = PREPARE_DATA_FILTER(ch_traits)
        ch_solver = RIDGE_SOLVER_FILTER(ch_prep)
        ch_cal = CALIBRATE_FILTER(ch_solver)
        ch_verify = VERIFY_FILTER(ch_cal)
        SUMMARIZE_FILTER(ch_verify)
    }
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
    pixi run python -m orthoglmm.pipeline \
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
        --node-posterior-samples ${params.node_posterior_samples} \
        ${params.run_node_tests ? '--run-node-tests' : '--no-run-node-tests'} \
        --min_clade_size ${params.min_clade_size} \
        --max_node_tests ${params.max_node_tests} \
        --output_file ${orthogroup_id}.json
    """
}

process run_pipeline_matrix {
    publishDir "${params.output_dir}/logs/${task.process.toLowerCase()}/", mode: 'copy', pattern: ".command.*"
    publishDir "${params.output_dir}/results_matrix/", mode: 'copy', pattern: "*.json"

    input:
    val family_id

    output:
    path "*.json", emit: results

    script:
    """
    pixi run python -m orthoglmm.pipeline \
        --orthogroup_id ${family_id} \
        --count_matrix ${baseDir}/${params.count_matrix} \
        --species_list ${baseDir}/${params.species_list} \
        --cov_matrix ${baseDir}/${params.cov_matrix} \
        --phenotype_file ${baseDir}/${params.phenotype_file} \
        --phenotype_column ${params.phenotype_column} \
        --species_tree ${baseDir}/${params.species_tree} \
        --svi-steps ${params.svi_steps} \
        --svi-step-size ${params.svi_step_size} \
        --mvn-jitter ${params.mvn_jitter} \
        --posterior-samples ${params.posterior_samples} \
        --run-node-tests False \
        --output_file ${family_id}.json
    """
}

process analyze_og {
    publishDir "${params.output_dir}/qc/", mode: 'copy', pattern: "*_qc.csv"

    input:
    path gene_tree

    output:
    path "*_qc.csv", emit: qc

    script:
    def orthogroup_id = gene_tree.name.replace("_tree.txt", "")
    """
    pixi run python analyze_og.py \
        --gene_tree ${gene_tree} \
        --orthogroup_id ${orthogroup_id} \
        --csv_out ${orthogroup_id}_qc.csv
    """
}

process concat_qc {
    publishDir "${params.output_dir}/", mode: 'copy', pattern: "qc_summary.csv"

    input:
    path qc_csvs

    output:
    path "qc_summary.csv"

    when:
    qc_csvs.size() > 0

    script:
    """
    awk 'FNR==1 && NR!=1 {next} {print}' ${qc_csvs} > qc_summary.csv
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

// ----------------- Filter + Verify pipeline -----------------

process PREPARE_DATA_FILTER {
    publishDir "${params.output_dir}/prep/", mode: 'copy'

    input:
    tuple val(trait_name), path(pheno_file)

    output:
    tuple val(trait_name), path("prep.npz"), path("prep_meta.json")

    script:
    def covs = params.covariate_columns instanceof String ? params.covariate_columns.split(',') : params.covariate_columns
    def cov_list = covs.collect { it.trim() }.findAll { it }
    """
    pixi run python scripts/prepare_data.py \
      --species-list ${baseDir}/${params.species_list} \
      --cov-matrix ${baseDir}/${params.cov_matrix} \
      --phenotype-file ${baseDir}/${pheno_file} \
      --phenotype-column ${trait_name} \
      --covariate-columns ${cov_list.join(' ')} \
      --busco-column ${params.busco_column} \
      --bridge-scale ${params.bridge_scale} \
      --bridge-r2-disable ${params.bridge_r2_disable} \
      --out-prefix prep
    """
}

process RIDGE_SOLVER_FILTER {
    publishDir "${params.output_dir}/solver/", mode: 'copy'

    input:
    tuple val(trait_name), path(prep_npz), path(prep_meta)

    output:
    tuple val(trait_name), path("genome_wide_stats.csv"), path("solver_meta.json"), path(prep_npz)

    script:
    """
    pixi run python scripts/run_ridge_solver.py \
      --prep-npz ${prep_npz} \
      --gene-tree-glob "${baseDir}/${params.gene_tree_glob}" \
      --ridge-lambda ${params.ridge_lambda ?: 0.25} \
      --neff-threshold ${params.neff_threshold ?: 15.0} \
      --rho-blend ${params.rho_blend ?: 0.0} \
      --out-csv genome_wide_stats.csv \
      --out-meta solver_meta.json
    """
}

process CALIBRATE_FILTER {
    publishDir "${params.output_dir}/calibrate/", mode: 'copy'

    input:
    tuple val(trait_name), path(gw_csv), path(solver_meta), path(prep_npz)

    output:
    tuple val(trait_name), path("calibrated_genome_wide_stats.csv"), path("top_candidates.csv"), path("calibrated_calibrator.json"), path(prep_npz)

    script:
    """
    pixi run python scripts/calibrate.py \
      --genome-wide ${gw_csv} \
      --prep-npz ${prep_npz} \
      --n-null ${params.n_null ?: 200000} \
      --top-n ${params.top_n ?: 2000} \
      --seed ${params.seed ?: 0} \
      --out-prefix calibrated
    """
}

process VERIFY_FILTER {
    publishDir "${params.output_dir}/verify/", mode: 'copy'

    input:
    tuple val(trait_name), path(gw_cal), path(top_csv), path(cal_json), path(prep_npz)

    output:
    tuple val(trait_name), path("top_candidates_rich.csv"), path(gw_cal)

    def gene_tree_dir = params.gene_tree_glob.contains('/') ? params.gene_tree_glob.substring(0, params.gene_tree_glob.lastIndexOf('/')) : '.'

    script:
    """
    pixi run python scripts/verify_candidates.py \
      --top-hits ${top_csv} \
      --tree ${baseDir}/${params.species_tree} \
      --phenotype ${baseDir}/${params.phenotype_file} \
      --phenotype-column ${trait_name} \
      --species-column Species \
      --og-column orthogroup_id \
      --gene-tree-dir ${baseDir}/${gene_tree_dir} \
      --species-list ${baseDir}/${params.species_list} \
      --target-branches "${params.target_branches}" \
      --calibrator ${cal_json} \
      --out top_candidates_rich.csv
    """
}

process SUMMARIZE_FILTER {
    publishDir "${params.output_dir}/", mode: 'copy'

    input:
    tuple val(trait_name), path(rich_csv), path(gw_cal)

    output:
    path("ranked_candidates_${trait_name}.csv")

    script:
    """
    pixi run python scripts/summarize_candidates.py \
      --genome-wide ${gw_cal} \
      --top-simple ${rich_csv} \
      --out-dir .
    mv top_candidates_rich.csv ranked_candidates_${trait_name}.csv
    """
}
