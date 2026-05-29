#!/usr/bin/env nextflow
nextflow.enable.dsl=2

params.mode = params.mode ?: 'filter_verify'
// filter/verify params
params.trait            = params.trait ?: params.phenotype_column
params.traits_csv       = params.traits_csv ?: null
params.busco_column     = params.busco_column ?: 'BUSCO'
params.covariate_columns = params.covariate_columns ?: 'GC'
params.bridge_scale     = params.bridge_scale ?: 5.0
params.bridge_r2_disable = params.bridge_r2_disable ?: 0.95
params.top_n            = params.top_n ?: 2000
params.n_null           = params.n_null ?: 200000
params.target_branches  = params.target_branches ?: ''
// Optional count-matrix for solver runs (no gene trees)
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
params.gene_tree_glob   = params.gene_tree_glob ?: params.gene_trees

// ---
// --- Workflow Definition ---
// ---
workflow {
    if (params.mode != 'filter_verify') {
        error "Unsupported mode '${params.mode}'. The legacy Bayesian/SVI modes were removed; use --mode filter_verify."
    }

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

// ---
// --- Process Definition ---
// ---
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
    def predictor_arg = params.count_matrix ? "--count-matrix ${baseDir}/${params.count_matrix}" : "--gene-tree-glob \"${baseDir}/${params.gene_tree_glob}\""
    """
    pixi run python scripts/run_ridge_solver.py \
      --prep-npz ${prep_npz} \
      ${predictor_arg} \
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
