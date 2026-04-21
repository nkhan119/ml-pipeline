// ================================================================
// modules/ml_features.nf  —  Phase B-1: Feature Engineering
// ================================================================

process BUILD_FEATURE_MATRIX {
    tag "feature_engineering"
    label 'medium'
    publishDir "${params.out_dir}/ml/features", mode: 'copy', overwrite: true

    input:
    path  eigenvec
    path  pca_variance
    path  pop_file
    tuple val(cohort), path(phenotypes)
    tuple val(cohort), path(covariates)
    path  sumstats_files

    output:
    path "*_features.tsv.gz",            emit: feature_matrix
    path "*_labels.tsv.gz",              emit: label_matrix
    path "*_feature_summary.tsv",        emit: feature_summary
    path "*_feature_importance_gwas.tsv",emit: gwas_importance
    path "feature_engineering_log.txt",  emit: log

    script:
    def models    = params.clf_models    ?: "rf,xgboost,svm,logreg"
    def p_thresh  = params.gwas_pval_threshold ?: 1e-4
    def max_snps  = params.max_snp_features    ?: 2000
    def n_pcs     = params.n_pcs               ?: 20
    def maf_filt  = params.maf_feature_filter  ?: 0.05
    """
    python3 ${projectDir}/bin/build_feature_matrix.py \\
        --eigenvec        ${eigenvec} \\
        --pca_variance    ${pca_variance} \\
        --pop_file        ${pop_file} \\
        --phenotypes      ${phenotypes} \\
        --covariates      ${covariates} \\
        --sumstats        ${sumstats_files.join(' ')} \\
        --cohort          ${cohort} \\
        --n_pcs           ${n_pcs} \\
        --gwas_p_thresh   ${p_thresh} \\
        --max_snp_feats   ${max_snps} \\
        --maf_filter      ${maf_filt} \\
        --quant_traits    "${params.quant_traits}" \\
        --binary_traits   "${params.binary_traits}" \\
        --out_dir         . \\
        --threads         ${task.cpus} \\
        2>&1 | tee feature_engineering_log.txt
    """
}
