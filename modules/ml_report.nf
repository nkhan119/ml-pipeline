// ================================================================
// modules/ml_repot.nf  —  Phase B-final: Report
// ================================================================
process ML_REPORT {
    tag "ml_report"
    label 'small'
    publishDir "${params.out_dir}", mode: 'copy', overwrite: true

    input:
    path feature_matrix
    path clf_results
    path roc_data
    path shap_values
    path clust_results
    path clust_umap
    path clust_metrics
    path pred_results
    path prs_ct_results
    path lasso_path
    path eigenvec
    path pop_file
    val  author
    val  affiliation

    output:
    path "ML_Report.html",          emit: html_report
    path "ml_figures/",             emit: static_figures
    path "ML_Report_summary.tsv",   emit: summary_table

    script:
    def institute = params.institute ?: "INRS-Centre Armand-Frappier Sante-Biotechnologie"
    def github    = params.github    ?: "github.com/nkhan119"
    def version   = workflow.manifest.version ?: "1.0.0"
    """
    mkdir -p ml_figures

    python3 ${projectDir}/bin/ml_report.py \\
        --feature_matrix  ${feature_matrix} \\
        --clf_results     ${clf_results.join(' ')} \\
        --roc_data        ${roc_data.join(' ')} \\
        --shap_values     ${shap_values.join(' ')} \\
        --clust_results   ${clust_results.join(' ')} \\
        --clust_umap      ${clust_umap.join(' ')} \\
        --clust_metrics   ${clust_metrics.join(' ')} \\
        --pred_results    ${pred_results.join(' ')} \\
        --prs_ct_results  ${prs_ct_results.join(' ')} \\
        --lasso_path      ${lasso_path.join(' ')} \\
        --eigenvec        ${eigenvec} \\
        --pop_file        ${pop_file} \\
        --author          "${author}" \\
        --affiliation     "${affiliation}" \\
        --institute       "${institute}" \\
        --github          "${github}" \\
        --version         "${version}" \\
        --out_dir         . \\
        2>&1 | tee ml_report_log.txt
    """
}
