#!/usr/bin/env nextflow
// ================================================================
// main.nf  —  ML Pipeline · CDC 1.0.0 · Phase B
// Integrates with gwas-pipeline-v3 outputs:
//   Phase B-1 : Feature Engineering (PCs + top GWAS SNPs + phenotypes)
//   Phase B-2 : ML Classification  (RF, XGBoost, SVM, LogReg)
//   Phase B-3 : ML Clustering      (K-Means, HDBSCAN, Hierarchical)
//   Phase B-4 : Predictive Model   (LASSO, ElasticNet, XGBoost-Reg, PRS)
//   Phase B-5 : ML Report          (Plotly HTML + static PNG/PDF)
// Author  : Nadeem Khan, Bioinformatician, INRS-CAFSB
// GitHub  : github.com/nkhan119
// ================================================================

nextflow.enable.dsl = 2

include { BUILD_FEATURE_MATRIX    } from './modules/ml_features.nf'
include { ML_CLASSIFICATION       } from './modules/ml_classification.nf'
include { ML_CLUSTERING           } from './modules/ml_clustering.nf'
include { ML_PREDICTION           } from './modules/ml_prediction.nf'
include { ML_REPORT               } from './modules/ml_report.nf'

// ── Validate required inputs exist ─────────────────────────────
def checkFile(f, label) {
    def path = file(f)
    if (!path.exists()) error "Required input not found — ${label}: ${f}\nRun gwas-pipeline-v3 Phase A first."
    return path
}

// ── Banner ──────────────────────────────────────────────────────
log.info """
╔══════════════════════════════════════════════════════════════════╗
║  ML Pipeline · CDC 1.0.0 · Phase B                             ║
║  Author    : ${params.author.padRight(50)}║
║  Institute : ${(params.institute ?: "").take(50).padRight(50)}║
╠══════════════════════════════════════════════════════════════════╣
║  gwas_dir  : ${params.gwas_dir.padRight(50)}║
║  out_dir   : ${params.out_dir.padRight(50)}║
╠══════════════════════════════════════════════════════════════════╣
║  cohorts         : ${params.cohorts.toString().padRight(43)}║
║  binary_traits   : ${params.binary_traits.padRight(43)}║
║  quant_traits    : ${params.quant_traits.padRight(43)}║
╠══════════════════════════════════════════════════════════════════╣
║  Classification  : RF + XGBoost + SVM + LogReg                 ║
║  Clustering      : K-Means + HDBSCAN + Hierarchical + UMAP     ║
║  Prediction      : LASSO + ElasticNet + XGBoost + PRS          ║
╚══════════════════════════════════════════════════════════════════╝
""".stripIndent()

// ═══════════════════════════════════════════════════════════════
// WORKFLOW
// ═══════════════════════════════════════════════════════════════
workflow {

    def cohort_list = params.cohorts instanceof List
        ? params.cohorts
        : params.cohorts.toString().split(",").collect { it.trim() }

    // ── Validate Phase A outputs ──────────────────────────────
    def eigenvec_f  = checkFile("${params.gwas_dir}/pca/1000G_pca.eigenvec",       "eigenvec")
    def eigenval_f  = checkFile("${params.gwas_dir}/pca/1000G_pca.eigenval",       "eigenval")
    def pca_var_f   = checkFile("${params.gwas_dir}/pca/pca_variance.tsv",         "pca_variance")
    def pop_file_f  = checkFile("${params.gwas_dir}/sample_populations.tsv",       "populations")

    // ── Build per-cohort phenotype/covariate channels ─────────
    ch_phenotypes = Channel.fromList(cohort_list).map { cohort ->
        def f = file("${params.gwas_dir}/${cohort}/phenotypes.tsv")
        if (!f.exists()) error "phenotypes.tsv not found for cohort ${cohort}: ${f}"
        tuple(cohort, f)
    }

    ch_covariates = Channel.fromList(cohort_list).map { cohort ->
        def f = file("${params.gwas_dir}/${cohort}/covariates.tsv")
        if (!f.exists()) error "covariates.tsv not found for cohort ${cohort}: ${f}"
        tuple(cohort, f)
    }

    // ── GWAS sumstats (for top-SNP feature selection) ─────────
    ch_sumstats = Channel.fromPath(
        "${params.gwas_dir}/gwas/**/sumstats/*_sumstats.tsv.gz"
    ).collect().ifEmpty {
        error "No sumstat files found under ${params.gwas_dir}/gwas/**/sumstats/"
    }

    // ── B-1 Feature Engineering ───────────────────────────────
    BUILD_FEATURE_MATRIX(
        Channel.value(file(eigenvec_f)),
        Channel.value(file(pca_var_f)),
        Channel.value(file(pop_file_f)),
        ch_phenotypes,
        ch_covariates,
        ch_sumstats
    )

    // ── B-2 Classification ────────────────────────────────────
    ML_CLASSIFICATION(
        BUILD_FEATURE_MATRIX.out.feature_matrix,
        BUILD_FEATURE_MATRIX.out.label_matrix
    )

    // ── B-3 Clustering ────────────────────────────────────────
    ML_CLUSTERING(
        BUILD_FEATURE_MATRIX.out.feature_matrix,
        Channel.value(file(eigenvec_f)),
        Channel.value(file(pop_file_f))
    )

    // ── B-4 Predictive Modelling ──────────────────────────────
    ML_PREDICTION(
        BUILD_FEATURE_MATRIX.out.feature_matrix,
        BUILD_FEATURE_MATRIX.out.label_matrix,
        ch_sumstats
    )

    // ── B-5 Integrated ML Report ──────────────────────────────
    ML_REPORT(
        BUILD_FEATURE_MATRIX.out.feature_matrix,
        ML_CLASSIFICATION.out.results.collect(),
        ML_CLASSIFICATION.out.roc_data.collect(),
        ML_CLASSIFICATION.out.shap_values.collect(),
        ML_CLUSTERING.out.results.collect(),
        ML_CLUSTERING.out.umap_coords.collect(),
        ML_CLUSTERING.out.metrics.collect(),
        ML_PREDICTION.out.results.collect(),
        ML_PREDICTION.out.prs_ct_results.collect(),
        ML_PREDICTION.out.lasso_path.collect(),
        Channel.value(file(eigenvec_f)),
        Channel.value(file(pop_file_f)),
        params.author,
        params.affiliation
    )
}

// ── Completion hook ─────────────────────────────────────────────
workflow.onComplete {
    def status = workflow.success ? "SUCCESS ✓" : "FAILED ✗"
    log.info """
╔══════════════════════════════════════════════════════════════════╗
║  ML Pipeline ${status.padRight(51)}║
║  Duration : ${workflow.duration.toString().padRight(53)}║
║  Report   : ${(params.out_dir + '/ML_Report.html').padRight(53)}║
║  Results  : ${(params.out_dir + '/ml/').padRight(53)}║
╚══════════════════════════════════════════════════════════════════╝
""".stripIndent()
}
