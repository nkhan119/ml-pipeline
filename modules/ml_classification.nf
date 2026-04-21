// ================================================================
// modules/ml_classification.nf  —  Phase B-2: Classification
// ================================================================

process ML_CLASSIFICATION {
    tag "classification"
    label 'large'
    publishDir "${params.out_dir}/ml/classification", mode: 'copy', overwrite: true

    input:
    path feature_matrix
    path label_matrix

    output:
    path "*_clf_results.tsv",         emit: results
    path "*_roc_data.tsv",            emit: roc_data
    path "*_pr_data.tsv",             emit: pr_data
    path "*_shap_values.tsv",         emit: shap_values
    path "*_confmat.tsv",             emit: confmat
    path "*_optuna_trials.tsv",       emit: optuna_trials
    path "clf_figures/",              emit: figures
    path "classification_log.txt",    emit: log

    script:
    def models     = params.clf_models          ?: "rf,xgboost,svm,logreg"
    def cv_folds   = params.clf_cv_folds        ?: 5
    def n_trials   = params.clf_n_optuna_trials ?: 50
    def test_size  = params.clf_test_size       ?: 0.20
    def seed       = params.clf_seed            ?: 42
    def bin_traits = params.binary_traits       ?: "cad,t2d,hypertension"
    """
    mkdir -p clf_figures

    # Derive cohort prefix from feature matrix filename
    # e.g. Cohort_A_features.tsv.gz → Cohort_A
    COHORT=\$(basename ${feature_matrix} | sed 's/_features.*//')

    python3 ${projectDir}/bin/ml_classification.py \\
        --feature_matrix  ${feature_matrix} \\
        --label_matrix    ${label_matrix} \\
        --binary_traits   "${bin_traits}" \\
        --models          "${models}" \\
        --cv_folds        ${cv_folds} \\
        --n_trials        ${n_trials} \\
        --test_size       ${test_size} \\
        --seed            ${seed} \\
        --threads         ${task.cpus} \\
        --out_dir         . \\
        2>&1 | tee classification_log.txt

    # Rename outputs to include cohort prefix
    for f in all_clf_results.tsv all_roc_data.tsv all_pr_data.tsv \\
              all_shap_values.tsv all_confmat.tsv all_optuna_trials.tsv; do
        [ -f "\$f" ] && mv "\$f" "\${COHORT}_\${f}"
    done
    """
}
