// ================================================================
// modules/ml_prediction.nf  —  Phase B-4: Predictive Modelling
// ================================================================

process ML_PREDICTION {
    tag "prediction"
    label 'large'
    publishDir "${params.out_dir}/ml/prediction", mode: 'copy', overwrite: true

    input:
    path feature_matrix
    path label_matrix
    path sumstats_files

    output:
    path "*_pred_results.tsv",           emit: results
    path "*_pred_obs.tsv",               emit: pred_obs
    path "*_lasso_path.tsv",             emit: lasso_path
    path "*_prs_ct_results.tsv",         emit: prs_ct_results
    path "*_feature_coefficients.tsv",   emit: coefficients
    path "prediction_figures/",          emit: figures
    path "prediction_log.txt",           emit: log

    script:
    def models    = params.pred_models          ?: "lasso,elasticnet,xgboost_reg,prs_ct"
    def cv_folds  = params.pred_cv_folds        ?: 5
    def n_trials  = params.pred_n_optuna_trials ?: 50
    def test_size = params.pred_test_size       ?: 0.20
    def seed      = params.pred_seed            ?: 42
    def qt_traits = params.quant_traits         ?: "ldl_cholesterol,bmi,crp_log,height_cm"
    def p_thresh  = params.prs_ct_p_thresholds  ?: "5e-8,1e-6,1e-4,1e-3,0.01,0.05,0.1,0.2,0.5"
    """
    mkdir -p prediction_figures

    COHORT=\$(basename ${feature_matrix} | sed 's/_features.*//')

    python3 ${projectDir}/bin/ml_prediction.py \\
        --feature_matrix  ${feature_matrix} \\
        --label_matrix    ${label_matrix} \\
        --sumstats        ${sumstats_files.join(' ')} \\
        --quant_traits    "${qt_traits}" \\
        --models          "${models}" \\
        --cv_folds        ${cv_folds} \\
        --n_trials        ${n_trials} \\
        --test_size       ${test_size} \\
        --prs_p_thresholds "${p_thresh}" \\
        --seed            ${seed} \\
        --threads         ${task.cpus} \\
        --out_dir         . \\
        2>&1 | tee prediction_log.txt

    # Rename outputs to include cohort prefix
    for f in all_pred_results.tsv all_pred_obs.tsv all_lasso_path.tsv \\
              all_prs_ct_results.tsv all_feature_coefficients.tsv; do
        [ -f "\$f" ] && mv "\$f" "\${COHORT}_\${f}"
    done
    """
}
