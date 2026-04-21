# ML Pipeline, CDC 1.0.0, Phase B

**Author:** Nadeem Khan, Bioinformatician, INRS-Centre Armand-Frappier Santé-Biotechnologie, Laval QC Canada
**GitHub:** [github.com/nkhan119](https://github.com/nkhan119)
**Requires:** [gwas-pipeline-v3](https://github.com/nkhan119/gwas-pipeline-v3) Phase A outputs



Phase B of the CDC 1.0.0 framework. Reads directly from `gwas-pipeline-v3` outputs and applies machine learning to characterise complex trait genetic architecture across two population cohorts. The pipeline runs three parallel analysis modules classification, clustering, and prediction then assembles all results into a single report.



```
┌─────────────────────────────────────────────────────────────────┐
│                    Phase A outputs  (gwas-pipeline-v3)          │
│         eigenvec, phenotypes, covariates, GWAS sumstats      │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │  B-1  Feature matrix    │
              │  PCs + top GWAS SNPs    │
              │  MAF filter, per cohort│
              └──────────┬──────────────┘
                         │
          ┌──────────────┼──────────────┐
          │              │              │
          ▼              ▼              ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│ B-2  Classif │ │ B-3  Cluster │ │ B-4  Predict │
│              │ │              │ │              │
│ RF, XGBoost │ │ K-Means      │ │ LASSO, EN   │
│ SVM, LogReg │ │ UMAP, HDBSC │ │ XGBoost-Reg  │
│ Optuna, SHAP│ │ Agglomerative│ │ PRS C+T sweep│
│              │ │              │ │              │
│ CAD, T2D    │ │ All samples  │ │ LDL, BMI    │
│ Hypertension │ │ Pop labels   │ │ CRP, Height │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                │                │
       └────────────────┼────────────────┘
                        │
                        ▼
              ┌─────────────────────────┐
              │  B-5  ML Report         │
              │  ML_Report.html         │
              │  ml_figures/  (PNG)     │
              │  ML_Report_summary.tsv  │
              └─────────────────────────┘
```



**Installation**

```bash
git clone https://github.com/nkhan119/ml-pipeline
cd ml-pipeline
conda env create -f envs/ml_env.yaml
conda activate cdc_ml
chmod +x bin/*.py
```



**Quick start**

```bash
# Local workstation
nextflow run main.nf \
    -profile local,conda \
    --gwas_dir /path/to/gwas-pipeline-v3/results \
    --out_dir  results/ \
    -resume

# slurm
nextflow run main.nf \
    -profile slurm,conda \
    --gwas_dir ~/projects/nad119/GWAS/results \
    --out_dir  ~/projects/nad119/ML/results \
    -resume

# Syntax check only (~5 min)
nextflow run main.nf -profile local,conda,test --gwas_dir /path/to/gwas/results
```



**Controlling trial count**

All tuning parameters are set in `nextflow.config` and can be overridden on the command line without editing any file.

| Profile | Optuna trials | SNP features | Est. runtime |
|---------|--------------|--------------|--------------|
| test | 5 | 100 | ~5 min |
| fast | 10 | 500 | ~1 h |
| *(default)* | 50 | 2 000 | 2 to 6 h |
| thorough | 200 | 10 000 | 12 to 24 h |

```bash
# Custom trial count without changing the config
nextflow run main.nf -profile local,conda \
    --clf_n_optuna_trials 100 \
    --pred_n_optuna_trials 100 \
    --max_snp_features 5000 \
    --gwas_dir /path/to/gwas/results
```



**Key parameters**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gwas_dir` | required | Path to Phase A results directory |
| `gwas_pval_threshold` | `1e-4` | SNP p-value cutoff for feature selection |
| `max_snp_features` | `2000` | Maximum top GWAS SNPs in feature matrix |
| `n_pcs` | `20` | Principal components included as covariates |
| `clf_models` | `rf,xgboost,svm,logreg` | Classification models |
| `clf_n_optuna_trials` | `50` | Optuna trials per classifier |
| `clf_cv_folds` | `5` | Stratified CV folds |
| `clust_k_range` | `2,10` | K-Means k sweep range |
| `pred_models` | `lasso,elasticnet,xgboost_reg,prs_ct` | Prediction models |
| `pred_n_optuna_trials` | `50` | Optuna trials per regressor |
| `prs_ct_p_thresholds` | `5e-8, 1e-6, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.2, 0.5` | PRS C+T p-value sweep thresholds |



**Required Phase A inputs**

```
{gwas_dir}/
  pca/
    1000G_pca.eigenvec
    1000G_pca.eigenval
    pca_variance.tsv
  sample_populations.tsv
  Cohort_A/
    phenotypes.tsv
    covariates.tsv
  Cohort_B/
    phenotypes.tsv
    covariates.tsv
  gwas/**/sumstats/*_sumstats.tsv.gz
```



**Outputs**

```
results/
  ML_Report.html
  ML_Report_summary.tsv             
  ml_figures/                    
  ml/
    classification/
      {Cohort}_all_clf_results.tsv  
      {Cohort}_all_roc_data.tsv     
      {Cohort}_all_shap_values.tsv  
      clf_figures/         
    clustering/
      {Cohort}_cluster_assignments.tsv
      {Cohort}_umap_coords.tsv
      {Cohort}_cluster_metrics.tsv
      clustering_figures/
    prediction/
      {Cohort}_all_pred_results.tsv
      {Cohort}_all_prs_ct_results.tsv
      {Cohort}_all_lasso_path.tsv
      prediction_figures/
```



**Repository structure**

```
ml-pipeline/
  main.nf                   
  nextflow.config             
  envs/
    ml_env.yaml              
  modules/
    ml_features.nf           
    ml_classification.nf     
    ml_clustering.nf         
    ml_prediction.nf          
    ml_report.nf              
  bin/
    build_feature_matrix.py   
    ml_classification.py      
    ml_clustering.py          
    ml_prediction.py          
    ml_report.py              
```



**Environment**

Core dependencies: `nextflow ≥23.04`, `python 3.11`, `scikit-learn`, `xgboost`, `optuna`, `shap`, `umap-learn`, `hdbscan`, `matplotlib`, `plotly`, `pandas`, `numpy`

Full specification: `envs/ml_env.yaml`



**Citation**

If you use this pipeline please cite:

> Khan N. *ML Pipeline CDC 1.0.0: Machine Learning for Complex Trait Analysis in Population Genomics.* INRS-Centre Armand-Frappier Santé-Biotechnologie. 2026. github.com/nkhan119/ml-pipeline



**Contact**

Nadeem Khan, [INRS-CAFSB](https://www.inrs.ca), Laval QC Canada 
GitHub: [github.com/nkhan119](https://github.com/nkhan119)
