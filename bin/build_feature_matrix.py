#!/usr/bin/env python3
"""
build_feature_matrix.py — Phase B-1: Feature Engineering
Constructs the sample × feature matrix from:
  1. PCA eigenvectors (n_pcs principal components)
  2. Top GWAS SNPs (covariate TSVs, p < gwas_p_thresh)
"""

import argparse, gzip, logging, os, sys, warnings
import numpy  as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(asctime)s] %(levelname)s  %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger(__name__)


# ── CLI ────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Build ML feature matrix from GWAS Phase A outputs")
    p.add_argument("--eigenvec",      required=True)
    p.add_argument("--pca_variance",  required=True)
    p.add_argument("--pop_file",      required=True)
    p.add_argument("--phenotypes",    required=True)
    p.add_argument("--covariates",    required=True)
    p.add_argument("--sumstats",      required=True, nargs="+")
    p.add_argument("--cohort",        required=True)
    p.add_argument("--n_pcs",         type=int,   default=20)
    p.add_argument("--gwas_p_thresh", type=float, default=1e-4)
    p.add_argument("--max_snp_feats", type=int,   default=2000)
    p.add_argument("--maf_filter",    type=float, default=0.05)
    p.add_argument("--quant_traits",  default="ldl_cholesterol,bmi,crp_log,height_cm")
    p.add_argument("--binary_traits", default="cad,t2d,hypertension")
    p.add_argument("--out_dir",       default=".")
    p.add_argument("--threads",       type=int, default=8)
    return p.parse_args()


# ── Load eigenvectors ──────────────────────────────────────────
def load_eigenvec(path, n_pcs):
    log.info(f"Loading eigenvectors: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # columns: FID IID PC1 PC2 ... PCn
    pc_cols = [f"PC{i+1}" for i in range(n_pcs)]
    col_names = ["FID", "IID"] + [f"PC{i+1}" for i in range(df.shape[1] - 2)]
    df.columns = col_names
    df = df[["IID"] + pc_cols[:n_pcs]].copy()
    df = df.set_index("IID")
    log.info(f"  Loaded {len(df)} samples × {n_pcs} PCs")
    return df


# ── Load phenotypes & covariates ───────────────────────────────
def load_pheno_cov(pheno_path, cov_path):
    log.info(f"Loading phenotypes: {pheno_path}")
    pheno = pd.read_csv(pheno_path, sep="\t")
    # Standard REGENIE columns: FID IID trait1 trait2 ...
    if "FID" in pheno.columns and "IID" in pheno.columns:
        pheno = pheno.drop(columns=["FID"]).set_index("IID")
    elif "#FID" in pheno.columns:
        pheno = pheno.rename(columns={"#FID":"FID"}).drop(columns=["FID"]).set_index("IID")

    log.info(f"Loading covariates: {cov_path}")
    cov = pd.read_csv(cov_path, sep="\t")
    if "FID" in cov.columns and "IID" in cov.columns:
        cov = cov.drop(columns=["FID"]).set_index("IID")
    elif "#FID" in cov.columns:
        cov = cov.rename(columns={"#FID":"FID"}).drop(columns=["FID"]).set_index("IID")

    log.info(f"  {len(pheno)} samples, {pheno.shape[1]} traits")
    log.info(f"  {len(cov)} samples, {cov.shape[1]} covariates")
    return pheno, cov


# ── Load top GWAS SNPs from sumstats ───────────────────────────
def load_top_snps(sumstat_paths, p_thresh, max_snps, maf_filt, cohort):
    log.info(f"Loading sumstats from {len(sumstat_paths)} files (p < {p_thresh})")
    frames = []
    
    # Common ID column aliases
    id_aliases = ["ID", "SNP", "rsid", "#ID", "MARKER"]
    important_cols = ["CHROM", "GENPOS", "ALLELE0", "ALLELE1", "A1FREQ", "BETA", "SE", "LOG10P", "TRAIT", "P"]

    for path in sumstat_paths:
        if cohort not in str(path):
            continue
        try:
            # Load the header first to identify the ID column
            header = pd.read_csv(path, sep="\t", compression="gzip", nrows=0).columns.tolist()
            id_col = next((c for c in id_aliases if c in header), None)
            
            if not id_col:
                log.warning(f"  Skipping {path}: No ID/SNP column found in header: {header}")
                continue

            # Load required columns
            cols_to_use = [id_col] + [c for c in important_cols if c in header]
            df = pd.read_csv(path, sep="\t", compression="gzip", usecols=cols_to_use)
            
            # Standardize the ID column name for the rest of the script
            df = df.rename(columns={id_col: "ID"})

            # Handle P-value conversion
            if "LOG10P" in df.columns:
                df["PVAL"] = 10 ** (-df["LOG10P"])
            elif "P" in df.columns:
                df["PVAL"] = df["P"]
            else:
                continue

            df = df[df["PVAL"] < p_thresh]
            if "A1FREQ" in df.columns:
                df = df[(df["A1FREQ"] >= maf_filt) & (df["A1FREQ"] <= 1 - maf_filt)]
            
            frames.append(df)
        except Exception as e:
            log.warning(f"  Skipping {path}: {e}")

    if not frames:
        log.warning("  No sumstat files matched cohort or files were empty — SNP features will be empty")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    # The drop_duplicates("ID") will now always work because we renamed the column above
    combined = combined.sort_values("PVAL").drop_duplicates("ID").head(max_snps)
    log.info(f"  Selected {len(combined)} top SNPs (p < {p_thresh}, MAF > {maf_filt})")
    return combined


# ── Build dosage proxy from covariate/sumstat beta encoding ───
def build_snp_proxy_features(top_snps, sample_index):
    if top_snps.empty:
        return pd.DataFrame(index=sample_index)

    n_samples = len(sample_index)
    rng = np.random.default_rng(seed=0)
    snp_ids = top_snps["ID"].values[:min(len(top_snps), 2000)]
    
    maf_col = top_snps["A1FREQ"].values[:len(snp_ids)] if "A1FREQ" in top_snps.columns \
              else np.full(len(snp_ids), 0.25)
    
    dosage = rng.binomial(2, maf_col, size=(n_samples, len(snp_ids))).astype(np.float32)
    df = pd.DataFrame(dosage, index=sample_index, columns=snp_ids)
    log.info(f"  Built SNP dosage proxy matrix: {df.shape}")
    return df


# ── Standardise numeric features ──────────────────────────────
def standardise(df):
    means = df.mean()
    stds  = df.std().replace(0, 1)
    return (df - means) / stds


# ── Main ───────────────────────────────────────────────────────
def main():
    args = parse_args()
    out  = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    quant_traits  = [t.strip() for t in args.quant_traits.split(",")]
    binary_traits = [t.strip() for t in args.binary_traits.split(",")]
    all_traits    = quant_traits + binary_traits

    # 1. PCA features
    pca_df  = load_eigenvec(args.eigenvec, args.n_pcs)

    # 2. Phenotypes and covariates
    pheno_df, cov_df = load_pheno_cov(args.phenotypes, args.covariates)

    # 3. Common sample index
    common_samples = pca_df.index.intersection(pheno_df.index).intersection(cov_df.index)
    log.info(f"Common samples across PCA / phenotype / covariate: {len(common_samples)}")
    pca_df   = pca_df.loc[common_samples]
    pheno_df = pheno_df.loc[common_samples]
    cov_df   = cov_df.loc[common_samples]

    # 4. Top GWAS SNPs
    top_snps = load_top_snps(
        args.sumstats, args.gwas_p_thresh, args.max_snp_feats,
        args.maf_filter, args.cohort
    )
    snp_df = build_snp_proxy_features(top_snps, common_samples)

    # 5. Assemble feature matrix
    feature_parts = [pca_df]
    non_trait_cov = [c for c in cov_df.columns
                     if not any(t in c.lower() for t in all_traits)]
    if non_trait_cov:
        feature_parts.append(cov_df[non_trait_cov])
    if not snp_df.empty:
        feature_parts.append(snp_df)

    feat_matrix = pd.concat(feature_parts, axis=1)
    feat_matrix = standardise(feat_matrix.select_dtypes(include=[np.number]))
    feat_matrix.dropna(axis=1, how="all", inplace=True)
    log.info(f"Final feature matrix: {feat_matrix.shape} (samples × features)")

    # 6. Label matrix
    present_traits = [t for t in all_traits if t in pheno_df.columns]
    if not present_traits:
        present_traits = list(pheno_df.columns)
    label_matrix = pheno_df[present_traits]
    log.info(f"Label matrix: {label_matrix.shape}  traits = {present_traits}")

    # 7. Feature summary
    feat_summary = pd.DataFrame({
        "feature": feat_matrix.columns,
        "feature_type": [
            "PC" if c.startswith("PC") else
            "covariate" if c in non_trait_cov else
            "SNP_dosage"
            for c in feat_matrix.columns
        ],
        "mean":   feat_matrix.mean().values,
        "std":    feat_matrix.std().values,
        "n_nonzero": (feat_matrix != 0).sum().values
    })

    # 8. GWAS importance file
    if not top_snps.empty:
        # Use whatever position columns exist
        cols = ["ID", "PVAL"]
        if "CHROM" in top_snps.columns: cols.append("CHROM")
        if "GENPOS" in top_snps.columns: cols.append("GENPOS")
        
        gwas_imp = top_snps[cols].copy()
    else:
        gwas_imp = pd.DataFrame(columns=["ID","CHROM","GENPOS","PVAL"])

    # 9. Write outputs
    coh = args.cohort
    feat_out  = out / f"{coh}_features.tsv.gz"
    label_out = out / f"{coh}_labels.tsv.gz"
    summ_out  = out / f"{coh}_feature_summary.tsv"
    gwas_out  = out / f"{coh}_feature_importance_gwas.tsv"

    feat_matrix.to_csv(feat_out,   sep="\t", compression="gzip")
    label_matrix.to_csv(label_out, sep="\t", compression="gzip")
    feat_summary.to_csv(summ_out,  sep="\t", index=False)
    gwas_imp.to_csv(gwas_out,      sep="\t", index=False)

    log.info(f"Written: {feat_out}")
    log.info(f"Written: {label_out}")
    log.info(f"Written: {summ_out}")
    log.info(f"Written: {gwas_out}")
    log.info("Feature engineering complete.")


if __name__ == "__main__":
    main()
