#!/usr/bin/env python3
"""
ml_prediction.py  —  Phase B-4: Predictive Modelling (Quantitative Traits)
Models : LASSO · ElasticNet · XGBoost-Regressor · PRS Clumping-and-Thresholding
Tuning : Optuna (TPE, R² objective, 5-fold CV)
Outputs: R²/RMSE/MAE tables · predicted-vs-observed · regularisation path ·
         PRS p-threshold sweep · non-zero LASSO coefficients
"""

import argparse, json, logging, warnings
from pathlib import Path
import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(asctime)s] %(levelname)s  %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Design tokens ────────────────────────────────────────────────
PALETTE = ["#2563eb", "#0891b2", "#7c3aed", "#d97706", "#16a34a"]
FONT    = "IBM Plex Sans, sans-serif"

def pub_layout(title="", xlabel="", ylabel="", height=480, width=660):
    """Publication-quality Plotly layout: white background, no gridlines."""
    axis_style = dict(
        showgrid  = False,
        zeroline  = False,
        linecolor = "#94a3b8",
        linewidth = 1,
        ticks     = "outside",
        ticklen   = 4,
        tickcolor = "#94a3b8",
        tickfont  = dict(size=10),
    )
    return dict(
        title        = dict(text=title, font=dict(size=13, color="#0d2147"),
                            x=0.5, xanchor="center"),
        font         = dict(family=FONT, size=11.5, color="#334155"),
        paper_bgcolor= "#ffffff",
        plot_bgcolor = "#ffffff",
        xaxis        = dict(title=dict(text=xlabel, font=dict(size=11)), **axis_style),
        yaxis        = dict(title=dict(text=ylabel, font=dict(size=11)), **axis_style),
        legend       = dict(font=dict(size=10), bgcolor="rgba(255,255,255,0.92)",
                            bordercolor="#e2e8f0", borderwidth=1),
        margin       = dict(t=60, r=30, b=65, l=72),
        width        = width,
        height       = height,
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_matrix",   required=True)
    p.add_argument("--label_matrix",     required=True)
    p.add_argument("--sumstats",         required=True, nargs="+")
    p.add_argument("--quant_traits",     default="ldl_cholesterol,bmi,crp_log,height_cm")
    p.add_argument("--models",           default="lasso,elasticnet,xgboost_reg,prs_ct")
    p.add_argument("--cv_folds",         type=int,   default=5)
    p.add_argument("--n_trials",         type=int,   default=50)
    p.add_argument("--test_size",        type=float, default=0.20)
    p.add_argument("--prs_p_thresholds", default="5e-8,1e-6,1e-4,1e-3,0.01,0.05,0.1,0.2,0.5")
    p.add_argument("--seed",             type=int,   default=42)
    p.add_argument("--threads",          type=int,   default=8)
    p.add_argument("--out_dir",          default=".")
    return p.parse_args()


# ── Model factory ────────────────────────────────────────────────
def make_reg_model(name, trial, seed, threads):
    from sklearn.linear_model import Lasso, ElasticNet
    from xgboost import XGBRegressor
    if name == "lasso":
        return Lasso(alpha=trial.suggest_float("alpha", 1e-4, 1.0, log=True),
                     max_iter=10000, random_state=seed)
    elif name == "elasticnet":
        return ElasticNet(alpha=trial.suggest_float("alpha", 1e-4, 1.0, log=True),
                          l1_ratio=trial.suggest_float("l1_ratio", 0.1, 0.99),
                          max_iter=10000, random_state=seed)
    elif name == "xgboost_reg":
        return XGBRegressor(
            n_estimators    =trial.suggest_int("n_estimators", 100, 500, step=50),
            max_depth       =trial.suggest_int("max_depth", 3, 9),
            learning_rate   =trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            subsample       =trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha       =trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
            reg_lambda      =trial.suggest_float("reg_lambda", 1e-4, 5.0, log=True),
            n_jobs=threads, random_state=seed, verbosity=0,
        )
    else:
        raise ValueError(f"Unknown model: {name}")


# ── FIX #1: Sumstats column normalisation ────────────────────────
def normalise_sumstats(df):
    """
    Map any known variant-ID / p-value / effect column names to canonical:
      ID, PVAL, BETA
    Handles REGENIE, PLINK2, BOLT-LMM, and gwas-pipeline-v3 output.
    """
    col_map = {}

    # SNP ID column
    for cand in ["SNP", "rsid", "SNPID", "MarkerName", "variant_id",
                 "VARIANT", "snp_id", "RS_NUMBER", "rs_id"]:
        if cand in df.columns and "ID" not in df.columns:
            col_map[cand] = "ID"
            break

    # p-value column
    if "PVAL" not in df.columns:
        if "LOG10P" in df.columns:
            df = df.copy()
            df["PVAL"] = 10.0 ** (-df["LOG10P"].clip(upper=300))
        else:
            for cand in ["P", "pval", "p_value", "Pvalue", "P-value"]:
                if cand in df.columns:
                    col_map[cand] = "PVAL"
                    break

    # BETA column
    if "BETA" not in df.columns:
        for cand in ["b", "beta", "EFFECT", "effect_size", "EFFECT_SIZE"]:
            if cand in df.columns:
                col_map[cand] = "BETA"
                break

    if col_map:
        df = df.rename(columns=col_map)
    return df


# ── PRS Clumping-and-Thresholding ────────────────────────────────
def prs_clumping_and_thresholding(sumstats, X, y_tr, y_te, p_thresholds, seed, trait):
    rows = []
    if sumstats.empty or "ID" not in sumstats.columns:
        log.warning(f"  PRS C+T [{trait}]: no usable sumstats — skipping")
        return pd.DataFrame()

    ss = sumstats[sumstats["TRAIT"].str.lower() == trait.lower()].copy() \
         if "TRAIT" in sumstats.columns else sumstats.copy()

    if ss.empty:
        log.warning(f"  PRS C+T [{trait}]: no sumstats rows for this trait")
        return pd.DataFrame()

    snp_cols_in_X = [c for c in X.columns if c in ss["ID"].values]
    if not snp_cols_in_X:
        log.warning(f"  PRS C+T [{trait}]: no overlapping SNPs with feature matrix")
        return pd.DataFrame()

    ss_sub    = ss[ss["ID"].isin(snp_cols_in_X)].set_index("ID")
    pval_col  = "PVAL" if "PVAL" in ss_sub.columns else None
    beta_col  = "BETA" if "BETA" in ss_sub.columns else None
    if not pval_col or not beta_col:
        log.warning(f"  PRS C+T [{trait}]: PVAL or BETA column missing")
        return pd.DataFrame()

    for p_thr in p_thresholds:
        sel    = ss_sub[ss_sub[pval_col] < p_thr]
        n_snps = len(sel)
        if n_snps == 0:
            continue
        betas     = sel[beta_col].values
        X_tr_snps = X.loc[y_tr.index, sel.index].values
        X_te_snps = X.loc[y_te.index, sel.index].values
        prs_tr    = X_tr_snps @ betas
        prs_te    = X_te_snps @ betas
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import r2_score, mean_squared_error
        lr   = LinearRegression().fit(prs_tr.reshape(-1, 1), y_tr)
        pred = lr.predict(prs_te.reshape(-1, 1))
        r2   = r2_score(y_te, pred)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        rows.append({"trait": trait, "method": "prs_ct", "p_threshold": p_thr,
                     "n_snps": n_snps, "r2_test": round(r2, 5), "rmse_test": round(rmse, 5)})
        log.info(f"    PRS p<{p_thr:.0e}: {n_snps} SNPs  R²={r2:.4f}")

    return pd.DataFrame(rows)


# ── LASSO regularisation path ────────────────────────────────────
def lasso_regularisation_path(X_tr, y_tr, seed):
    from sklearn.linear_model import lasso_path, Lasso
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    log.info("    Computing LASSO regularisation path...")
    try:
        alphas, coefs, _ = lasso_path(X_tr, y_tr, n_alphas=50, random_state=seed)
        n_nonzero = (coefs != 0).sum(axis=0)
        r2_vals   = []
        kf = KFold(n_splits=3, shuffle=True, random_state=seed)
        for alpha in alphas:
            scores = []
            for tr_i, te_i in kf.split(X_tr):
                m = Lasso(alpha=alpha, max_iter=5000, random_state=seed)
                m.fit(X_tr[tr_i], y_tr.iloc[tr_i])
                scores.append(r2_score(y_tr.iloc[te_i], m.predict(X_tr[te_i])))
            r2_vals.append(np.mean(scores))
        return pd.DataFrame({"alpha": alphas, "n_nonzero": n_nonzero, "r2_cv": r2_vals})
    except Exception as e:
        log.warning(f"    LASSO path failed: {e}")
        return pd.DataFrame()


def _save_fig(fig, stem):
    fig.write_html(f"{stem}.html")
    try:
        fig.write_image(f"{stem}.png",
                        width=fig.layout.width or 660,
                        height=fig.layout.height or 480,
                        scale=2)
    except Exception:
        pass


# ── Figure: Predicted vs Observed ────────────────────────────────
def fig_pred_obs(pred_obs_df, trait, best_model, out_dir):
    import plotly.graph_objects as go
    sub = pred_obs_df[(pred_obs_df["trait"] == trait) & (pred_obs_df["model"] == best_model)]
    if sub.empty:
        return
    r2  = float(np.corrcoef(sub["observed"], sub["predicted"])[0, 1] ** 2)
    pad = 0.15
    mn  = min(sub["observed"].min(), sub["predicted"].min()) - pad
    mx  = max(sub["observed"].max(), sub["predicted"].max()) + pad
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=sub["observed"], y=sub["predicted"], mode="markers",
        name="Test samples",
        marker=dict(color=PALETTE[0], size=5, opacity=0.60,
                    line=dict(width=0.3, color="white"))))
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx], mode="lines", name="Identity (y = x)",
        line=dict(color="#ef4444", dash="dash", width=1.5)))
    layout = pub_layout(
        title  = f"Predicted vs Observed — {trait.replace('_',' ').title()} ({best_model})",
        xlabel = "Observed (standardised)",
        ylabel = "Predicted (standardised)",
    )
    layout["annotations"] = [dict(
        x=0.07, y=0.93, xref="paper", yref="paper",
        text=f"<b>R² = {r2:.3f}</b>", showarrow=False,
        font=dict(size=11, color="#0d2147"),
        bgcolor="rgba(255,255,255,0.90)",
        bordercolor="#cbd5e1", borderwidth=1, borderpad=4,
    )]
    fig.update_layout(**layout)
    _save_fig(fig, out_dir / f"prediction_figures/{trait}_pred_obs")


# ── Figure: LASSO regularisation path ────────────────────────────
def fig_lasso_path(path_df, trait, out_dir):
    import plotly.graph_objects as go
    if path_df.empty:
        return
    best_idx = path_df["r2_cv"].idxmax()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=path_df["n_nonzero"], y=path_df["r2_cv"],
        mode="lines+markers", name="CV R²",
        line=dict(color=PALETTE[0], width=2.2),
        marker=dict(size=5, color=PALETTE[0])))
    fig.add_trace(go.Scatter(
        x=[path_df.loc[best_idx, "n_nonzero"]],
        y=[path_df.loc[best_idx, "r2_cv"]],
        mode="markers", name="Optimal λ",
        marker=dict(color="#ef4444", size=12, symbol="star",
                    line=dict(width=1, color="white"))))
    fig.update_layout(**pub_layout(
        title  = f"LASSO Regularisation Path — {trait.replace('_',' ').title()}",
        xlabel = "Non-Zero Coefficients",
        ylabel = "R² (3-fold CV)",
    ))
    _save_fig(fig, out_dir / f"prediction_figures/{trait}_lasso_path")


# ── Figure: PRS threshold sweep ──────────────────────────────────
def fig_prs_sweep(prs_df, trait, out_dir):
    import plotly.graph_objects as go
    if prs_df.empty:
        return
    sub = prs_df[prs_df["trait"] == trait].sort_values("p_threshold")
    if sub.empty:
        return
    x_labels = sub["p_threshold"].apply(lambda v: f"{v:.0e}").tolist()
    colors   = [PALETTE[0] if r2 >= 0 else "#ef4444" for r2 in sub["r2_test"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_labels, y=sub["r2_test"], name="R² (test set)",
        marker=dict(color=colors, opacity=0.88,
                    line=dict(width=0.6, color="white")),
        width=0.6))
    layout = pub_layout(
        title  = f"PRS C+T Performance — {trait.replace('_',' ').title()}",
        xlabel = "p-value Threshold",
        ylabel = "R² (held-out test)",
    )
    layout["xaxis"]["tickangle"] = -35
    fig.update_layout(**layout)
    _save_fig(fig, out_dir / f"prediction_figures/{trait}_prs_sweep")


# ── Figure: Model comparison ─────────────────────────────────────
def fig_model_comparison(results_df, trait, out_dir):
    import plotly.graph_objects as go
    sub = results_df[results_df["trait"] == trait].copy()
    if sub.empty:
        return
    sub = sub.sort_values("r2_test", ascending=True)
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(sub))]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sub["r2_test"], y=sub["model"],
        orientation="h",
        marker=dict(color=colors, opacity=0.88,
                    line=dict(width=0.6, color="white")),
        width=0.55,
        text=[f"{v:.4f}" for v in sub["r2_test"]],
        textposition="outside", textfont=dict(size=10),
    ))
    layout = pub_layout(
        title  = f"Model Comparison — {trait.replace('_',' ').title()}",
        xlabel = "R² (test set)", ylabel="",
        height = max(280, 200 + len(sub) * 50),
    )
    layout["margin"]["l"] = 110
    fig.update_layout(**layout)
    _save_fig(fig, out_dir / f"prediction_figures/{trait}_model_comparison")


# ── Safe write — FIX #2 & #3 ────────────────────────────────────
def safe_write(data, path):
    """
    Always write a TSV file (even if empty) so Nextflow glob patterns are satisfied.
    `data` can be: a list of dicts, a list of DataFrames, or a single DataFrame.
    """
    if isinstance(data, pd.DataFrame):
        df = data
    elif isinstance(data, list):
        if not data:
            df = pd.DataFrame()
        elif isinstance(data[0], dict):
            df = pd.DataFrame(data)
        else:
            non_empty = [f for f in data if isinstance(f, pd.DataFrame) and not f.empty]
            df = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
    else:
        df = pd.DataFrame()
    df.to_csv(path, sep="\t", index=False)
    log.info(f"  Wrote {Path(path).name} ({len(df)} rows)")


# ── Main ─────────────────────────────────────────────────────────
def main():
    import optuna
    from sklearn.model_selection import KFold, train_test_split, cross_val_score
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    args = parse_args()
    out  = Path(args.out_dir)
    (out / "prediction_figures").mkdir(parents=True, exist_ok=True)

    quant_traits = [t.strip() for t in args.quant_traits.split(",")]
    model_names  = [m.strip() for m in args.models.split(",")]
    p_thresholds = [float(p) for p in args.prs_p_thresholds.split(",")]

    log.info(f"Loading feature matrix: {args.feature_matrix}")
    X = pd.read_csv(args.feature_matrix, sep="\t", index_col=0, compression="gzip")
    log.info(f"Loading label matrix: {args.label_matrix}")
    Y = pd.read_csv(args.label_matrix,   sep="\t", index_col=0, compression="gzip")
    common = X.index.intersection(Y.index)
    X = X.loc[common]; Y = Y.loc[common]

    # ── Load + normalise sumstats (FIX #1) ──────────────────────
    ss_frames = []
    for path in args.sumstats:
        try:
            df = pd.read_csv(path, sep="\t", compression="gzip", low_memory=False)
            df = normalise_sumstats(df)
            need = {"ID", "BETA", "PVAL"}
            if need.issubset(df.columns):
                keep = [c for c in ["ID", "CHROM", "GENPOS", "ALLELE0", "ALLELE1",
                                    "A1FREQ", "BETA", "PVAL", "TRAIT"] if c in df.columns]
                ss_frames.append(df[keep])
            else:
                missing = need - set(df.columns)
                log.warning(f"  Skipping {Path(path).name}: missing {missing} "
                            f"(available: {list(df.columns[:8])})")
        except Exception as e:
            log.warning(f"  Could not load {Path(path).name}: {e}")

    sumstats = pd.concat(ss_frames, ignore_index=True) if ss_frames else pd.DataFrame()
    if sumstats.empty:
        log.warning("  No usable sumstats — PRS C+T skipped for all traits")

    all_results    = []   # list of dicts → converted to DataFrame at write time
    all_pred_obs   = []
    all_prs_ct     = []
    all_lasso_path = []
    all_coefs      = []

    for trait in quant_traits:
        if trait not in Y.columns:
            log.warning(f"  Trait '{trait}' not in labels — skipping")
            continue
        y  = Y[trait].dropna()
        Xt = X.loc[y.index]
        log.info(f"  ─── Trait: {trait}  (n={len(y)}) ───")

        X_tr, X_te, y_tr, y_te = train_test_split(
            Xt, y, test_size=args.test_size, random_state=args.seed)
        cv = KFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)

        best_r2, best_model_name = -999, None

        for mname in model_names:
            if mname == "prs_ct":
                prs_rows = prs_clumping_and_thresholding(
                    sumstats, Xt, y_tr, y_te, p_thresholds, args.seed, trait)
                if not prs_rows.empty:
                    all_prs_ct.append(prs_rows)
                continue

            log.info(f"    Model: {mname} (Optuna {args.n_trials} trials)")
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=args.seed))

            def objective(trial, mn=mname):
                m = make_reg_model(mn, trial, args.seed, args.threads)
                return float(np.mean(cross_val_score(
                    m, X_tr.values, y_tr, cv=cv, scoring="r2", n_jobs=1)))

            study.optimize(objective, n_trials=args.n_trials, show_progress_bar=False)
            bp = study.best_trial

            class _FakeTrial:
                def __init__(self, params): self.params = params
                def suggest_float(self, n, lo, hi, **kw): return self.params.get(n, (lo+hi)/2)
                def suggest_int(self, n, lo, hi, **kw): return self.params.get(n, lo)
                def suggest_categorical(self, n, c, **kw): return self.params.get(n, c[0])

            model = make_reg_model(mname, _FakeTrial(bp.params), args.seed, args.threads)
            model.fit(X_tr.values, y_tr)
            y_pred = model.predict(X_te.values)

            r2   = r2_score(y_te, y_pred)
            rmse = np.sqrt(mean_squared_error(y_te, y_pred))
            mae  = mean_absolute_error(y_te, y_pred)
            log.info(f"    R²-CV={bp.value:.4f}  R²-test={r2:.4f}  RMSE={rmse:.4f}")

            all_results.append({
                "trait": trait, "model": mname,
                "r2_cv": round(bp.value, 4), "r2_test": round(r2, 4),
                "rmse_test": round(rmse, 4),  "mae_test": round(mae, 4),
                "n_train": len(y_tr), "n_test": len(y_te),
                "best_params": json.dumps(bp.params),
            })
            for obs_v, pred_v in zip(y_te, y_pred):
                all_pred_obs.append({"trait": trait, "model": mname,
                                     "observed": float(obs_v), "predicted": float(pred_v)})

            if mname == "lasso":
                path_df = lasso_regularisation_path(X_tr.values, y_tr, args.seed)
                if not path_df.empty:
                    path_df["trait"] = trait
                    all_lasso_path.append(path_df)

            if hasattr(model, "coef_"):
                coef_df = pd.DataFrame({
                    "trait": trait, "model": mname,
                    "feature": Xt.columns, "coefficient": model.coef_,
                })
                coef_df = coef_df[coef_df["coefficient"] != 0]
                if not coef_df.empty:
                    all_coefs.append(coef_df)

            if r2 > best_r2:
                best_r2, best_model_name = r2, mname

        # Per-trait figures
        if best_model_name and all_pred_obs:
            fig_pred_obs(pd.DataFrame(all_pred_obs), trait, best_model_name, out)
        if all_lasso_path:
            fig_lasso_path(all_lasso_path[-1], trait, out)
        if all_prs_ct:
            prs_all = pd.concat([f for f in all_prs_ct if not f.empty], ignore_index=True)
            fig_prs_sweep(prs_all, trait, out)
        if all_results:
            fig_model_comparison(pd.DataFrame(all_results), trait, out)

    # ── Write outputs (FIX #2 + #3: always write all expected files) ──
    safe_write(all_results,    out / "all_pred_results.tsv")
    safe_write(all_pred_obs,   out / "all_pred_obs.tsv")
    safe_write(all_prs_ct,     out / "all_prs_ct_results.tsv")
    safe_write(all_lasso_path, out / "all_lasso_path.tsv")
    safe_write(all_coefs,      out / "all_feature_coefficients.tsv")

    log.info("Predictive modelling complete.")


if __name__ == "__main__":
    main()
