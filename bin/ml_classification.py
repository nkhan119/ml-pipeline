#!/usr/bin/env python3
"""
ml_classification.py  —  Phase B-2: Binary Trait Classification
Models : Random Forest · XGBoost · SVM (RBF) · Logistic Regression (L2)
Tuning : Optuna (TPE sampler, AUC-ROC objective)
"""

import argparse, gzip, json, logging, os, warnings, sys
from pathlib import Path
import numpy  as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "[%(asctime)s] %(levelname)s  %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger(__name__)


# ── Lazy imports (conda env may not have all deps at parse time) ─
def _imports():
    global RandomForestClassifier, XGBClassifier, SVC, LogisticRegression
    global StratifiedKFold, cross_val_predict, train_test_split
    global roc_curve, auc, precision_recall_curve, average_precision_score
    global confusion_matrix, classification_report
    global StandardScaler, label_binarize
    global shap, optuna, go, make_subplots

    from sklearn.ensemble    import RandomForestClassifier
    from xgboost             import XGBClassifier
    from sklearn.svm         import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                         train_test_split)
    from sklearn.metrics     import (roc_curve, auc, precision_recall_curve,
                                     average_precision_score, confusion_matrix,
                                     classification_report)
    from sklearn.preprocessing import StandardScaler, label_binarize
    import shap
    import optuna
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return (RandomForestClassifier, XGBClassifier, SVC, LogisticRegression,
            StratifiedKFold, cross_val_predict, train_test_split,
            roc_curve, auc, precision_recall_curve, average_precision_score,
            confusion_matrix, classification_report,
            StandardScaler, label_binarize,
            shap, optuna, go, make_subplots)


# ── CLI ─────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_matrix", required=True)
    p.add_argument("--label_matrix",   required=True)
    p.add_argument("--binary_traits",  default="cad,t2d,hypertension")
    p.add_argument("--models",         default="rf,xgboost,svm,logreg")
    p.add_argument("--cv_folds",       type=int,   default=5)
    p.add_argument("--n_trials",       type=int,   default=50)
    p.add_argument("--test_size",      type=float, default=0.20)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--threads",        type=int,   default=8)
    p.add_argument("--out_dir",        default=".")
    return p.parse_args()


# ── Model factory + Optuna search spaces ───────────────────────
def make_model(name, trial, seed, threads):
    if name == "rf":
        return RandomForestClassifier(
            n_estimators     = trial.suggest_int("n_estimators", 200, 800, step=100),
            max_depth        = trial.suggest_int("max_depth", 4, 20),
            min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10),
            max_features     = trial.suggest_categorical("max_features", ["sqrt","log2",0.3,0.5]),
            class_weight     = "balanced",
            n_jobs           = threads,
            random_state     = seed
        )
    elif name == "xgboost":
        return XGBClassifier(
            n_estimators     = trial.suggest_int("n_estimators", 100, 600, step=50),
            max_depth        = trial.suggest_int("max_depth", 3, 10),
            learning_rate    = trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            subsample        = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            reg_lambda       = trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            scale_pos_weight = trial.suggest_float("scale_pos_weight", 0.5, 5.0),
            eval_metric      = "logloss",
            use_label_encoder= False,
            n_jobs           = threads,
            random_state     = seed,
            verbosity        = 0
        )
    elif name == "svm":
        return SVC(
            C                = trial.suggest_float("C", 1e-2, 100.0, log=True),
            gamma            = trial.suggest_categorical("gamma", ["scale","auto"]),
            kernel           = "rbf",
            class_weight     = "balanced",
            probability      = True,
            random_state     = seed
        )
    elif name == "logreg":
        return LogisticRegression(
            C                = trial.suggest_float("C", 1e-3, 10.0, log=True),
            max_iter         = 2000,
            class_weight     = "balanced",
            solver           = "saga",
            n_jobs           = threads,
            random_state     = seed
        )
    else:
        raise ValueError(f"Unknown model: {name}")


# ── Optuna objective ────────────────────────────────────────────
def optuna_objective(trial, name, X_tr, y_tr, cv, seed, threads):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    model = make_model(name, trial, seed, threads)
    scores = cross_val_score(model, X_tr, y_tr, cv=cv,
                              scoring="roc_auc", n_jobs=1)
    return scores.mean()


# ── Plotly helpers ──────────────────────────────────────────────
BLUE_PALETTE = ["#2563eb","#0891b2","#7c3aed","#d97706","#16a34a"]
FONT = "IBM Plex Sans, sans-serif"

def plotly_layout(title="", xlabel="", ylabel="", width=700, height=500):
    """Publication-quality layout: white background, no gridlines, clean spines."""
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
        margin       = dict(t=58, r=30, b=65, l=72),
        width        = width,
        height       = height,
    )


# ── Compute SHAP values ─────────────────────────────────────────
def compute_shap(model, X_bg, X_exp, model_name, n_bg=200, seed=42):
    """
    Always returns a 1-D float64 array of shape (n_features,).

    SHAP API inconsistencies across versions:
      - Old TreeExplainer (RF): list of 2 arrays, shape (n_samples, n_features) each
      - New TreeExplainer (RF): single array, shape (n_samples, n_features, n_classes)
      - XGBoost TreeExplainer: (n_samples, n_features) — stable
      - KernelExplainer: list of 2 arrays (n_samples, n_features) each
    Strategy: convert everything to ndarray, take class-1 slice if 3-D or list,
    then mean over samples (axis=0) → guaranteed (n_features,).
    """
    n_features = X_exp.shape[1]
    try:
        if model_name in ("rf", "xgboost"):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_exp)
        else:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X_bg), min(n_bg, len(X_bg)), replace=False)
            # Use .iloc for positional indexing regardless of DataFrame index labels,
            # then convert to numpy so KernelExplainer never sees a pandas Index
            bg_arr = X_bg.iloc[idx].values if hasattr(X_bg, "iloc") else X_bg[idx]
            exp_arr = X_exp[:100].values if hasattr(X_exp, "iloc") else X_exp[:100]
            explainer = shap.KernelExplainer(model.predict_proba, bg_arr)
            shap_vals = explainer.shap_values(exp_arr, nsamples=100)

        # Normalise to ndarray
        if isinstance(shap_vals, list):
            # list[class0, class1] — take class 1
            shap_vals = np.array(shap_vals[1])
        else:
            shap_vals = np.array(shap_vals)

        # 3-D: (n_samples, n_features, n_classes) — new SHAP for RF
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]   # class-1 slice → (n_samples, n_features)

        # Should now be 2-D (n_samples, n_features); collapse over samples
        if shap_vals.ndim == 2:
            result = np.abs(shap_vals).mean(axis=0)
        elif shap_vals.ndim == 1:
            result = np.abs(shap_vals)
        else:
            raise ValueError(f"Unexpected SHAP array ndim={shap_vals.ndim}")

        assert result.shape == (n_features,), f"Shape mismatch: {result.shape}"
        return result.astype(np.float64)

    except Exception as e:
        log.warning(f"  SHAP failed for {model_name}: {e}")
        return np.zeros(n_features, dtype=np.float64)


# ── Main per-trait loop ─────────────────────────────────────────
def run_trait(trait, X, y, model_names, cv_folds, n_trials, test_size, seed, threads, out):
    log.info(f"  ─── Trait: {trait}  (n_cases={y.sum()}, n_controls={(y==0).sum()}) ───")

    # Train / test split
    from sklearn.model_selection import train_test_split, StratifiedKFold
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    all_results  = []
    roc_rows     = []
    pr_rows      = []
    confmat_rows = []
    shap_rows    = []
    optuna_rows  = []

    for mname in model_names:
        log.info(f"    Model: {mname}  (Optuna {n_trials} trials)")

        # Optuna tuning
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(
            lambda trial: optuna_objective(trial, mname, X_tr, y_tr, cv, seed, threads),
            n_trials   = n_trials,
            show_progress_bar = False
        )
        best_trial = study.best_trial
        log.info(f"    Best AUC = {best_trial.value:.4f} | params = {best_trial.params}")

        # Record optuna trials
        for t in study.trials:
            row = {"trait": trait, "model": mname,
                   "trial": t.number, "auc_cv": t.value}
            row.update(t.params)
            optuna_rows.append(row)

        # Fit best model on full training set
        model = make_model(mname,
                           type("T", (), {"suggest_int": lambda s,n,lo,hi,**kw: best_trial.params.get(n,lo),
                                          "suggest_float": lambda s,n,lo,hi,**kw: best_trial.params.get(n,(lo+hi)/2),
                                          "suggest_categorical": lambda s,n,c,**kw: best_trial.params.get(n,c[0])})(),
                           seed, threads)
        model.fit(X_tr, y_tr)

        # Test set predictions
        y_prob = model.predict_proba(X_te)[:, 1]
        y_pred = model.predict(X_te)

        # ROC
        fpr, tpr, thr = roc_curve(y_te, y_prob)
        roc_auc = auc(fpr, tpr)
        for f, t in zip(fpr, tpr):
            roc_rows.append({"trait": trait, "model": mname, "fpr": f, "tpr": t})

        # PR
        prec, rec, _ = precision_recall_curve(y_te, y_prob)
        ap = average_precision_score(y_te, y_prob)
        for pr, rc in zip(prec, rec):
            pr_rows.append({"trait": trait, "model": mname, "precision": pr, "recall": rc})

        # Confusion matrix
        cm = confusion_matrix(y_te, y_pred)
        for i in range(2):
            for j in range(2):
                confmat_rows.append({"trait": trait, "model": mname,
                                     "actual": i, "predicted": j, "count": cm[i, j]})

        # SHAP
        shap_mean_abs = compute_shap(model, X_tr, X_te[:min(200, len(X_te))], mname, seed=seed)
        for feat, val in zip(X.columns, shap_mean_abs):
            shap_rows.append({"trait": trait, "model": mname, "feature": feat,
                              "shap_mean_abs": float(np.ravel(val)[0])})

        # CV metrics
        y_cv_prob = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        y_cv_pred = cross_val_predict(model, X_tr, y_tr, cv=cv, method="predict")
        cv_auc = roc_auc_score(y_tr, y_cv_prob)
        cv_f1  = f1_score(y_tr, y_cv_pred, zero_division=0)
        cv_acc = accuracy_score(y_tr, y_cv_pred)

        all_results.append({
            "trait": trait, "model": mname,
            "auc_cv": round(cv_auc, 4),
            "auc_test": round(roc_auc, 4),
            "f1_test": round(f1_score(y_te, y_pred, zero_division=0), 4),
            "acc_test": round(accuracy_score(y_te, y_pred), 4),
            "ap_test":  round(ap, 4),
            "n_cases_train": int(y_tr.sum()),
            "n_ctrl_train":  int((y_tr == 0).sum()),
            "best_params": json.dumps(best_trial.params)
        })
        log.info(f"    AUC-CV={cv_auc:.4f}  AUC-test={roc_auc:.4f}  F1={f1_score(y_te,y_pred,zero_division=0):.4f}")

    return (pd.DataFrame(all_results),
            pd.DataFrame(roc_rows),
            pd.DataFrame(pr_rows),
            pd.DataFrame(confmat_rows),
            pd.DataFrame(shap_rows),
            pd.DataFrame(optuna_rows))


# ── Plotly figure: ROC ─────────────────────────────────────────
def fig_roc(roc_df, results_df, trait, out_dir):
    import plotly.graph_objects as go
    fig = go.Figure()
    for i, mname in enumerate(roc_df["model"].unique()):
        sub = roc_df[roc_df["model"] == mname]
        auc_val = results_df.loc[
            (results_df["trait"] == trait) & (results_df["model"] == mname), "auc_test"
        ].values
        auc_str = f"{auc_val[0]:.3f}" if len(auc_val) else "—"
        fig.add_trace(go.Scatter(
            x=sub["fpr"], y=sub["tpr"], mode="lines",
            name=f"{mname} (AUC = {auc_str})",
            line=dict(color=BLUE_PALETTE[i % len(BLUE_PALETTE)], width=2.2)))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Random (AUC = 0.500)",
        line=dict(color="#94a3b8", dash="dot", width=1.5)))
    fig.update_layout(**plotly_layout(
        f"ROC Curve — {trait.replace('_', ' ').title()}",
        "False Positive Rate", "True Positive Rate"))
    fig.write_html(str(out_dir / f"clf_figures/{trait}_roc.html"))
    try: fig.write_image(str(out_dir / f"clf_figures/{trait}_roc.png"), width=700, height=500, scale=2)
    except: pass


# ── Plotly figure: SHAP bar ────────────────────────────────────
def fig_shap_bar(shap_df, trait, best_model, out_dir, top_n=25):
    import plotly.graph_objects as go
    sub = shap_df[(shap_df["trait"] == trait) & (shap_df["model"] == best_model)]
    sub = sub.nlargest(top_n, "shap_mean_abs")
    colors = ["#2563eb" if "PC" not in f else "#0891b2" for f in sub["feature"]]
    fig = go.Figure(go.Bar(
        x=sub["shap_mean_abs"], y=sub["feature"],
        orientation="h",
        marker=dict(color=colors, opacity=0.88, line=dict(width=0.5, color="white")),
        width=0.65,
    ))
    layout = plotly_layout(
        f"SHAP Feature Importance — {trait.replace('_', ' ').title()} ({best_model})",
        "Mean |SHAP Value|", "", width=820, height=max(460, 200 + len(sub) * 18))
    layout["margin"]["l"] = 230
    fig.update_layout(**layout)
    fig.write_html(str(out_dir / f"clf_figures/{trait}_shap.html"))
    try: fig.write_image(str(out_dir / f"clf_figures/{trait}_shap.png"),
                         width=820, height=max(460, 200+len(sub)*18), scale=2)
    except: pass


# ── Plotly figure: Confusion matrix ───────────────────────────
def fig_confmat(cm_df, trait, best_model, out_dir):
    import plotly.graph_objects as go
    sub = cm_df[(cm_df["trait"] == trait) & (cm_df["model"] == best_model)]
    mat = np.zeros((2, 2), dtype=int)
    for _, row in sub.iterrows():
        mat[int(row["actual"])][int(row["predicted"])] = int(row["count"])
    # Annotate each cell: raw count + percentage
    total = mat.sum()
    annot = [[f"{mat[i,j]}<br>({100*mat[i,j]/max(total,1):.1f}%)" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=mat, x=["Pred: Control", "Pred: Case"],
        y=["Actual: Control", "Actual: Case"],
        colorscale=[[0, "#eff6ff"], [1, "#1e50a2"]],
        text=annot, texttemplate="%{text}",
        textfont=dict(size=13), showscale=False,
    ))
    layout = plotly_layout(
        f"Confusion Matrix — {trait.replace('_', ' ').title()} ({best_model})",
        width=500, height=440)
    layout["margin"] = dict(t=58, r=24, b=56, l=130)
    layout["xaxis"]["showgrid"] = False
    layout["yaxis"]["showgrid"] = False
    layout["xaxis"]["linecolor"] = "rgba(0,0,0,0)"
    layout["yaxis"]["linecolor"] = "rgba(0,0,0,0)"
    fig.update_layout(**layout)
    fig.write_html(str(out_dir / f"clf_figures/{trait}_confmat.html"))
    try: fig.write_image(str(out_dir / f"clf_figures/{trait}_confmat.png"), width=500, height=440, scale=2)
    except: pass


# ── Main ───────────────────────────────────────────────────────
def main():
    args = parse_args()
    _imports()

    out   = Path(args.out_dir)
    (out / "clf_figures").mkdir(parents=True, exist_ok=True)

    binary_traits = [t.strip() for t in args.binary_traits.split(",")]
    model_names   = [m.strip() for m in args.models.split(",")]

    log.info(f"Loading feature matrix: {args.feature_matrix}")
    X = pd.read_csv(args.feature_matrix, sep="\t", index_col=0, compression="gzip")
    log.info(f"Loading label matrix: {args.label_matrix}")
    Y = pd.read_csv(args.label_matrix,   sep="\t", index_col=0, compression="gzip")

    common = X.index.intersection(Y.index)
    X = X.loc[common]; Y = Y.loc[common]

    all_results   = []
    all_roc       = []
    all_pr        = []
    all_confmat   = []
    all_shap      = []
    all_optuna    = []

    for trait in binary_traits:
        if trait not in Y.columns:
            log.warning(f"  Trait '{trait}' not in label matrix — skipping")
            continue
        y = Y[trait].dropna().astype(int)

        # FIX: recode any binary encoding to {0,1}
        # Handles {1,2} (PLINK/REGENIE convention), {-1,1}, or arbitrary pair
        uvals = sorted(y.unique())
        if len(uvals) == 2 and set(uvals) != {0, 1}:
            old_enc = dict(zip(uvals, [0, 1]))
            log.info(f"  Recoding {trait}: {uvals[0]}→0, {uvals[1]}→1")
            y = y.map(old_enc)

        Xt = X.loc[y.index]

        if y.nunique() < 2 or y.sum() < 20:
            log.warning(f"  Trait '{trait}': insufficient cases ({y.sum()}) — skipping")
            continue

        res, roc, pr, cm, sv, opt = run_trait(
            trait, Xt, y, model_names, args.cv_folds,
            args.n_trials, args.test_size, args.seed, args.threads, out
        )
        all_results.append(res)
        all_roc.append(roc)
        all_pr.append(pr)
        all_confmat.append(cm)
        all_shap.append(sv)
        all_optuna.append(opt)

        # Figures
        best_model = res.sort_values("auc_test", ascending=False)["model"].iloc[0]
        for _fig_fn, _fig_args in [
            (fig_roc,      (roc, res, trait, out)),
            (fig_shap_bar, (sv, trait, best_model, out)),
            (fig_confmat,  (cm, trait, best_model, out)),
        ]:
            try:
                _fig_fn(*_fig_args)
            except Exception as _e:
                log.warning(f"  Figure {_fig_fn.__name__} failed for {trait}: {_e}")

    # Write consolidated outputs — always produce every file (Nextflow glob safety)
    def safe_write(frames, path):
        non_empty = [f for f in frames if isinstance(f, pd.DataFrame) and not f.empty]
        df = pd.concat(non_empty, ignore_index=True) if non_empty else pd.DataFrame()
        df.to_csv(path, sep="\t", index=False)
        log.info(f"  Wrote {Path(path).name} ({len(df)} rows)")

    safe_write(all_results, out / "all_clf_results.tsv")
    safe_write(all_roc,     out / "all_roc_data.tsv")
    safe_write(all_pr,      out / "all_pr_data.tsv")
    safe_write(all_confmat, out / "all_confmat.tsv")
    safe_write(all_shap,    out / "all_shap_values.tsv")
    safe_write(all_optuna,  out / "all_optuna_trials.tsv")

    log.info("Classification complete.")


if __name__ == "__main__":
    main()
