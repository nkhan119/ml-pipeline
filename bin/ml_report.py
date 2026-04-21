#!/usr/bin/env python3
"""
ml_report.py — Phase B-5: Integrated ML Report

"""

import argparse, json, logging, warnings
from pathlib import Path
from datetime import datetime
import numpy  as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
    format="[%(asctime)s] %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger(__name__)

# ── design constants ─────────────────────────────────────────────
PAL  = ["#2563eb","#0891b2","#7c3aed","#d97706","#16a34a","#dc2626","#0d9488","#9333ea"]
FS   = 10   # base font size for matplotlib
FW   = 6.5  # default figure width inches

def _style(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ["left","bottom"]:
        ax.spines[s].set_color("#94a3b8")
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors="#94a3b8", labelsize=FS-1, length=3)
    ax.xaxis.label.set_size(FS)
    ax.yaxis.label.set_size(FS)
    ax.title.set_size(FS+1)
    ax.title.set_color("#0d2147")
    ax.title.set_fontweight("normal")

def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    log.info(f"  PNG: {Path(path).name}")


# ── CLI ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_matrix", required=True)
    p.add_argument("--clf_results",    nargs="+", default=[])
    p.add_argument("--roc_data",       nargs="+", default=[])
    p.add_argument("--shap_values",    nargs="+", default=[])
    p.add_argument("--clust_results",  nargs="+", default=[])
    p.add_argument("--clust_umap",     nargs="+", default=[])
    p.add_argument("--clust_metrics",  nargs="+", default=[])
    p.add_argument("--pred_results",   nargs="+", default=[])
    p.add_argument("--prs_ct_results", nargs="+", default=[])
    p.add_argument("--lasso_path",     nargs="+", default=[])
    p.add_argument("--eigenvec",       required=True)
    p.add_argument("--pop_file",       required=True)
    p.add_argument("--author",      default="Nadeem Khan")
    p.add_argument("--affiliation", default="Bioinformatician")
    p.add_argument("--institute",   default="INRS-CAFSB")
    p.add_argument("--github",      default="github.com/nkhan119")
    p.add_argument("--version",     default="1.0.0")
    p.add_argument("--out_dir",     default=".")
    return p.parse_args()


def read(paths):
    frames = []
    for p in (paths or []):
        try:
            df = pd.read_csv(p, sep="\t")
            if not df.empty:
                frames.append(df)
        except Exception as e:
            log.warning(f"  skip {p}: {e}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ════════════════════════════════════════════════════════════════
# STATIC PNG FIGURES
# ════════════════════════════════════════════════════════════════

def png_auc_bar(clf_df, figs):
    if clf_df.empty: return
    traits = clf_df["trait"].unique()
    models = clf_df["model"].unique()
    x = np.arange(len(traits))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(FW, 4))
    for i, m in enumerate(models):
        vals = [clf_df[(clf_df["trait"]==t)&(clf_df["model"]==m)]["auc_test"].values
                for t in traits]
        vals = [v[0] if len(v) else np.nan for v in vals]
        ax.bar(x + i*w - (len(models)-1)*w/2, vals, w*0.9,
               label=m, color=PAL[i%len(PAL)], alpha=0.88)
    ax.axhline(0.5, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_"," ") for t in traits], fontsize=FS)
    ax.set_ylabel("AUC-ROC"); ax.set_ylim(0, 1.05)
    ax.set_title("Classification AUC-ROC — all traits")
    ax.legend(fontsize=FS-1, frameon=False)
    _style(ax); fig.tight_layout()
    _save(fig, figs/"clf_auc_bar.png")


def png_roc(roc_df, clf_df, figs):
    if roc_df.empty: return
    traits = roc_df["trait"].unique()
    cols   = min(len(traits), 3)
    rows   = (len(traits) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols*4.5, rows*4),
                             squeeze=False)
    for ti, trait in enumerate(traits):
        ax = axes[ti//cols][ti%cols]
        sub = roc_df[roc_df["trait"]==trait]
        for i, m in enumerate(sub["model"].unique()):
            ms = sub[sub["model"]==m]
            lbl = m
            if not clf_df.empty:
                row = clf_df[(clf_df["trait"]==trait)&(clf_df["model"]==m)]
                if not row.empty:
                    lbl = f"{m} (AUC={row['auc_test'].values[0]:.3f})"
            ax.plot(ms["fpr"], ms["tpr"],
                    color=PAL[i%len(PAL)], linewidth=1.8, label=lbl)
        ax.plot([0,1],[0,1], color="#94a3b8", linewidth=0.8, linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(trait.replace("_"," ").title())
        ax.legend(fontsize=FS-2, frameon=False)
        _style(ax)
    for ti in range(len(traits), rows*cols):
        axes[ti//cols][ti%cols].set_visible(False)
    fig.suptitle("ROC Curves", fontsize=FS+2, color="#0d2147", y=1.01)
    fig.tight_layout()
    _save(fig, figs/"clf_roc.png")


def png_shap(shap_df, figs, top_n=20):
    if shap_df.empty: return
    traits = shap_df["trait"].unique()
    for trait in traits:
        sub = shap_df[shap_df["trait"]==trait]
        best = sub.groupby("model")["shap_mean_abs"].sum().idxmax()
        sub  = (sub[sub["model"]==best]
                .nlargest(top_n,"shap_mean_abs")
                .sort_values("shap_mean_abs"))
        colors = [PAL[1] if str(f).startswith("PC") else PAL[0]
                  for f in sub["feature"]]
        h = max(3.5, len(sub)*0.28)
        fig, ax = plt.subplots(figsize=(7, h))
        ax.barh(sub["feature"].astype(str), sub["shap_mean_abs"],
                color=colors, alpha=0.88)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"SHAP — {trait.replace('_',' ').title()} ({best})")
        ax.tick_params(axis="y", labelsize=FS-1)
        _style(ax); fig.tight_layout()
        _save(fig, figs/f"clf_{trait}_shap.png")


def png_r2_bar(pred_df, figs):
    if pred_df.empty: return
    traits = pred_df["trait"].unique()
    models = pred_df["model"].unique()
    x = np.arange(len(traits))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(FW, 4))
    for i, m in enumerate(models):
        vals = [pred_df[(pred_df["trait"]==t)&(pred_df["model"]==m)]["r2_test"].values
                for t in traits]
        vals = [v[0] if len(v) else np.nan for v in vals]
        ax.bar(x + i*w - (len(models)-1)*w/2, vals, w*0.9,
               label=m, color=PAL[i%len(PAL)], alpha=0.88)
    ax.axhline(0, color="#94a3b8", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_"," ") for t in traits], fontsize=FS)
    ax.set_ylabel("R² (test set)")
    ax.set_title("Prediction R² — all traits")
    ax.legend(fontsize=FS-1, frameon=False)
    _style(ax); fig.tight_layout()
    _save(fig, figs/"pred_r2_bar.png")


def png_prs(prs_df, figs):
    if prs_df.empty: return
    traits = prs_df["trait"].unique()
    fig, ax = plt.subplots(figsize=(FW, 4))
    for i, t in enumerate(traits):
        sub = prs_df[prs_df["trait"]==t].sort_values("p_threshold")
        ax.plot(range(len(sub)), sub["r2_test"],
                marker="o", markersize=5, linewidth=1.8,
                color=PAL[i%len(PAL)], label=t.replace("_"," "))
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels([f"{v:.0e}" for v in sub["p_threshold"]],
                           rotation=40, ha="right", fontsize=FS-2)
    ax.axhline(0, color="#94a3b8", linewidth=0.7)
    ax.set_ylabel("R² (test)"); ax.set_xlabel("p-value threshold")
    ax.set_title("PRS Clumping-and-Thresholding")
    ax.legend(fontsize=FS-1, frameon=False)
    _style(ax); fig.tight_layout()
    _save(fig, figs/"pred_prs_sweep.png")


def png_lasso(lasso_df, figs):
    if lasso_df.empty: return
    traits = lasso_df["trait"].unique()
    fig, ax = plt.subplots(figsize=(FW, 4))
    for i, t in enumerate(traits):
        sub = lasso_df[lasso_df["trait"]==t]
        ax.plot(sub["n_nonzero"], sub["r2_cv"],
                color=PAL[i%len(PAL)], linewidth=1.8, marker="o",
                markersize=3, label=t.replace("_"," "))
        best = sub.loc[sub["r2_cv"].idxmax()]
        ax.scatter([best["n_nonzero"]], [best["r2_cv"]],
                   color=PAL[i%len(PAL)], s=60, zorder=5, marker="*")
    ax.set_xlabel("Non-zero coefficients"); ax.set_ylabel("R² (CV)")
    ax.set_title("LASSO regularisation path")
    ax.legend(fontsize=FS-1, frameon=False)
    _style(ax); fig.tight_layout()
    _save(fig, figs/"pred_lasso_path.png")


def png_summary(clf_df, pred_df, figs):
    frames = []
    if not clf_df.empty:
        t = clf_df[["trait","model","auc_test"]].rename(columns={"auc_test":"val"})
        frames.append(t)
    if not pred_df.empty:
        t = pred_df[["trait","model","r2_test"]].rename(columns={"r2_test":"val"})
        frames.append(t)
    if not frames: return
    df    = pd.concat(frames, ignore_index=True)
    pivot = df.pivot_table(index="trait", columns="model",
                           values="val", aggfunc="mean")
    if pivot.empty: return
    fig, ax = plt.subplots(figsize=(max(6, pivot.shape[1]*1.3),
                                    max(3.5, pivot.shape[0]*0.75)))
    im = ax.imshow(pivot.values.clip(0, 1), cmap="Blues",
                   vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right", fontsize=FS-1)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels([t.replace("_"," ").title() for t in pivot.index],
                       fontsize=FS-1)
    for r in range(pivot.shape[0]):
        for c in range(pivot.shape[1]):
            v = pivot.values[r,c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.3f}", ha="center", va="center",
                        fontsize=FS-1,
                        color="white" if v > 0.6 else "#334155")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    ax.set_title("Model performance — AUC (classification)  ·  R² (prediction)",
                 fontsize=FS+1, color="#0d2147", pad=10)
    ax.set_facecolor("white"); ax.grid(False)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(colors="#94a3b8")
    fig.tight_layout()
    _save(fig, figs/"summary_heatmap.png")


# ════════════════════════════════════════════════════════════════
# HTML REPORT — white background, real data
# ════════════════════════════════════════════════════════════════

def _j(df):
    """DataFrame → compact JSON string for embedding."""
    if df is None or df.empty: return "null"
    return json.dumps(df.to_dict(orient="list"))


def build_html(args, clf_df, roc_df, shap_df,
               pred_df, prs_df, lasso_df,
               umap_df=None, sil_df=None):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    clf_tbl  = (clf_df.to_html(index=False, classes="tbl", border=0,
                float_format=lambda x: f"{x:.4f}")
                if not clf_df.empty
                else "<p class='none'>No classification results.</p>")
    pred_tbl = (pred_df.to_html(index=False, classes="tbl", border=0,
                float_format=lambda x: f"{x:.4f}")
                if not pred_df.empty
                else "<p class='none'>No prediction results.</p>")

    pal_js = json.dumps(PAL)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>ML Report — {args.author}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.26.0/plotly.min.js"></script>
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500&family=IBM+Plex+Mono&display=swap');
html,body{{margin:0;padding:0;background:#ffffff;color:#0f172a;
  font-family:'IBM Plex Sans',sans-serif;font-size:13px;line-height:1.6}}
body{{padding:40px 48px;max-width:1100px;margin:0 auto}}
h1{{font-size:20px;font-weight:500;color:#0f172a;margin:0 0 4px}}
h2{{font-size:15px;font-weight:500;color:#0f172a;margin:36px 0 12px;
  padding-bottom:8px;border-bottom:1px solid #e2e8f0}}
h3{{font-size:12.5px;font-weight:500;color:#334155;margin:20px 0 8px}}
.meta{{font-size:11.5px;color:#64748b;margin:6px 0 28px;
  display:flex;gap:20px;flex-wrap:wrap;
  padding-bottom:20px;border-bottom:1px solid #e2e8f0}}
.meta b{{color:#334155}}
.badge{{background:#f1efe8;color:#444441;border:1px solid #d3d1c7;
  border-radius:4px;padding:1px 7px;font-size:10.5px;
  font-family:'IBM Plex Mono',monospace}}
.fig-row{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));
  gap:16px;margin:12px 0 24px}}
.fig-box{{border:1px solid #e2e8f0;border-radius:8px;
  background:#ffffff;padding:8px;min-height:320px}}
.tbl{{width:100%;border-collapse:collapse;font-size:11.5px;margin:8px 0}}
.tbl th{{background:#f8fafc;padding:6px 10px;text-align:left;
  font-weight:500;color:#334155;border-bottom:1px solid #e2e8f0;
  border-top:1px solid #e2e8f0}}
.tbl td{{padding:5px 10px;border-bottom:1px solid #e2e8f0;color:#334155}}
.tbl tr:hover td{{background:#f0f9ff}}
.none{{color:#94a3b8;font-style:italic;font-size:12px;padding:6px 0}}
.ovf{{overflow-x:auto}}
footer{{margin-top:48px;padding-top:16px;border-top:1px solid #e2e8f0;
  font-size:11px;color:#94a3b8}}
footer a{{color:#2563eb;text-decoration:none}}
</style>
</head>
<body>

<h1>ML Pipeline Report</h1>
<div class="meta">
  <span><b>Author</b> {args.author}</span>
  <span><b>Institute</b> {args.institute}</span>
  <span><b>Generated</b> {now}</span>
  <span><b>Version</b> <span class="badge">{args.version}</span></span>
  <span><b>GitHub</b> {args.github}</span>
</div>

<h2>Overview</h2>
<div class="fig-box" id="fig-overview" style="min-height:380px"></div>

<h2>Classification</h2>
<div class="fig-box" id="fig-auc" style="min-height:340px"></div>
<div class="fig-row" id="fig-roc-row"></div>
<div class="fig-row" id="fig-shap-row"></div>

<h2>Clustering</h2>
<div class="fig-row">
  <div class="fig-box" id="fig-clust-umap" style="min-height:360px"></div>
  <div class="fig-box" id="fig-clust-sil"  style="min-height:360px"></div>
</div>

<h2>Prediction</h2>
<div class="fig-box" id="fig-r2" style="min-height:340px"></div>
<div class="fig-box" id="fig-prs" style="min-height:320px"></div>
<div class="fig-box" id="fig-lasso" style="min-height:300px"></div>

<h2>Results tables</h2>
<div class="ovf">{clf_tbl}</div>
<div class="ovf">{pred_tbl}</div>

<footer>
  {args.author} &middot; {args.institute} &middot;
  <a href="https://{args.github}">{args.github}</a> &middot;
  Generated {now}
</footer>

<script>
const PAL={pal_js};
const FONT='IBM Plex Sans,sans-serif';
const CFG={{
  responsive:true,
  displayModeBar:true,
  modeBarButtonsToRemove:['select2d','lasso2d','autoScale2d'],
  displaylogo:false,
  toImageButtonOptions:{{format:'png',scale:2}}
}};

function L(title,x,y){{
  return{{
    title:{{text:title,font:{{size:12,color:'#0d2147'}},x:0.5,xanchor:'center'}},
    font:{{family:FONT,size:11,color:'#334155'}},
    paper_bgcolor:'#ffffff',plot_bgcolor:'#ffffff',
    xaxis:{{title:{{text:x,font:{{size:11}}}},showgrid:false,zeroline:false,
            linecolor:'#94a3b8',linewidth:1,ticks:'outside',ticklen:3,
            tickcolor:'#94a3b8',tickfont:{{size:10}}}},
    yaxis:{{title:{{text:y,font:{{size:11}}}},showgrid:false,zeroline:false,
            linecolor:'#94a3b8',linewidth:1,ticks:'outside',ticklen:3,
            tickcolor:'#94a3b8',tickfont:{{size:10}}}},
    legend:{{font:{{size:10}},bgcolor:'rgba(255,255,255,0.9)',
             bordercolor:'#e2e8f0',borderwidth:1}},
    margin:{{t:50,r:20,b:60,l:65}},
  }};
}}

const CLF  ={_j(clf_df)};
const ROC  ={_j(roc_df)};
const SHAP ={_j(shap_df)};
const PRED ={_j(pred_df)};
const PRS  ={_j(prs_df)};
const LASSO={_j(lasso_df)};
const UMAP ={_j(umap_df)};
const SIL  ={_j(sil_df)};

function uniq(a){{return[...new Set(a)];}}
function pick(obj,col,val){{
  const idx=obj[col].reduce((a,v,i)=>{{if(v===val)a.push(i);return a;}},[]);
  const o={{}};Object.keys(obj).forEach(k=>o[k]=idx.map(i=>obj[k][i]));
  return o;
}}
function get1(obj,cols,vals){{
  for(let i=0;i<obj[cols[0]].length;i++){{
    if(cols.every((c,j)=>obj[c][i]===vals[j]))return obj;
  }}
  return null;
}}
function val1(obj,retCol,filterCols,filterVals){{
  for(let i=0;i<obj[filterCols[0]].length;i++){{
    if(filterCols.every((c,j)=>obj[c][i]===filterVals[j]))
      return obj[retCol][i];
  }}
  return null;
}}

// Overview heatmap
(function(){{
  if(!CLF&&!PRED)return;
  const allTraits=[];
  const allModels=[];
  if(CLF){{uniq(CLF.trait).forEach(t=>allTraits.includes(t)||allTraits.push(t));
           uniq(CLF.model).forEach(m=>allModels.includes(m)||allModels.push(m));}}
  if(PRED){{uniq(PRED.trait).forEach(t=>allTraits.includes(t)||allTraits.push(t));
            uniq(PRED.model).forEach(m=>allModels.includes(m)||allModels.push(m));}}
  const z=allTraits.map(tr=>allModels.map(mo=>{{
    if(CLF){{const v=val1(CLF,'auc_test',['trait','model'],[tr,mo]);if(v!=null)return v;}}
    if(PRED){{const v=val1(PRED,'r2_test',['trait','model'],[tr,mo]);if(v!=null)return v;}}
    return null;
  }}));
  Plotly.newPlot('fig-overview',[{{
    z,x:allModels,y:allTraits.map(t=>t.replace(/_/g,' ')),
    type:'heatmap',colorscale:'Blues',
    text:z.map(r=>r.map(v=>v!=null?v.toFixed(3):'')),
    texttemplate:'%{{text}}',textfont:{{size:11}},
    colorbar:{{thickness:12,tickfont:{{size:10}},
               title:{{text:'AUC/R²',font:{{size:10}}}}}}
  }}],Object.assign(L('Performance overview — AUC (clf) · R² (pred)','',''),
    {{height:360}}),CFG);
}})();

// AUC grouped bar
(function(){{
  if(!CLF)return;
  const traits=uniq(CLF.trait);
  const models=uniq(CLF.model);
  Plotly.newPlot('fig-auc',models.map((m,i)=>{{
    return{{name:m,type:'bar',
            x:traits.map(t=>t.replace(/_/g,' ')),
            y:traits.map(t=>val1(CLF,'auc_test',['trait','model'],[t,m])),
            marker:{{color:PAL[i%PAL.length],opacity:.88}}}};
  }}),Object.assign(L('AUC-ROC — all traits','Trait','AUC-ROC'),
    {{barmode:'group',height:320,
      shapes:[{{type:'line',x0:-0.5,x1:traits.length-.5,
                y0:.5,y1:.5,line:{{color:'#94a3b8',dash:'dash',width:1}}}}]
    }}),CFG);
}})();

// ROC per trait
(function(){{
  if(!ROC)return;
  const row=document.getElementById('fig-roc-row');
  uniq(ROC.trait).forEach((trait)=>{{
    const wrap=document.createElement('div');
    wrap.className='fig-box';
    row.appendChild(wrap);
    const sub=pick(ROC,'trait',trait);
    const models=uniq(sub.model);
    const traces=models.map((m,i)=>{{
      const ms=pick(sub,'model',m);
      const auc=CLF?val1(CLF,'auc_test',['trait','model'],[trait,m]):null;
      const nm=m+(auc!=null?` (AUC=${{auc.toFixed(3)}})`:'');
      return{{x:ms.fpr,y:ms.tpr,mode:'lines',name:nm,
              line:{{color:PAL[i%PAL.length],width:2}}}};
    }});
    traces.push({{x:[0,1],y:[0,1],mode:'lines',name:'Random',
                  line:{{color:'#94a3b8',dash:'dot',width:1}}}});
    Plotly.newPlot(wrap,traces,
      Object.assign(L('ROC — '+trait.replace(/_/g,' '),
                      'FPR','TPR'),{{height:300}}),CFG);
  }});
}})();

// SHAP per trait
(function(){{
  if(!SHAP)return;
  const row=document.getElementById('fig-shap-row');
  uniq(SHAP.trait).forEach(trait=>{{
    const sub=pick(SHAP,'trait',trait);
    const models=uniq(sub.model);
    let best=models[0],bestSum=0;
    models.forEach(m=>{{
      const ms=pick(sub,'model',m);
      const s=ms.shap_mean_abs.reduce((a,b)=>a+b,0);
      if(s>bestSum){{bestSum=s;best=m;}}
    }});
    const ms=pick(sub,'model',best);
    const idx=[...ms.shap_mean_abs.keys()]
               .sort((a,b)=>ms.shap_mean_abs[b]-ms.shap_mean_abs[a])
               .slice(0,20).reverse();
    const feats=idx.map(i=>ms.feature[i]);
    const vals=idx.map(i=>ms.shap_mean_abs[i]);
    const wrap=document.createElement('div');
    wrap.className='fig-box';
    row.appendChild(wrap);
    Plotly.newPlot(wrap,[{{
      x:vals,y:feats,type:'bar',orientation:'h',
      marker:{{color:feats.map(f=>f.startsWith('PC')?'#0891b2':'#2563eb'),
               opacity:.88}}
    }}],Object.assign(
      L('SHAP — '+trait.replace(/_/g,' ').replace(/\\b\\w/g,c=>c.toUpperCase())+
        ' ('+best+')','Mean |SHAP|',''),
      {{height:400,margin:{{t:50,r:20,b:50,l:190}}}}),CFG);
  }});
}})();

// R² grouped bar
(function(){{
  if(!PRED)return;
  const traits=uniq(PRED.trait);
  const models=uniq(PRED.model);
  Plotly.newPlot('fig-r2',models.map((m,i)=>{{
    return{{name:m,type:'bar',
            x:traits.map(t=>t.replace(/_/g,' ')),
            y:traits.map(t=>val1(PRED,'r2_test',['trait','model'],[t,m])),
            marker:{{color:PAL[i%PAL.length],opacity:.88}}}};
  }}),Object.assign(L('R² (test set) — all traits','Trait','R²'),
    {{barmode:'group',height:320,
      shapes:[{{type:'line',x0:-0.5,x1:traits.length-.5,
                y0:0,y1:0,line:{{color:'#94a3b8',width:.8}}}}]
    }}),CFG);
}})();

// PRS sweep
(function(){{
  if(!PRS)return;
  const traits=uniq(PRS.trait);
  Plotly.newPlot('fig-prs',traits.map((t,i)=>{{
    const sub=pick(PRS,'trait',t);
    const sorted=[...sub.p_threshold.keys()]
                  .sort((a,b)=>sub.p_threshold[a]-sub.p_threshold[b]);
    return{{x:sorted.map(i=>String(sub.p_threshold[i])),
            y:sorted.map(i=>sub.r2_test[i]),
            mode:'lines+markers',name:t.replace(/_/g,' '),
            line:{{color:PAL[i%PAL.length],width:2}},
            marker:{{size:6}}}};
  }}),Object.assign(L('PRS C+T — R² vs p-value threshold',
                      'p-value threshold','R² (test)'),
    {{height:300}}),CFG);
}})();

// LASSO path
(function(){{
  if(!LASSO)return;
  const traits=uniq(LASSO.trait);
  Plotly.newPlot('fig-lasso',traits.map((t,i)=>{{
    const sub=pick(LASSO,'trait',t);
    return{{x:sub.n_nonzero,y:sub.r2_cv,mode:'lines+markers',
            name:t.replace(/_/g,' '),
            line:{{color:PAL[i%PAL.length],width:2}},
            marker:{{size:4}}}};
  }}),Object.assign(L('LASSO regularisation path',
                      'Non-zero coefficients','R² (CV)'),
    {{height:300}}),CFG);
}})();

// Clustering: UMAP coloured by population
(function(){{
  if(!UMAP||!UMAP.UMAP1)return;
  const pops=uniq(UMAP.population||[]);
  const traces=pops.length>0
    ? pops.map((p,i)=>{{
        const idx=UMAP.population.reduce((a,v,j)=>{{if(v===p)a.push(j);return a;}},[]);
        return{{x:idx.map(j=>UMAP.UMAP1[j]),y:idx.map(j=>UMAP.UMAP2[j]),
                mode:'markers',name:p,type:'scatter',
                marker:{{color:PAL[i%PAL.length],size:4,opacity:.72,
                         line:{{width:.3,color:'white'}}}}}};
      }})
    : [{{x:UMAP.UMAP1,y:UMAP.UMAP2,mode:'markers',type:'scatter',
         marker:{{color:'#2563eb',size:4,opacity:.7}}}}];
  Plotly.newPlot('fig-clust-umap',traces,
    Object.assign(L('UMAP embedding','UMAP 1','UMAP 2'),{{height:380}}),CFG);
}})();

// Silhouette score vs k
(function(){{
  if(!SIL||!SIL.k)return;
  const cohorts=uniq(SIL.cohort||[SIL.k.map(()=>'all')].flat());
  const traces=cohorts.map((c,i)=>{{
    const idx=SIL.cohort
      ? SIL.cohort.reduce((a,v,j)=>{{if(v===c)a.push(j);return a;}},[])
      : SIL.k.map((_,j)=>j);
    const ks=idx.map(j=>SIL.k[j]);
    const ss=idx.map(j=>SIL.silhouette[j]);
    return{{x:ks,y:ss,mode:'lines+markers',name:c,
            line:{{color:PAL[i%PAL.length],width:2}},
            marker:{{size:7}}}};
  }});
  Plotly.newPlot('fig-clust-sil',traces,
    Object.assign(L('Silhouette score vs k','k','Mean silhouette'),{{height:300}}),CFG);
}})();
</script>
</body>
</html>"""


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def main():
    args = parse_args()
    out  = Path(args.out_dir)
    figs = out / "ml_figures"
    figs.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "font.size":         FS,
        "axes.facecolor":    "white",
        "figure.facecolor":  "white",
        "axes.grid":         False,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    })

    log.info("Loading results...")
    clf_df    = read(args.clf_results)
    roc_df    = read(args.roc_data)
    shap_df   = read(args.shap_values)
    pred_df   = read(args.pred_results)
    prs_df    = read(args.prs_ct_results)
    lasso_df  = read(args.lasso_path)
    umap_df   = read(args.clust_umap)
    sil_df    = read(args.clust_metrics)

    log.info(f"  clf={len(clf_df)}  roc={len(roc_df)}  shap={len(shap_df)}"
             f"  pred={len(pred_df)}  prs={len(prs_df)}  lasso={len(lasso_df)}")

    log.info("Generating static PNG figures...")
    png_auc_bar(clf_df, figs)
    png_roc(roc_df, clf_df, figs)
    png_shap(shap_df, figs)
    png_r2_bar(pred_df, figs)
    png_prs(prs_df, figs)
    png_lasso(lasso_df, figs)
    png_summary(clf_df, pred_df, figs)

    log.info("Building HTML report...")
    html = build_html(args, clf_df, roc_df, shap_df,
                      pred_df, prs_df, lasso_df,
                      umap_df, sil_df)
    (out / "ML_Report.html").write_text(html)
    log.info(f"  Written: ML_Report.html")

    summary = pd.concat([clf_df, pred_df], ignore_index=True)
    summary.to_csv(out / "ML_Report_summary.tsv", sep="\t", index=False)
    log.info("Complete.")


if __name__ == "__main__":
    main()
