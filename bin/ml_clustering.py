#!/usr/bin/env python3
"""
ml_clustering.py  —  Phase B-3: Unsupervised Learning
Methods : K-Means · UMAP · HDBSCAN · Agglomerative (Ward)
"""

import argparse, logging, warnings, os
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

# ── Design tokens (consistent across pipeline) ───────────────────
PALETTE = ["#2563eb","#0891b2","#7c3aed","#d97706","#16a34a",
           "#dc2626","#0d9488","#9333ea","#b45309","#15803d"]
FONT    = "IBM Plex Sans, sans-serif"

def pub_layout(title="", xlabel="", ylabel="", width=700, height=520):
    axis_style = dict(
        showgrid  = False, zeroline=False,
        linecolor = "#94a3b8", linewidth=1,
        ticks="outside", ticklen=4, tickcolor="#94a3b8",
        tickfont=dict(size=10),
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
        width=width, height=height,
    )

def _save(fig, stem, width=None, height=None):
    fig.write_html(f"{stem}.html")
    try:
        w = width  or fig.layout.width  or 700
        h = height or fig.layout.height or 520
        fig.write_image(f"{stem}.png", width=w, height=h, scale=2)
    except Exception:
        pass


# ── CLI ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_matrix",    required=True)
    p.add_argument("--eigenvec",          required=False)
    p.add_argument("--pop_file",          required=False)
    p.add_argument("--k_min",             type=int,   default=2)
    p.add_argument("--k_max",             type=int,   default=10)
    # FIX: these three args were passed by the Nextflow module but absent from argparse
    p.add_argument("--umap_n_neighbors",  type=int,   default=15)
    p.add_argument("--umap_min_dist",     type=float, default=0.1)
    p.add_argument("--hdbscan_min_size",  type=int,   default=20)
    p.add_argument("--seed",              type=int,   default=42)
    p.add_argument("--threads",           type=int,   default=4)
    p.add_argument("--out_dir",           default=".")
    return p.parse_args()


# ── Load PCA eigenvec ────────────────────────────────────────────
def load_pca(eigenvec_file):
    try:
        log.info(f"  Loading PCA: {eigenvec_file}")
        df = pd.read_csv(eigenvec_file, delim_whitespace=True, header=None)
        df.index = df.iloc[:, 1].astype(str)
        df = df.iloc[:, 2:]
        df.columns = [f"PC{i+1}" for i in range(df.shape[1])]
        return df
    except Exception as e:
        log.warning(f"  PCA load failed: {e}")
        return None


# ── Load population labels ───────────────────────────────────────
def load_pop(pop_file):
    try:
        df = pd.read_csv(pop_file, sep="\t")
        # Accept any of: SampleID, sample_id, IID, FID
        id_col  = next((c for c in ["SampleID","sample_id","IID","FID"] if c in df.columns), df.columns[0])
        pop_col = next((c for c in ["SuperPop","superpop","Population","pop","POP"] if c in df.columns), df.columns[1])
        df.index = df[id_col].astype(str)
        return df[pop_col].rename("population")
    except Exception as e:
        log.warning(f"  Population file load failed: {e}")
        return None


# ── Dimensionality reduction (PCA → 50 components max) ──────────
def reduce(X_vals, seed, n_components=50):
    from sklearn.decomposition import PCA
    n = min(n_components, X_vals.shape[1], X_vals.shape[0] - 1)
    if X_vals.shape[1] <= n:
        return X_vals
    log.info(f"  PCA reduction → {n} components")
    return PCA(n_components=n, random_state=seed).fit_transform(X_vals)


# ── K-Means ──────────────────────────────────────────────────────
def run_kmeans(X_red, index, k_min, k_max, seed):
    from sklearn.cluster import KMeans
    from sklearn.metrics  import silhouette_score, calinski_harabasz_score

    assign_rows, metric_rows, elbow_rows, sil_rows = [], [], [], []
    best_k, best_sil, best_labels = k_min, -1, None

    for k in range(k_min, k_max + 1):
        try:
            km     = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(X_red)
            inertia = km.inertia_
            sil     = silhouette_score(X_red, labels, sample_size=min(2000, len(labels)))
            ch      = calinski_harabasz_score(X_red, labels)
            log.info(f"  K-Means k={k}: sil={sil:.4f}  CH={ch:.1f}  inertia={inertia:.1f}")

            for sid, lbl in zip(index, labels):
                assign_rows.append({"sample_id": sid, "method": "kmeans",
                                    "k": k, "cluster": int(lbl)})
            metric_rows.append({"method": "kmeans", "k": k,
                                 "silhouette": round(sil, 5),
                                 "calinski_harabasz": round(ch, 2),
                                 "inertia": round(inertia, 2)})
            elbow_rows.append({"k": k, "inertia": round(inertia, 2)})

            if sil > best_sil:
                best_sil, best_k, best_labels = sil, k, labels
        except Exception as e:
            log.warning(f"  K-Means k={k} failed: {e}")

    # Per-sample silhouette at best k
    if best_labels is not None:
        from sklearn.metrics import silhouette_samples
        try:
            s_vals = silhouette_samples(X_red, best_labels)
            for sid, sv, cl in zip(index, s_vals, best_labels):
                sil_rows.append({"sample_id": sid, "best_k": best_k,
                                 "cluster": int(cl), "silhouette": round(float(sv), 5)})
        except Exception as e:
            log.warning(f"  Silhouette samples failed: {e}")

    log.info(f"  K-Means best k={best_k} (silhouette={best_sil:.4f})")
    return (pd.DataFrame(assign_rows), pd.DataFrame(metric_rows),
            pd.DataFrame(elbow_rows),  pd.DataFrame(sil_rows), best_k)


# ── UMAP ─────────────────────────────────────────────────────────
def run_umap(X_red, index, n_neighbors, min_dist, seed):
    try:
        import umap as umap_lib
        log.info(f"  UMAP (n_neighbors={n_neighbors}, min_dist={min_dist})")
        reducer = umap_lib.UMAP(n_components=2, n_neighbors=n_neighbors,
                                min_dist=min_dist, random_state=seed)
        emb = reducer.fit_transform(X_red)
        df  = pd.DataFrame({"sample_id": index,
                            "UMAP1": emb[:, 0], "UMAP2": emb[:, 1]})
        return df
    except ImportError:
        log.warning("  umap-learn not installed — skipping UMAP")
        return pd.DataFrame()
    except Exception as e:
        log.warning(f"  UMAP failed: {e}")
        return pd.DataFrame()


# ── HDBSCAN ──────────────────────────────────────────────────────
def run_hdbscan(X_red, index, min_cluster_size, seed):
    try:
        import hdbscan as hdbscan_lib
        log.info(f"  HDBSCAN (min_cluster_size={min_cluster_size})")
        clusterer = hdbscan_lib.HDBSCAN(min_cluster_size=min_cluster_size,
                                        core_dist_n_jobs=1)
        labels = clusterer.fit_predict(X_red)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise    = int((labels == -1).sum())
        log.info(f"  HDBSCAN: {n_clusters} clusters, {n_noise} noise points")
        rows = [{"sample_id": sid, "method": "hdbscan", "k": n_clusters,
                 "cluster": int(lbl)} for sid, lbl in zip(index, labels)]
        return pd.DataFrame(rows)
    except ImportError:
        log.warning("  hdbscan not installed — skipping HDBSCAN")
        return pd.DataFrame()
    except Exception as e:
        log.warning(f"  HDBSCAN failed: {e}")
        return pd.DataFrame()


# ── Agglomerative ────────────────────────────────────────────────
def run_agglomerative(X_red, index, k_list, seed):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics  import silhouette_score
    rows = []
    for k in k_list:
        try:
            agg    = AgglomerativeClustering(n_clusters=k, linkage="ward")
            labels = agg.fit_predict(X_red)
            sil    = silhouette_score(X_red, labels, sample_size=min(2000, len(labels)))
            log.info(f"  Agglomerative k={k}: sil={sil:.4f}")
            for sid, lbl in zip(index, labels):
                rows.append({"sample_id": sid, "method": "agglomerative",
                             "k": k, "cluster": int(lbl)})
        except Exception as e:
            log.warning(f"  Agglomerative k={k} failed: {e}")
    return pd.DataFrame(rows)


# ── Cluster × population overlap ─────────────────────────────────
def cluster_pop_overlap(assign_df, pop_series, method="kmeans"):
    try:
        sub = assign_df[assign_df["method"] == method].copy()
        if sub.empty or pop_series is None:
            return pd.DataFrame()
        # use best k (highest k present, or single k)
        best_k = sub["k"].max()
        sub = sub[sub["k"] == best_k].set_index("sample_id")
        common = sub.index.intersection(pop_series.index)
        if common.empty:
            return pd.DataFrame()
        merged = pd.DataFrame({"cluster": sub.loc[common, "cluster"],
                               "population": pop_series.loc[common]})
        ct = pd.crosstab(merged["cluster"], merged["population"]).reset_index()
        ct.insert(0, "method", method)
        ct.insert(1, "k", best_k)
        return ct
    except Exception as e:
        log.warning(f"  Pop overlap failed: {e}")
        return pd.DataFrame()


# ── Figures ──────────────────────────────────────────────────────
def fig_elbow(elbow_df, cohort, out_dir):
    import plotly.graph_objects as go
    if elbow_df.empty: return
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=elbow_df["k"], y=elbow_df["inertia"],
        mode="lines+markers", name="Inertia",
        line=dict(color=PALETTE[0], width=2.2),
        marker=dict(size=7, color=PALETTE[0]),
    ))
    fig.update_layout(**pub_layout(
        f"K-Means Elbow — {cohort}", "Number of Clusters (k)", "Inertia", height=420))
    _save(fig, out_dir / f"clustering_figures/{cohort}_elbow")


def fig_silhouette(metric_df, cohort, out_dir):
    import plotly.graph_objects as go
    if metric_df.empty: return
    km = metric_df[metric_df["method"] == "kmeans"]
    if km.empty: return
    best_k = km.loc[km["silhouette"].idxmax(), "k"]
    colors = [PALETTE[0] if k == best_k else "#cbd5e1" for k in km["k"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=km["k"], y=km["silhouette"],
        marker=dict(color=colors, opacity=0.9, line=dict(width=0.5, color="white")),
        width=0.6, name="Silhouette score",
    ))
    layout = pub_layout(
        f"Silhouette Score vs k — {cohort}", "k", "Mean Silhouette Score", height=420)
    layout["annotations"] = [dict(
        x=best_k, y=km.loc[km["k"]==best_k,"silhouette"].values[0],
        xref="x", yref="y", text=f"<b>Best k={best_k}</b>",
        showarrow=True, arrowhead=2, arrowcolor="#2563eb",
        font=dict(size=10, color="#0d2147"), ax=0, ay=-30,
    )]
    fig.update_layout(**layout)
    _save(fig, out_dir / f"clustering_figures/{cohort}_silhouette")


def fig_umap(umap_df, assign_df, pop_series, cohort, best_k, out_dir):
    import plotly.graph_objects as go
    if umap_df.empty: return
    umap_df = umap_df.set_index("sample_id")
    fig = go.Figure()

    # Colour by population if available, else by K-Means cluster
    if pop_series is not None:
        common = umap_df.index.intersection(pop_series.index)
        pops   = pop_series.loc[common].unique()
        for i, pop in enumerate(sorted(pops)):
            idx = pop_series[pop_series == pop].index.intersection(common)
            fig.add_trace(go.Scatter(
                x=umap_df.loc[idx, "UMAP1"], y=umap_df.loc[idx, "UMAP2"],
                mode="markers", name=str(pop),
                marker=dict(color=PALETTE[i % len(PALETTE)], size=4,
                            opacity=0.70, line=dict(width=0.2, color="white")),
            ))
    elif not assign_df.empty:
        km_best = assign_df[(assign_df["method"]=="kmeans") & (assign_df["k"]==best_k)]
        km_best = km_best.set_index("sample_id")
        common  = umap_df.index.intersection(km_best.index)
        for cl in sorted(km_best["cluster"].unique()):
            idx = km_best[km_best["cluster"]==cl].index.intersection(common)
            fig.add_trace(go.Scatter(
                x=umap_df.loc[idx,"UMAP1"], y=umap_df.loc[idx,"UMAP2"],
                mode="markers", name=f"Cluster {cl}",
                marker=dict(color=PALETTE[cl % len(PALETTE)], size=4,
                            opacity=0.70, line=dict(width=0.2, color="white")),
            ))
    else:
        fig.add_trace(go.Scatter(
            x=umap_df["UMAP1"], y=umap_df["UMAP2"], mode="markers",
            marker=dict(color=PALETTE[0], size=4, opacity=0.65)))

    fig.update_layout(**pub_layout(
        f"UMAP Embedding — {cohort}", "UMAP 1", "UMAP 2"))
    _save(fig, out_dir / f"clustering_figures/{cohort}_umap")


def fig_pop_overlap(overlap_df, cohort, out_dir):
    import plotly.graph_objects as go
    if overlap_df.empty: return
    pop_cols = [c for c in overlap_df.columns
                if c not in ("method","k","cluster")]
    if not pop_cols: return
    mat = overlap_df[pop_cols].values.astype(float)
    # Normalise rows → proportion
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    mat_pct = np.round(mat / row_sums * 100, 1)
    fig = go.Figure(go.Heatmap(
        z=mat_pct,
        x=pop_cols,
        y=[f"Cluster {c}" for c in overlap_df["cluster"]],
        colorscale=[[0,"#eff6ff"],[0.5,"#3b82f6"],[1,"#1e3a8a"]],
        text=mat_pct, texttemplate="%{text}%",
        textfont=dict(size=10), showscale=True,
        colorbar=dict(title=dict(text="% of cluster", font=dict(size=10)),
                      thickness=14, len=0.7),
    ))
    layout = pub_layout(
        f"Cluster × Population Overlap — {cohort}",
        "Superpopulation", "Cluster", height=350 + len(overlap_df)*28)
    layout["xaxis"]["showgrid"] = False
    layout["yaxis"]["showgrid"] = False
    layout["xaxis"]["linecolor"] = "rgba(0,0,0,0)"
    layout["yaxis"]["linecolor"] = "rgba(0,0,0,0)"
    layout["margin"]["l"] = 100
    fig.update_layout(**layout)
    _save(fig, out_dir / f"clustering_figures/{cohort}_pop_overlap")


# ── Safe write — always produces file ────────────────────────────
def safe_write(df, path):
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame()
    df.to_csv(path, sep="\t", index=False)
    log.info(f"  Wrote {Path(path).name} ({len(df)} rows)")


# ── Main ─────────────────────────────────────────────────────────
def main():
    args = parse_args()
    out  = Path(args.out_dir)
    (out / "clustering_figures").mkdir(parents=True, exist_ok=True)

    log.info(f"Loading features: {args.feature_matrix}")
    # Feature matrix may be gzipped or plain TSV
    compression = "gzip" if str(args.feature_matrix).endswith(".gz") else None
    X = pd.read_csv(args.feature_matrix, sep="\t", index_col=0,
                    compression=compression)
    X.index = X.index.astype(str)
    log.info(f"  Feature matrix: {X.shape}")

    # Optional PCA eigenvec merge
    if args.eigenvec and Path(args.eigenvec).exists():
        pca = load_pca(args.eigenvec)
        if pca is not None:
            common = X.index.intersection(pca.index)
            X      = X.loc[common]
            X      = pd.concat([X, pca.loc[common]], axis=1)
            log.info(f"  After PCA merge: {X.shape}")

    # Population labels (optional)
    pop_series = None
    if args.pop_file and Path(args.pop_file).exists():
        pop_series = load_pop(args.pop_file)

    # Derive cohort name from feature matrix filename
    cohort = Path(args.feature_matrix).name.split("_features")[0]

    # Dimensionality reduction before clustering
    X_red = reduce(X.values, args.seed)

    # ── K-Means ───────────────────────────────────────────────────
    log.info("Running K-Means sweep...")
    km_assign, km_metrics, elbow_df, sil_df, best_k = run_kmeans(
        X_red, X.index.tolist(), args.k_min, args.k_max, args.seed)

    # ── UMAP ─────────────────────────────────────────────────────
    log.info("Running UMAP...")
    umap_df = run_umap(X_red, X.index.tolist(),
                       args.umap_n_neighbors, args.umap_min_dist, args.seed)

    # ── HDBSCAN ──────────────────────────────────────────────────
    log.info("Running HDBSCAN...")
    hdb_assign = run_hdbscan(X_red, X.index.tolist(),
                             args.hdbscan_min_size, args.seed)

    # ── Agglomerative (subset of k values to keep runtime sane) ──
    log.info("Running Agglomerative clustering...")
    k_list = list(range(args.k_min, min(args.k_max + 1, 8)))
    agg_assign = run_agglomerative(X_red, X.index.tolist(), k_list, args.seed)

    # Combine all assignments
    all_assign_frames = [f for f in [km_assign, hdb_assign, agg_assign]
                         if isinstance(f, pd.DataFrame) and not f.empty]
    assign_df = pd.concat(all_assign_frames, ignore_index=True) \
                if all_assign_frames else pd.DataFrame(
                    columns=["sample_id","method","k","cluster"])

    # Population overlap (K-Means, best k)
    overlap_df = cluster_pop_overlap(assign_df, pop_series, method="kmeans")

    # ── Figures ───────────────────────────────────────────────────
    fig_elbow(elbow_df, cohort, out)
    fig_silhouette(km_metrics, cohort, out)
    fig_umap(umap_df, assign_df, pop_series, cohort, best_k, out)
    fig_pop_overlap(overlap_df, cohort, out)

    # ── Write outputs — always (FIX: Nextflow globs always satisfied) ──
    safe_write(assign_df,  out / f"{cohort}_cluster_assignments.tsv")
    safe_write(km_metrics, out / f"{cohort}_cluster_metrics.tsv")
    safe_write(umap_df,    out / f"{cohort}_umap_coords.tsv")
    safe_write(elbow_df,   out / f"{cohort}_elbow_data.tsv")
    safe_write(sil_df,     out / f"{cohort}_silhouette_data.tsv")
    safe_write(overlap_df, out / f"{cohort}_cluster_pop_overlap.tsv")

    log.info("Clustering complete.")


if __name__ == "__main__":
    main()
