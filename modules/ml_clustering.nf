// ================================================================
// modules/ml_clustering.nf  —  Phase B-3: Clustering
// Methods: K-Means · UMAP · HDBSCAN · Agglomerative (Ward)
// ================================================================

process ML_CLUSTERING {
    tag "clustering"
    label 'medium'
    publishDir "${params.out_dir}/ml/clustering", mode: 'copy', overwrite: true

    input:
    path feature_matrix
    path eigenvec
    path pop_file

    output:
    path "*_cluster_assignments.tsv", emit: results
    path "*_cluster_metrics.tsv",     emit: metrics
    path "*_umap_coords.tsv",         emit: umap_coords
    path "*_elbow_data.tsv",          emit: elbow_data
    path "*_silhouette_data.tsv",     emit: silhouette_data
    path "*_cluster_pop_overlap.tsv", emit: pop_overlap
    path "clustering_figures/",       emit: figures
    path "clustering_log.txt",        emit: log

    script:
    def k_min     = params.clust_k_range.split(",")[0].toInteger()
    def k_max     = params.clust_k_range.split(",")[1].toInteger()
    def umap_nn   = params.clust_umap_n_neighbors  ?: 15
    def umap_dist = params.clust_umap_min_dist      ?: 0.1
    def hdb_min   = params.clust_hdbscan_min_size   ?: 20
    def seed      = params.clust_seed               ?: 42
    """
    mkdir -p clustering_figures

    python3 ${projectDir}/bin/ml_clustering.py \\
        --feature_matrix    ${feature_matrix} \\
        --eigenvec          ${eigenvec} \\
        --pop_file          ${pop_file} \\
        --k_min             ${k_min} \\
        --k_max             ${k_max} \\
        --umap_n_neighbors  ${umap_nn} \\
        --umap_min_dist     ${umap_dist} \\
        --hdbscan_min_size  ${hdb_min} \\
        --seed              ${seed} \\
        --threads           ${task.cpus} \\
        --out_dir           . \\
        2>&1 | tee clustering_log.txt
    """
}
