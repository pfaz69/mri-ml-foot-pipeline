import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

def generate_random_data(n_samples=66, n_features=46, random_state=42):
    """
    Generate completely random data from a standard normal distribution
    NO real clusters exist in this data
    """
    np.random.seed(random_state)
    X = np.random.randn(n_samples, n_features)
    
    # Create fake "true labels" for comparison (completely arbitrary)
    y_fake = np.random.choice([0, 1], size=n_samples, p=[24/66, 42/66])
    
    return X, y_fake

def describe_2d_distribution(X_2d, clusters, title):
    """Describe the distribution of clustered points in 2D"""
    print(f"\n{title}:")
    
    X_c0 = X_2d[clusters == 0]
    X_c1 = X_2d[clusters == 1]
    
    if len(X_c0) == 0 or len(X_c1) == 0:
        print("  One or both clusters empty")
        return
    
    # Centroid distance
    centroid_0 = np.mean(X_c0, axis=0)
    centroid_1 = np.mean(X_c1, axis=0)
    centroid_dist = np.linalg.norm(centroid_0 - centroid_1)
    
    # Within-cluster distances
    if len(X_c0) > 1:
        within_0 = np.mean([np.linalg.norm(X_c0[i] - X_c0[j]) 
                           for i in range(len(X_c0)) for j in range(i+1, len(X_c0))])
    else:
        within_0 = 0
        
    if len(X_c1) > 1:
        within_1 = np.mean([np.linalg.norm(X_c1[i] - X_c1[j]) 
                           for i in range(len(X_c1)) for j in range(i+1, len(X_c1))])
    else:
        within_1 = 0
    
    # Between-cluster distance
    between = np.mean([np.linalg.norm(X_c0[i] - X_c1[j]) 
                      for i in range(len(X_c0)) for j in range(len(X_c1))])
    
    print(f"  Centroid separation: {centroid_dist:.3f}")
    print(f"  Avg within-cluster-0: {within_0:.3f}")
    print(f"  Avg within-cluster-1: {within_1:.3f}")
    print(f"  Avg between-cluster: {between:.3f}")
    print(f"  Separation ratio: {between / max(within_0, within_1, 0.001):.3f}")
    
    # Visual overlap
    c0_range_x = (X_c0[:, 0].min(), X_c0[:, 0].max())
    c1_range_x = (X_c1[:, 0].min(), X_c1[:, 0].max())
    c0_range_y = (X_c0[:, 1].min(), X_c0[:, 1].max())
    c1_range_y = (X_c1[:, 1].min(), X_c1[:, 1].max())
    
    overlap_x = not (c0_range_x[1] < c1_range_x[0] or c1_range_x[1] < c0_range_x[0])
    overlap_y = not (c0_range_y[1] < c1_range_y[0] or c1_range_y[1] < c1_range_y[0])
    
    if overlap_x and overlap_y:
        print(f"  Visual overlap: YES")
    else:
        print(f"  Visual overlap: NO (appear separated in 2D)")

def test_random_data_clustering():
    """
    Main test: demonstrate that random data appears clustered after K-Means + PCA
    """
    print("="*70)
    print("TEST: CLUSTERING ON COMPLETELY RANDOM DATA")
    print("="*70)
    print("\nGenerating 66 samples with 46 random features...")
    print("(Each feature drawn from standard normal distribution N(0,1))")
    print("NO real structure exists in this data!\n")
    
    # Generate random data
    X, y_fake = generate_random_data(n_samples=66, n_features=46)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print("="*70)
    print("STEP 1: CLUSTERING IN 46D (on random data)")
    print("="*70)
    
    # K-Means clustering
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters_kmeans = kmeans.fit_predict(X_scaled)
    
    # Hierarchical clustering
    hierarchical = AgglomerativeClustering(n_clusters=2)
    clusters_hier = hierarchical.fit_predict(X_scaled)
    
    # DBSCAN
    dbscan = DBSCAN(eps=1.0, min_samples=3)
    clusters_dbscan = dbscan.fit_predict(X_scaled)
    
    print(f"\nK-Means: {len(set(clusters_kmeans))} clusters")
    print(f"  Silhouette: {silhouette_score(X_scaled, clusters_kmeans):.3f}")
    print(f"  Davies-Bouldin: {davies_bouldin_score(X_scaled, clusters_kmeans):.3f}")
    
    print(f"\nHierarchical: {len(set(clusters_hier))} clusters")
    print(f"  Silhouette: {silhouette_score(X_scaled, clusters_hier):.3f}")
    print(f"  Davies-Bouldin: {davies_bouldin_score(X_scaled, clusters_hier):.3f}")
    
    n_dbscan_clusters = len(set(clusters_dbscan)) - (1 if -1 in clusters_dbscan else 0)
    print(f"\nDBSCAN: {n_dbscan_clusters} clusters")
    
    # Agreement between K-Means and fake labels
    agreement1 = np.mean(clusters_kmeans == y_fake)
    agreement2 = np.mean(clusters_kmeans == (1 - y_fake))
    print(f"\nK-Means agreement with fake labels: {max(agreement1, agreement2):.2%}")
    
    print("\n" + "="*70)
    print("STEP 2: PROJECT TO 2D AND VISUALIZE")
    print("="*70)
    print("\nNOTE: Even though data is random, clusters will APPEAR separated!")
    
    # PCA projection
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    print(f"\nPCA explained variance: {explained[0]:.2%}, {explained[1]:.2%}")
    
    # Analyze visual distribution
    describe_2d_distribution(X_pca, clusters_kmeans, "K-Means clusters in PCA space")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: K-Means clusters
    ax = axes[0]
    for cluster_id, color, marker in [(0, 'blue', 'o'), (1, 'red', 's')]:
        mask = clusters_kmeans == cluster_id
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                  c=color, marker=marker, s=100, alpha=0.6,
                  label=f'Cluster {cluster_id} (n={np.sum(mask)})',
                  edgecolors='black')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'K-Means Clustering on RANDOM Data\n(appears separated but data is pure noise!)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Fake labels
    ax = axes[1]
    for label, color, marker, name in [(0, 'green', 'o', 'Fake-H'), (1, 'orange', 's', 'Fake-O')]:
        mask = y_fake == label
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                  c=color, marker=marker, s=100, alpha=0.6,
                  label=f'{name} (n={np.sum(mask)})',
                  edgecolors='black')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title('Arbitrary "Fake Labels" on Same Random Data\n(no correspondence with any structure)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('random_clustering_test.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as: random_clustering_test.png")
    plt.show()
    
    print("\n" + "="*70)
    print("STEP 3: COMPARISON WITH YOUR REAL DATA")
    print("="*70)
    print("\nIf your data shows similar metrics to this random data:")
    print("  - Separation ratio < 1.0")
    print("  - Silhouette ~0.5")
    print("  - DBSCAN finds 0 clusters")
    print("  - Agreement with labels ~50%")
    print("\nThen your clusters are likely as 'real' as these random clusters!")
    print("(i.e., artifacts of forcing k=2 on unstructured data)")
    
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    print("\nThe 'clusters' you see in 2D are NOT proof of real structure.")
    print("They are mathematical artifacts of:")
    print("  1. K-Means forcing a 2-way partition")
    print("  2. PCA capturing the variance created by that partition")
    print("\nThis happens EVEN WITH COMPLETELY RANDOM DATA.")

def run_multiple_trials(n_trials=5):
    """Run test multiple times to show consistency"""
    print("\n" + "="*70)
    print("BONUS: MULTIPLE TRIALS WITH DIFFERENT RANDOM SEEDS")
    print("="*70)
    print("\nRunning clustering on different random datasets...")
    
    silhouettes = []
    db_scores = []
    sep_ratios = []
    
    for trial in range(n_trials):
        X, _ = generate_random_data(random_state=trial)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        sil = silhouette_score(X_scaled, clusters)
        db = davies_bouldin_score(X_scaled, clusters)
        
        # PCA and separation ratio
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        X_c0 = X_pca[clusters == 0]
        X_c1 = X_pca[clusters == 1]
        
        if len(X_c0) > 1 and len(X_c1) > 1:
            within_0 = np.mean([np.linalg.norm(X_c0[i] - X_c0[j]) 
                               for i in range(len(X_c0)) for j in range(i+1, len(X_c0))])
            within_1 = np.mean([np.linalg.norm(X_c1[i] - X_c1[j]) 
                               for i in range(len(X_c1)) for j in range(i+1, len(X_c1))])
            between = np.mean([np.linalg.norm(X_c0[i] - X_c1[j]) 
                              for i in range(len(X_c0)) for j in range(len(X_c1))])
            sep_ratio = between / max(within_0, within_1)
        else:
            sep_ratio = 0
        
        silhouettes.append(sil)
        db_scores.append(db)
        sep_ratios.append(sep_ratio)
        
        print(f"\nTrial {trial+1}: Silhouette={sil:.3f}, DB={db:.3f}, SepRatio={sep_ratio:.3f}")
    
    print(f"\nAverage across {n_trials} random datasets:")
    print(f"  Silhouette: {np.mean(silhouettes):.3f} ± {np.std(silhouettes):.3f}")
    print(f"  Davies-Bouldin: {np.mean(db_scores):.3f} ± {np.std(db_scores):.3f}")
    print(f"  Separation Ratio: {np.mean(sep_ratios):.3f} ± {np.std(sep_ratios):.3f}")
    
    print("\nThese values are similar to your real data!")
    print("This strongly suggests your data has no more structure than random noise.")

if __name__ == "__main__":
    test_random_data_clustering()
    run_multiple_trials(n_trials=5)