import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, MDS
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

class NIfTIDataset:
    """Class to store and manage NIfTI data"""
    def __init__(self):
        self.subjects = []
        
    def add_subject(self, subject_id, label, file_name, data):
        subject = {
            'id': subject_id,
            'label': label,
            'file_name': file_name,
            'data': data,
            'shape': data.shape
        }
        self.subjects.append(subject)
        
    def print_summary(self):
        labels = [s['label'] for s in self.subjects]
        print("\n" + "="*70)
        print("DATASET SUMMARY")
        print("="*70)
        print(f"Total files: {len(self.subjects)}")
        print(f"Healthy (H): {labels.count('H')}")
        print(f"Osteoporosis (O): {labels.count('O')}")

def load_data_from_directory(base_dir='Data'):
    """Scan and load all NIfTI files"""
    dataset = NIfTIDataset()
    
    for condition in ['Healthy', 'Osteoporosis']:
        condition_path = os.path.join(base_dir, condition)
        if not os.path.exists(condition_path):
            continue
        
        label = 'H' if condition == 'Healthy' else 'O'
        subject_folders = sorted([d for d in os.listdir(condition_path) 
                                 if os.path.isdir(os.path.join(condition_path, d))])
        
        for subject_folder in subject_folders:
            subject_id = f"{label}_{subject_folder}"
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            
            if not os.path.exists(dwi_path):
                continue
            
            nii_files = [f for f in os.listdir(dwi_path) 
                        if f.endswith('.nii') or f.endswith('.nii.gz')]
            
            for nii_file in nii_files:
                file_path = os.path.join(dwi_path, nii_file)
                try:
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    dataset.add_subject(subject_id, label, nii_file, data)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    
    return dataset

def extract_features(data):
    """Extract features from 4D NIfTI data"""
    features = []
    
    if data.ndim == 4:
        features.extend([
            np.mean(data), np.std(data), np.median(data),
            np.max(data), np.min(data),
            np.percentile(data, 25), np.percentile(data, 75),
            np.percentile(data, 10), np.percentile(data, 90)
        ])
        
        if data.shape[0] == 1:
            avg_volume = np.mean(data[0, :, :, :], axis=-1)
        else:
            avg_volume = np.mean(data, axis=-1)
        
        features.extend([
            np.mean(avg_volume), np.std(avg_volume),
            np.median(avg_volume), np.max(avg_volume), np.min(avg_volume)
        ])
        
        n_timepoints = data.shape[-1]
        time_indices = np.linspace(0, n_timepoints-1, min(10, n_timepoints), dtype=int)
        
        for t_idx in time_indices:
            if data.shape[0] == 1:
                volume = data[0, :, :, t_idx]
            else:
                volume = data[:, :, :, t_idx]
            
            features.extend([np.mean(volume), np.std(volume), np.max(volume)])
        
        if len(time_indices) < 10:
            features.extend([0, 0, 0] * (10 - len(time_indices)))
        
        features.extend([data.shape[0], data.shape[-1]])
    
    return np.array(features)

def prepare_data(dataset):
    """Prepare features and labels"""
    X = []
    y = []
    labels_str = []
    
    for subject in dataset.subjects:
        features = extract_features(subject['data'])
        X.append(features)
        y.append(1 if subject['label'] == 'O' else 0)
        labels_str.append(subject['label'])
    
    return np.array(X), np.array(y), labels_str

def describe_2d_distribution(X_2d, y, method_name):
    """Describe the visual distribution of points"""
    print(f"\n{method_name} - Visual Distribution Analysis:")
    
    # Calculate distances within and between classes
    X_h = X_2d[y == 0]
    X_o = X_2d[y == 1]
    
    # Centroid distance
    centroid_h = np.mean(X_h, axis=0)
    centroid_o = np.mean(X_o, axis=0)
    centroid_dist = np.linalg.norm(centroid_h - centroid_o)
    
    # Average within-class distances
    if len(X_h) > 1:
        within_h = np.mean([np.linalg.norm(X_h[i] - X_h[j]) 
                           for i in range(len(X_h)) for j in range(i+1, len(X_h))])
    else:
        within_h = 0
        
    if len(X_o) > 1:
        within_o = np.mean([np.linalg.norm(X_o[i] - X_o[j]) 
                           for i in range(len(X_o)) for j in range(i+1, len(X_o))])
    else:
        within_o = 0
    
    # Between-class distances
    between = np.mean([np.linalg.norm(X_h[i] - X_o[j]) 
                      for i in range(len(X_h)) for j in range(len(X_o))])
    
    print(f"  Centroid separation: {centroid_dist:.3f}")
    print(f"  Avg within-H distance: {within_h:.3f}")
    print(f"  Avg within-O distance: {within_o:.3f}")
    print(f"  Avg between-class distance: {between:.3f}")
    print(f"  Separation ratio (between/within): {between / max(within_h, within_o, 0.001):.3f}")
    
    # Overlap analysis
    # For each H point, find nearest O point
    min_ho_dist = np.min([np.linalg.norm(h - o) for h in X_h for o in X_o])
    print(f"  Minimum H-O distance: {min_ho_dist:.3f}")
    
    # Check if classes overlap in 2D space
    h_range_x = (X_h[:, 0].min(), X_h[:, 0].max())
    o_range_x = (X_o[:, 0].min(), X_o[:, 0].max())
    h_range_y = (X_h[:, 1].min(), X_h[:, 1].max())
    o_range_y = (X_o[:, 1].min(), X_o[:, 1].max())
    
    overlap_x = not (h_range_x[1] < o_range_x[0] or o_range_x[1] < h_range_x[0])
    overlap_y = not (h_range_y[1] < o_range_y[0] or o_range_y[1] < h_range_y[0])
    
    if overlap_x and overlap_y:
        print(f"  Visual overlap: YES (classes overlap in 2D projection)")
    else:
        print(f"  Visual overlap: NO (classes are spatially separated)")

def visualize_2d_projections(X_scaled, y, labels_str, method='PCA'):
    """Visualize data in 2D using different methods"""
    
    if method == 'PCA':
        reducer = PCA(n_components=2)
        X_2d = reducer.fit_transform(X_scaled)
        explained = reducer.explained_variance_ratio_
        title = f'PCA (explained variance: {explained[0]:.2%}, {explained[1]:.2%})'
    elif method == 'tSNE':
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_scaled)-1))
        X_2d = reducer.fit_transform(X_scaled)
        title = 't-SNE'
    elif method == 'MDS':
        reducer = MDS(n_components=2, random_state=42)
        X_2d = reducer.fit_transform(X_scaled)
        title = 'MDS (Multidimensional Scaling)'
    
    # Describe distribution numerically
    describe_2d_distribution(X_2d, y, method)
    
    plt.figure(figsize=(10, 8))
    
    # Plot with true labels
    for label_val, label_str, color, marker in [(0, 'H', 'blue', 'o'), (1, 'O', 'red', 's')]:
        mask = y == label_val
        plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                   c=color, marker=marker, s=100, alpha=0.6,
                   label=f'{label_str} (n={np.sum(mask)})', edgecolors='black')
    
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    filename = f'plot_{method.lower()}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"  Plot saved as: {filename}")
    
    plt.show()
    
    return X_2d

def perform_clustering_analysis(X_scaled, y, n_clusters=2):
    """Perform various clustering algorithms"""
    print("\n" + "="*70)
    print("CLUSTERING ANALYSIS (unsupervised)")
    print("="*70)
    
    results = {}
    
    # KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters_kmeans = kmeans.fit_predict(X_scaled)
    
    # Hierarchical Clustering
    hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
    clusters_hier = hierarchical.fit_predict(X_scaled)
    
    # DBSCAN (density-based)
    dbscan = DBSCAN(eps=1.0, min_samples=3)
    clusters_dbscan = dbscan.fit_predict(X_scaled)
    
    # Evaluate clustering quality
    for name, clusters in [('KMeans', clusters_kmeans), 
                           ('Hierarchical', clusters_hier),
                           ('DBSCAN', clusters_dbscan)]:
        
        print(f"\n{name} Clustering:")
        
        # Number of clusters found
        n_clusters_found = len(set(clusters)) - (1 if -1 in clusters else 0)
        print(f"  Clusters found: {n_clusters_found}")
        
        if n_clusters_found > 1:
            # Silhouette score (higher is better, range [-1, 1])
            try:
                silhouette = silhouette_score(X_scaled, clusters)
                print(f"  Silhouette score: {silhouette:.3f}")
            except:
                print(f"  Silhouette score: N/A")
            
            # Davies-Bouldin score (lower is better, range [0, inf])
            try:
                db_score = davies_bouldin_score(X_scaled, clusters)
                print(f"  Davies-Bouldin score: {db_score:.3f}")
            except:
                print(f"  Davies-Bouldin score: N/A")
        
        # Compare with true labels
        if n_clusters_found == 2:
            # Calculate agreement with true labels (both possible mappings)
            agreement1 = np.mean(clusters == y)
            agreement2 = np.mean(clusters == (1 - y))
            best_agreement = max(agreement1, agreement2)
            print(f"  Agreement with true labels: {best_agreement:.2%}")
        
        results[name] = clusters
    
    return results

def visualize_clusters(X_2d, clusters_dict, y):
    """Visualize clustering results"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # True labels
    ax = axes[0, 0]
    for label_val, color, marker, name in [(0, 'blue', 'o', 'H'), (1, 'red', 's', 'O')]:
        mask = y == label_val
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=color, marker=marker, 
                  s=100, alpha=0.6, label=name, edgecolors='black')
    ax.set_title('True Labels')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Clustering results
    for idx, (name, clusters) in enumerate(clusters_dict.items()):
        ax = axes.flat[idx + 1]
        unique_clusters = np.unique(clusters)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_clusters)))
        
        for cluster_id, color in zip(unique_clusters, colors):
            mask = clusters == cluster_id
            label = f'Cluster {cluster_id}' if cluster_id >= 0 else 'Noise'
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=[color], 
                      s=100, alpha=0.6, label=label, edgecolors='black')
        
        ax.set_title(f'{name} Clustering')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_dendrogram(X_scaled, labels_str):
    """Plot hierarchical clustering dendrogram"""
    print("\n" + "="*70)
    print("HIERARCHICAL CLUSTERING DENDROGRAM")
    print("="*70)
    
    linkage_matrix = linkage(X_scaled, method='ward')
    
    plt.figure(figsize=(12, 6))
    dendrogram(linkage_matrix, labels=labels_str, leaf_font_size=8)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample')
    plt.ylabel('Distance')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()

def analyze_separability(X_scaled, y):
    """Analyze class separability"""
    print("\n" + "="*70)
    print("CLASS SEPARABILITY ANALYSIS")
    print("="*70)
    
    # Calculate class centroids
    X_h = X_scaled[y == 0]
    X_o = X_scaled[y == 1]
    
    centroid_h = np.mean(X_h, axis=0)
    centroid_o = np.mean(X_o, axis=0)
    
    # Distance between centroids
    centroid_distance = np.linalg.norm(centroid_h - centroid_o)
    print(f"\nDistance between class centroids: {centroid_distance:.3f}")
    
    # Within-class variance
    var_h = np.mean(np.var(X_h, axis=0))
    var_o = np.mean(np.var(X_o, axis=0))
    print(f"Mean within-class variance (H): {var_h:.3f}")
    print(f"Mean within-class variance (O): {var_o:.3f}")
    
    # Fisher's discriminant ratio (higher is better)
    fisher_ratio = centroid_distance**2 / (var_h + var_o)
    print(f"Fisher's discriminant ratio: {fisher_ratio:.3f}")
    
    # Overlap analysis using PCA
    pca = PCA(n_components=1)
    X_1d = pca.fit_transform(X_scaled)
    
    X_1d_h = X_1d[y == 0]
    X_1d_o = X_1d[y == 1]
    
    plt.figure(figsize=(12, 4))
    plt.hist(X_1d_h, bins=20, alpha=0.5, label='Healthy', color='blue')
    plt.hist(X_1d_o, bins=20, alpha=0.5, label='Osteoporosis', color='red')
    plt.xlabel('First Principal Component')
    plt.ylabel('Frequency')
    plt.title('Distribution along first PC (overlap indicates difficulty of separation)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main():
    """Main execution"""
    print("="*70)
    print("UNSUPERVISED CLUSTERING AND TOPOLOGY ANALYSIS")
    print("="*70)
    
    # Load data
    dataset = load_data_from_directory('Data')
    dataset.print_summary()
    
    # Prepare features
    X, y, labels_str = prepare_data(dataset)
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"\nFeature matrix: {X_scaled.shape}")
    
    # 1. Visualize in 2D using different methods
    print("\n" + "="*70)
    print("2D PROJECTIONS")
    print("="*70)
    
    X_pca = visualize_2d_projections(X_scaled, y, labels_str, method='PCA')
    visualize_2d_projections(X_scaled, y, labels_str, method='tSNE')
    visualize_2d_projections(X_scaled, y, labels_str, method='MDS')
    
    # 2. Perform clustering
    clusters_dict = perform_clustering_analysis(X_scaled, y, n_clusters=2)
    
    # 3. Visualize clusters
    visualize_clusters(X_pca, clusters_dict, y)
    
    # 4. Dendrogram
    if len(X_scaled) <= 100:  # Only for small datasets
        plot_dendrogram(X_scaled, labels_str)
    
    # 5. Analyze separability
    analyze_separability(X_scaled, y)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)
    print("\nInterpretation:")
    print("- High Silhouette score (>0.5): Clear clusters exist")
    print("- Low Davies-Bouldin score (<1): Well-separated clusters")
    print("- High Fisher ratio (>1): Classes are separable")
    print("- Histogram overlap: Shows difficulty of separation")

if __name__ == "__main__":
    main()