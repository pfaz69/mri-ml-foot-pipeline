import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

class NIfTIDataset:
    """Class to store and manage NIfTI data"""
    def __init__(self):
        self.subjects = []
        self.subject_data = {}  # Store both T1 and T2 for each subject
        
    def add_subject(self, subject_id, label, file_name, data):
        subject = {
            'id': subject_id,
            'label': label,
            'file_name': file_name,
            'data': data,
            'shape': data.shape
        }
        self.subjects.append(subject)
        
        # Also store in dictionary for easy pairing
        if subject_id not in self.subject_data:
            self.subject_data[subject_id] = {'label': label, 't1': None, 't2': None}
        
        if 'fse_t1' in file_name.lower():
            self.subject_data[subject_id]['t1'] = data
        elif 'fse_t2' in file_name.lower():
            self.subject_data[subject_id]['t2'] = data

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

def extract_grid_square(image_2d, grid_row=2, grid_col=1, grid_size=4):
    """
    Extract a 128x128 square from a 512x512 image using a 4x4 grid
    
    Args:
        image_2d: 2D image of shape (512, 512)
        grid_row: Row index (0-3)
        grid_col: Column index (0-3)
        grid_size: Grid size (default 4 for 4x4)
    
    Returns:
        128x128 extracted square
    """
    square_size = image_2d.shape[0] // grid_size  # 512 / 4 = 128
    
    start_row = grid_row * square_size
    end_row = start_row + square_size
    start_col = grid_col * square_size
    end_col = start_col + square_size
    
    return image_2d[start_row:end_row, start_col:end_col]

def pad_or_crop_slices(volume, target_slices=9):
    """
    Pad or crop volume to have exactly target_slices in z-dimension
    
    Args:
        volume: 3D volume (z, x, y)
        target_slices: Target number of slices
    
    Returns:
        Volume with shape (target_slices, x, y)
    """
    current_slices = volume.shape[0]
    
    if current_slices == target_slices:
        return volume
    elif current_slices < target_slices:
        # Pad with zeros
        pad_amount = target_slices - current_slices
        # Pad symmetrically (top and bottom)
        pad_top = pad_amount // 2
        pad_bottom = pad_amount - pad_top
        padded = np.pad(volume, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode='constant')
        return padded
    else:
        # Crop to center slices
        start = (current_slices - target_slices) // 2
        end = start + target_slices
        return volume[start:end, :, :]

def extract_voxel_features(t1_data, t2_data, grid_row=1, grid_col=1, target_slices=9):
    """
    Extract voxel-based features from T1 and T2 data using ALL slices
    
    Args:
        t1_data: T1 data with shape (1, 512, 512, 10)
        t2_data: T2 data with shape (z, 512, 512, 9) where z is 6-9
        grid_row: Grid row for extraction (default 1)
        grid_col: Grid column for extraction (default 1)
        target_slices: Target number of slices (default 9)
    
    Returns:
        Flattened voxel feature vector using all slices
    """
    # Initialize arrays for all timepoints and slices
    t1_processed = np.zeros((target_slices, 128, 128, 10))
    t2_processed = np.zeros((target_slices, 128, 128, 9))
    
    # Process T1: replicate single slice to match target_slices
    t1_slice = t1_data[0, :, :, :]  # Shape: (512, 512, 10)
    
    for t in range(10):
        square = extract_grid_square(t1_slice[:, :, t], grid_row, grid_col)
        # Normalize to [0, 1] per timepoint
        vol_min = square.min()
        vol_max = square.max()
        vol_range = vol_max - vol_min
        if vol_range > 1e-10:
            square = (square - vol_min) / vol_range
        
        # Replicate this slice across all z positions
        for z in range(target_slices):
            t1_processed[z, :, :, t] = square
    
    # Process T2: use all slices (pad/crop as needed)
    for t in range(9):
        # Extract all slices for this timepoint
        t2_volume_t = t2_data[:, :, :, t]  # Shape: (z, 512, 512)
        
        # Pad or crop to target slices
        t2_volume_t = pad_or_crop_slices(t2_volume_t, target_slices)
        
        # Extract grid square from each slice
        for z in range(target_slices):
            square = extract_grid_square(t2_volume_t[z, :, :], grid_row, grid_col)
            # Normalize to [0, 1] per timepoint
            vol_min = square.min()
            vol_max = square.max()
            vol_range = vol_max - vol_min
            if vol_range > 1e-10:
                square = (square - vol_min) / vol_range
            
            t2_processed[z, :, :, t] = square
    
    # Flatten everything into one long feature vector
    # t1_processed: (9, 128, 128, 10) = 1,474,560 voxels
    # t2_processed: (9, 128, 128, 9) = 1,327,104 voxels
    # Total: 2,801,664 voxels
    t1_flat = t1_processed.flatten()
    t2_flat = t2_processed.flatten()
    
    combined = np.concatenate([t1_flat, t2_flat])
    
    return combined

def prepare_data_with_metadata(dataset, target_slices=9):
    """Prepare voxel features with metadata for all subjects"""
    X = []
    metadata = []
    
    print("\nExtracting voxel features from subjects (ALL SLICES)...")
    processed = 0
    
    for subject_id, data in dataset.subject_data.items():
        # Only process subjects with both T1 and T2
        if data['t1'] is None or data['t2'] is None:
            print(f"Skipping {subject_id}: Missing T1 or T2")
            continue
        
        try:
            voxel_features = extract_voxel_features(
                data['t1'], 
                data['t2'], 
                target_slices=target_slices
            )
            X.append(voxel_features)
            
            metadata.append({
                'subject_id': subject_id,
                'label': data['label'],
                't1_shape': data['t1'].shape,
                't2_shape': data['t2'].shape
            })
            
            processed += 1
            if processed % 5 == 0:
                print(f"Processed {processed} subjects...")
        except Exception as e:
            print(f"Error processing {subject_id}: {e}")
    
    print(f"Successfully processed {processed} subjects")
    print(f"Feature vector size per subject: {len(X[0]):,} voxels")
    print(f"  - T1 contribution (9 slices × 128 × 128 × 10 timepoints): {9*128*128*10:,} voxels")
    print(f"  - T2 contribution (9 slices × 128 × 128 × 9 timepoints): {9*128*128*9:,} voxels")
    
    return np.array(X), metadata

def analyze_cluster_composition(clusters, metadata):
    """Analyze what characterizes each cluster"""
    print("\n" + "="*70)
    print("ANALYSIS 1: CLUSTER COMPOSITION")
    print("="*70)
    
    df = pd.DataFrame(metadata)
    df['cluster'] = clusters
    
    print("\n1.1 - Distribution by DIAGNOSTIC LABEL (H/O):")
    print("-" * 50)
    for cluster_id in sorted(np.unique(clusters)):
        cluster_data = df[df['cluster'] == cluster_id]
        print(f"\nCluster {cluster_id} (n={len(cluster_data)}):")
        label_counts = cluster_data['label'].value_counts()
        for label, count in label_counts.items():
            pct = 100 * count / len(cluster_data)
            label_name = "Healthy" if label == 'H' else "Osteoporosis"
            print(f"  {label_name} ({label}): {count} ({pct:.1f}%)")
    
    # Contingency table
    ct = pd.crosstab(df['label'], df['cluster'])
    print("\n1.2 - Contingency table (Label vs Cluster):")
    print(ct)
    
    return df

def analyze_cluster_purity(df):
    """Check cluster purity for diagnostic labels"""
    print("\n" + "="*70)
    print("ANALYSIS 2: CLUSTER PURITY")
    print("="*70)
    
    for cluster_id in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster_id]
        h_count = (cluster_data['label'] == 'H').sum()
        o_count = (cluster_data['label'] == 'O').sum()
        total = len(cluster_data)
        
        purity = max(h_count, o_count) / total * 100
        majority = 'Healthy' if h_count > o_count else 'Osteoporosis'
        
        print(f"\nCluster {cluster_id}:")
        print(f"  Size: {total}")
        print(f"  Majority class: {majority}")
        print(f"  Purity: {purity:.1f}%")
        print(f"  Healthy: {h_count}, Osteoporosis: {o_count}")
    
    # Overall interpretation
    print("\n" + "="*50)
    print("INTERPRETATION:")
    
    # Calculate how well clusters separate diagnoses
    total_h = (df['label'] == 'H').sum()
    total_o = (df['label'] == 'O').sum()
    
    # Best possible separation
    cluster_0_h = ((df['cluster'] == 0) & (df['label'] == 'H')).sum()
    cluster_0_o = ((df['cluster'] == 0) & (df['label'] == 'O')).sum()
    cluster_1_h = ((df['cluster'] == 1) & (df['label'] == 'H')).sum()
    cluster_1_o = ((df['cluster'] == 1) & (df['label'] == 'O')).sum()
    
    # Check if one cluster is mostly H and other is mostly O
    scenario1_correct = max(cluster_0_h, cluster_0_o) + max(cluster_1_h, cluster_1_o)
    separation_score = scenario1_correct / len(df) * 100
    
    print(f"Diagnostic separation score: {separation_score:.1f}%")
    
    if separation_score > 80:
        print("→ EXCELLENT: Clusters strongly reflect diagnostic labels (H vs O)")
    elif separation_score > 65:
        print("→ GOOD: Clusters moderately reflect diagnostic labels")
    elif separation_score > 55:
        print("→ WEAK: Clusters somewhat reflect diagnostic labels")
    else:
        print("→ POOR: Clusters do NOT reflect diagnostic labels")
        print("   Voxel patterns may not be discriminative for H vs O")

def visualize_cluster_characteristics(df, X_pca):
    """Create comprehensive visualizations"""
    print("\n" + "="*70)
    print("ANALYSIS 3: VISUALIZATIONS")
    print("="*70)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Clusters by diagnostic label with subject IDs
    ax = axes[0]
    for label, marker in [('H', 'o'), ('O', 's')]:
        for cluster_id, color in [(0, 'blue'), (1, 'red')]:
            mask = (df['label'] == label) & (df['cluster'] == cluster_id)
            if np.sum(mask) > 0:
                label_name = "Healthy" if label == 'H' else "Osteoporosis"
                ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                          c=color, marker=marker, s=150, alpha=0.7,
                          label=f'C{cluster_id}-{label_name}',
                          edgecolors='black', linewidths=1.5)
                
                # Add subject IDs as text annotations
                for idx in np.where(mask)[0]:
                    ax.annotate(df.iloc[idx]['subject_id'], 
                               (X_pca[idx, 0], X_pca[idx, 1]),
                               fontsize=7, alpha=0.7,
                               xytext=(3, 3), textcoords='offset points')
    
    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_title('Voxel-Based Clustering by Diagnostic Label (All Slices)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Diagnostic label distribution by cluster
    ax = axes[1]
    cluster_label = pd.crosstab(df['cluster'], df['label'])
    cluster_label_pct = cluster_label.div(cluster_label.sum(axis=1), axis=0) * 100
    
    x = np.arange(len(cluster_label_pct.index))
    width = 0.35
    
    if 'H' in cluster_label_pct.columns:
        ax.bar(x - width/2, cluster_label_pct['H'], width, 
               label='Healthy', color='green', alpha=0.7)
    if 'O' in cluster_label_pct.columns:
        ax.bar(x + width/2, cluster_label_pct['O'], width,
               label='Osteoporosis', color='orange', alpha=0.7)
    
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Diagnostic Label Distribution by Cluster', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Cluster {i}' for i in cluster_label_pct.index])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add count annotations
    for i, cluster_id in enumerate(cluster_label_pct.index):
        if 'H' in cluster_label.columns:
            h_count = cluster_label.loc[cluster_id, 'H']
            ax.text(i - width/2, cluster_label_pct.loc[cluster_id, 'H'] + 2,
                   f'n={h_count}', ha='center', fontsize=9)
        if 'O' in cluster_label.columns:
            o_count = cluster_label.loc[cluster_id, 'O']
            ax.text(i + width/2, cluster_label_pct.loc[cluster_id, 'O'] + 2,
                   f'n={o_count}', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('voxel_cluster_analysis_all_slices.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as: voxel_cluster_analysis_all_slices.png")
    plt.show()

def main():
    """Main analysis"""
    print("="*70)
    print("VOXEL-BASED CLUSTER ANALYSIS - USING ALL SLICES")
    print("Using actual voxel intensities as features")
    print("="*70)
    
    # Load data
    dataset = load_data_from_directory('Data')
    print(f"\nLoaded {len(dataset.subjects)} files")
    
    # Count complete subjects
    complete_subjects = sum(1 for sid, data in dataset.subject_data.items() 
                           if data['t1'] is not None and data['t2'] is not None)
    print(f"Subjects with both T1 and T2: {complete_subjects}")
    
    # Prepare voxel features and metadata
    X, metadata = prepare_data_with_metadata(dataset, target_slices=9)
    
    if len(X) < 2:
        print("\nError: Not enough subjects for clustering")
        return
    
    # Standardize features (important for PCA)
    print("\nStandardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform clustering
    print("\nPerforming K-Means clustering (k=2)...")
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # PCA for visualization
    print("Performing PCA for visualization...")
    print("(This may take a moment with ~2.8M features...)")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # Run analyses
    df = analyze_cluster_composition(clusters, metadata)
    analyze_cluster_purity(df)
    visualize_cluster_characteristics(df, X_pca)
    
    print("\n" + "="*70)
    print("SUMMARY AND CONCLUSIONS")
    print("="*70)
    
    # Check main hypothesis
    label_cluster_corr = pd.crosstab(df['label'], df['cluster'])
    print("\nDiagnostic Label vs Cluster contingency:")
    print(label_cluster_corr)
    
    # Calculate diagnostic separation
    total_h = (df['label'] == 'H').sum()
    total_o = (df['label'] == 'O').sum()
    
    if total_h > 0 and total_o > 0:
        h_in_c0 = ((df['label'] == 'H') & (df['cluster'] == 0)).sum()
        h_in_c1 = ((df['label'] == 'H') & (df['cluster'] == 1)).sum()
        o_in_c0 = ((df['label'] == 'O') & (df['cluster'] == 0)).sum()
        o_in_c1 = ((df['label'] == 'O') & (df['cluster'] == 1)).sum()
        
        h_c0_pct = 100 * h_in_c0 / total_h
        h_c1_pct = 100 * h_in_c1 / total_h
        o_c0_pct = 100 * o_in_c0 / total_o
        o_c1_pct = 100 * o_in_c1 / total_o
        
        print(f"\nDiagnostic label distribution across clusters:")
        print(f"  Healthy in Cluster 0: {h_c0_pct:.1f}%")
        print(f"  Healthy in Cluster 1: {h_c1_pct:.1f}%")
        print(f"  Osteoporosis in Cluster 0: {o_c0_pct:.1f}%")
        print(f"  Osteoporosis in Cluster 1: {o_c1_pct:.1f}%")
        
        # Check if either label is strongly concentrated in one cluster
        max_h_concentration = max(h_c0_pct, h_c1_pct)
        max_o_concentration = max(o_c0_pct, o_c1_pct)
        
        if max_h_concentration > 80 and max_o_concentration > 80:
            print("\n→ CONCLUSION: Voxel patterns STRONGLY discriminate H vs O")
            print("   Clusters successfully separate diagnostic groups!")
        elif max_h_concentration > 65 and max_o_concentration > 65:
            print("\n→ CONCLUSION: Voxel patterns MODERATELY discriminate H vs O")
            print("   Clusters show diagnostic signal but with overlap")
        else:
            print("\n→ CONCLUSION: Voxel patterns WEAKLY discriminate H vs O")
            print("   Diagnostic information may be subtle or confounded")
    
    print("\n" + "="*70)
    print("PCA VARIANCE ANALYSIS")
    print("="*70)
    print(f"Variance explained by PC1: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"Variance explained by PC2: {pca.explained_variance_ratio_[1]:.2%}")
    print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.2%}")
    
    if sum(pca.explained_variance_ratio_) > 0.7:
        print("\n→ PCA representation is GOOD (>70% variance explained)")
    elif sum(pca.explained_variance_ratio_) > 0.5:
        print("\n→ PCA representation is MODERATE (50-70% variance explained)")
    else:
        print("\n→ PCA representation is WEAK (<50% variance explained)")
        print("   2D visualization may not fully capture data structure")

if __name__ == "__main__":
    main()