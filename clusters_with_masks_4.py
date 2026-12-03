#!/usr/bin/env python3
"""
Temporal Outlier Pixel Detection with Segmentation Masks
=========================================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Modified version of clusters_4.py that uses segmentation masks from Data_s/
to limit the analysis to specific regions of interest.

Usage:
    python clusters_with_masks.py

Configuration:
    - SEGMENTATION_TYPES_TO_USE: List of segmentation types to use (e.g., ['A', 'B'])
    - TOP_N_FOR_COMPARISON: Number of top outliers to use for comparison graph
    - Slice selection uses "sharpest" criterion among slices that have masks
"""

import os
import re
import json
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import warnings
from scipy import ndimage
from collections import defaultdict
warnings.filterwarnings('ignore')

__version__ = "1.1.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

# =============================================================================
# CONFIGURATION
# =============================================================================
#SEGMENTATION_TYPES_TO_USE = ['A', 'B', 'C', 'D', 'E']
#SEGMENTATION_TYPES_TO_USE = ['C']
SEGMENTATION_TYPES_TO_USE = ['A', 'D']


TOP_N_FOR_COMPARISON = 700000000

SEGMENTATION_COLORS = {
    'A': [1.0, 0.0, 0.0],
    'B': [0.0, 1.0, 0.0],
    'C': [0.0, 0.0, 1.0],
    'D': [0.0, 1.0, 1.0],
    'E': [1.0, 0.0, 1.0],
}


class NIfTIDataset:
    def __init__(self):
        self.subjects = []
        self.subject_data = {}
        
    def add_subject(self, subject_id, label, file_name, data):
        subject = {'id': subject_id, 'label': label, 'file_name': file_name, 'data': data, 'shape': data.shape}
        self.subjects.append(subject)
        if subject_id not in self.subject_data:
            self.subject_data[subject_id] = {'label': label, 't1': None, 't2': None}
        if 'fse_t1' in file_name.lower():
            self.subject_data[subject_id]['t1'] = data
        elif 'fse_t2' in file_name.lower():
            self.subject_data[subject_id]['t2'] = data


def load_data_from_directory(base_dir='Data'):
    dataset = NIfTIDataset()
    for condition in ['Healthy', 'Osteoporosis']:
        condition_path = os.path.join(base_dir, condition)
        if not os.path.exists(condition_path):
            continue
        label = 'H' if condition == 'Healthy' else 'O'
        subject_folders = sorted([d for d in os.listdir(condition_path) if os.path.isdir(os.path.join(condition_path, d))])
        for subject_folder in subject_folders:
            subject_id = f"{label}_{subject_folder}"
            dwi_path = os.path.join(condition_path, subject_folder, 'dwi')
            if not os.path.exists(dwi_path):
                continue
            nii_files = [f for f in os.listdir(dwi_path) if (f.endswith('.nii') or f.endswith('.nii.gz')) and 'slice' not in f.lower()]
            for nii_file in nii_files:
                file_path = os.path.join(dwi_path, nii_file)
                try:
                    img = nib.load(file_path)
                    data = img.get_fdata()
                    dataset.add_subject(subject_id, label, nii_file, data)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
    return dataset


def scan_available_masks(mask_dir, condition, subject_folder, sequence, seg_types):
    """Scan Data_s/ to find all available masks and group them by slice."""
    dwi_path = os.path.join(mask_dir, condition, subject_folder, 'dwi')
    if not os.path.exists(dwi_path):
        return {}
    masks_by_slice = defaultdict(dict)
    for filename in os.listdir(dwi_path):
        if not (filename.endswith('.nii') or filename.endswith('.nii.gz')):
            continue
        pattern = rf'({sequence})_slice(\d+)_([A-E])(\.nii(?:\.gz)?)'
        match = re.match(pattern, filename, re.IGNORECASE)
        if match:
            slice_idx = int(match.group(2))
            seg_type = match.group(3).upper()
            if seg_type in seg_types:
                masks_by_slice[slice_idx][seg_type] = os.path.join(dwi_path, filename)
    return dict(masks_by_slice)


def select_best_slice_from_candidates(data_4d, candidate_slices, method='sharpest', timepoint=0):
    """Select best slice from candidates based on quality metric."""
    if not candidate_slices:
        return None
    if len(candidate_slices) == 1:
        return candidate_slices[0]
    best_slice, best_score = None, -np.inf
    for slice_idx in candidate_slices:
        slice_2d = data_4d[slice_idx, :, :, timepoint]
        if method == 'sharpest':
            score = calculate_sharpness(slice_2d)
        elif method == 'contrast':
            score = calculate_contrast(slice_2d)
        elif method == 'least_noisy':
            score = calculate_snr(slice_2d)
        else:
            score = calculate_sharpness(slice_2d)
        if score > best_score:
            best_score, best_slice = score, slice_idx
    return best_slice


def load_and_combine_masks_for_slice(masks_for_slice, slice_idx, expected_shape):
    """Load and combine masks for a specific slice."""
    combined_mask = np.zeros(expected_shape, dtype=bool)
    loaded_types = []
    for seg_type, filepath in masks_for_slice.items():
        try:
            mask_nii = nib.load(filepath)
            mask_data = mask_nii.get_fdata()
            # Mask file has shape (1, H, W, T) - always use index 0
            if mask_data.ndim == 4:
                mask_2d = mask_data[0, :, :, 0]
            elif mask_data.ndim == 3:
                mask_2d = mask_data[0, :, :]
            else:
                mask_2d = mask_data
            binary_mask = mask_2d > 0
            combined_mask |= binary_mask
            loaded_types.append(seg_type)
            print(f"    Loaded mask type {seg_type} from slice {slice_idx}: {binary_mask.sum()} pixels")
        except Exception as e:
            print(f"    Warning: Could not load mask {filepath}: {e}")
    return combined_mask, loaded_types


def calculate_sharpness(image_2d):
    laplacian = ndimage.laplace(image_2d)
    return np.var(laplacian)

def calculate_contrast(image_2d):
    return np.std(image_2d)

def calculate_snr(image_2d):
    mean_val, std_val = np.mean(image_2d), np.std(image_2d)
    return mean_val / std_val if std_val > 0 else 0

def get_8_neighbors(x, y, height, width):
    neighbors = []
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < height and 0 <= ny < width:
                neighbors.append((nx, ny))
    return neighbors

def calculate_mse(curve1, curve2):
    return np.mean((curve1 - curve2) ** 2)

def calculate_correlation_dissimilarity(curve1, curve2):
    curve1_norm = (curve1 - np.mean(curve1)) / (np.std(curve1) + 1e-10)
    curve2_norm = (curve2 - np.mean(curve2)) / (np.std(curve2) + 1e-10)
    return 1 - np.mean(curve1_norm * curve2_norm)

def calculate_cosine_dissimilarity(curve1, curve2):
    dot_product = np.dot(curve1, curve2)
    norm1, norm2 = np.linalg.norm(curve1), np.linalg.norm(curve2)
    return 1 - (dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0)

def calculate_dissimilarity(curve1, curve2, metric='mse'):
    if metric == 'mse':
        return calculate_mse(curve1, curve2)
    elif metric == 'ncc':
        return calculate_correlation_dissimilarity(curve1, curve2)
    elif metric == 'cosine':
        return calculate_cosine_dissimilarity(curve1, curve2)
    raise ValueError(f"Unknown metric: {metric}")

def calculate_pixel_variance_curve(intensities):
    return np.var(intensities)


def analyze_outlier_pixels_tr(t1_data, subject_id, mask_2d, mask_slice_idx,
                              top_percentile=0.02, percentile_threshold=25,
                              similarity_metric='mse', output_dir='outlier_pixels',
                              top_n_for_comparison=7):
    """Analyze TR response to find outlier pixels within mask."""
    os.makedirs(output_dir, exist_ok=True)
    tr_values = np.array([280, 320, 360, 400, 500, 600, 800, 1000, 1200, 2000])
    
    print(f"\n{'='*70}")
    print(f"Analyzing TR response for {subject_id}")
    print(f"{'='*70}")
    
    slice_index = mask_slice_idx
    t1_slice = t1_data[slice_index, :, :, :]
    print(f"  Using slice: {slice_index}")
    print(f"  Similarity metric: {similarity_metric.upper()}")
    
    height, width, _ = t1_slice.shape
    
    if mask_2d is None or not mask_2d.any():
        print(f"  ERROR: No valid mask provided")
        return [], np.zeros((height, width), dtype=bool), slice_index, 0
    
    analysis_mask = mask_2d
    print(f"  Using segmentation mask: {mask_2d.sum()} pixels")
    analysis_coords = np.argwhere(analysis_mask)
    
    # Calculate variance map
    variance_map = np.zeros((height, width))
    print("  Calculating pixel variances...")
    for x, y in analysis_coords:
        variance_map[x, y] = calculate_pixel_variance_curve(t1_slice[x, y, :])
    
    valid_variances = variance_map[analysis_mask]
    valid_variances = valid_variances[valid_variances > 0]
    min_variance_threshold = np.percentile(valid_variances, percentile_threshold) if len(valid_variances) > 0 else 0
    print(f"  Variance threshold ({percentile_threshold}th pct): {min_variance_threshold:.2f}")
    
    # Calculate dissimilarity
    dissim_list = []
    print(f"  Calculating {similarity_metric.upper()} dissimilarity...")
    for x, y in analysis_coords:
        if variance_map[x, y] < min_variance_threshold:
            continue
        pixel_curve = t1_slice[x, y, :]
        all_neighbors = get_8_neighbors(x, y, height, width)
        neighbors = [(nx, ny) for nx, ny in all_neighbors if analysis_mask[nx, ny]]
        if len(neighbors) < 3:
            continue
        neighbor_curves = np.array([t1_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
        dissim_list.append((x, y, pixel_dissim))
    
    dissim_list.sort(key=lambda item: item[2], reverse=True)
    
    # Top N for comparison
    actual_top_n = min(top_n_for_comparison, len(dissim_list))
    if actual_top_n < top_n_for_comparison and len(dissim_list) > 0:
        print(f"  Warning: Only {len(dissim_list)} pixels available (requested {top_n_for_comparison})")
    top_n_values = [item[2] for item in dissim_list[:actual_top_n]]
    avg_topn_dissimilarity = np.mean(top_n_values) if top_n_values else 0
    
    num_outliers = max(1, int(len(dissim_list) * (top_percentile / 100.0)))
    outlier_pixels_data = dissim_list[:num_outliers]
    print(f"  Valid pixels: {len(dissim_list)}, Outliers: {num_outliers}")
    
    # Create outlier list
    outlier_mask = np.zeros((height, width), dtype=bool)
    outlier_pixels = []
    for x, y, dissim_value in outlier_pixels_data:
        outlier_mask[x, y] = True
        neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if analysis_mask[nx, ny]]
        neighbor_curves = np.array([t1_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        avg_neighbor_dissim = np.mean([calculate_dissimilarity(t1_slice[nx, ny, :], avg_neighbor_curve, similarity_metric) for nx, ny in neighbors])
        outlier_pixels.append((x, y, dissim_value, avg_neighbor_dissim))
    
    if outlier_pixels:
        print(f"  {similarity_metric.upper()} range: {outlier_pixels[-1][2]:.4f} to {outlier_pixels[0][2]:.4f}")
        print(f"  Avg top {actual_top_n}: {avg_topn_dissimilarity:.4f}")
    
    # Create visualization
    first_image = t1_slice[:, :, 0].copy()
    img_min, img_max = first_image.min(), first_image.max()
    normalized = (first_image - img_min) / (img_max - img_min) if img_max > img_min else first_image
    highlighted = np.stack([normalized] * 3, axis=-1)
    
    # Cyan boundary
    mask_boundary = mask_2d & ~ndimage.binary_erosion(mask_2d)
    highlighted[mask_boundary, 0] = 0.0
    highlighted[mask_boundary, 1] = 1.0
    highlighted[mask_boundary, 2] = 1.0
    
    # Red outliers
    highlighted[outlier_mask, 0] = 1.0
    highlighted[outlier_mask, 1] = 0.0
    highlighted[outlier_mask, 2] = 0.0
    
    plt.figure(figsize=(12, 12))
    plt.imshow(highlighted, origin='lower')
    plt.title(f'{subject_id} - TR Outliers (Red) - Top {top_percentile}% by {similarity_metric.upper()}\n'
              f'Slice {slice_index}, Mask: {analysis_mask.sum()} px, Outliers: {num_outliers}')
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{subject_id}_TR_slice{slice_index}_{similarity_metric}_outliers.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Individual plots
    print(f"  Saving individual plots...")
    for idx, (x, y, pixel_dissim, neighbor_dissim) in enumerate(outlier_pixels):
        pixel_curve = t1_slice[x, y, :]
        neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if analysis_mask[nx, ny]]
        avg_neighbor_curve = np.mean([t1_slice[nx, ny, :] for nx, ny in neighbors], axis=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(tr_values, pixel_curve, 'r-o', lw=2, ms=8, label=f'Pixel ({x},{y})')
        ax.plot(tr_values, avg_neighbor_curve, 'b--s', lw=2, ms=6, label='Avg neighbors')
        ax.set_xlabel('TR (ms)')
        ax.set_ylabel('Intensity')
        ax.set_title(f'{subject_id} - TR Outlier ({x},{y}) - Rank #{idx+1}\n{similarity_metric.upper()}: {pixel_dissim:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{subject_id}_TR_slice{slice_index}_{similarity_metric}_pixel_{x}_{y}_rank{idx+1:02d}.png'), dpi=150)
        plt.close()
    
    return outlier_pixels, outlier_mask, slice_index, avg_topn_dissimilarity


def analyze_outlier_pixels_te(t2_data, subject_id, mask_2d, mask_slice_idx,
                              top_percentile=0.02, percentile_threshold=25,
                              similarity_metric='mse', output_dir='outlier_pixels',
                              top_n_for_comparison=7):
    """Analyze TE response to find outlier pixels within mask."""
    os.makedirs(output_dir, exist_ok=True)
    te_values = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225])
    
    print(f"\n{'='*70}")
    print(f"Analyzing TE response for {subject_id}")
    print(f"{'='*70}")
    
    slice_index = mask_slice_idx
    t2_slice = t2_data[slice_index, :, :, :]
    print(f"  Using slice: {slice_index}")
    print(f"  Similarity metric: {similarity_metric.upper()}")
    
    height, width, _ = t2_slice.shape
    
    if mask_2d is None or not mask_2d.any():
        print(f"  ERROR: No valid mask provided")
        return [], np.zeros((height, width), dtype=bool), slice_index, 0
    
    analysis_mask = mask_2d
    print(f"  Using segmentation mask: {mask_2d.sum()} pixels")
    analysis_coords = np.argwhere(analysis_mask)
    
    # Calculate variance map
    variance_map = np.zeros((height, width))
    print("  Calculating pixel variances...")
    for x, y in analysis_coords:
        variance_map[x, y] = calculate_pixel_variance_curve(t2_slice[x, y, :])
    
    valid_variances = variance_map[analysis_mask]
    valid_variances = valid_variances[valid_variances > 0]
    min_variance_threshold = np.percentile(valid_variances, percentile_threshold) if len(valid_variances) > 0 else 0
    print(f"  Variance threshold ({percentile_threshold}th pct): {min_variance_threshold:.2f}")
    
    # Calculate dissimilarity
    dissim_list = []
    print(f"  Calculating {similarity_metric.upper()} dissimilarity...")
    for x, y in analysis_coords:
        if variance_map[x, y] < min_variance_threshold:
            continue
        pixel_curve = t2_slice[x, y, :]
        all_neighbors = get_8_neighbors(x, y, height, width)
        neighbors = [(nx, ny) for nx, ny in all_neighbors if analysis_mask[nx, ny]]
        if len(neighbors) < 3:
            continue
        neighbor_curves = np.array([t2_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
        dissim_list.append((x, y, pixel_dissim))
    
    dissim_list.sort(key=lambda item: item[2], reverse=True)
    
    # Top N for comparison
    actual_top_n = min(top_n_for_comparison, len(dissim_list))
    if actual_top_n < top_n_for_comparison and len(dissim_list) > 0:
        print(f"  Warning: Only {len(dissim_list)} pixels available (requested {top_n_for_comparison})")
    top_n_values = [item[2] for item in dissim_list[:actual_top_n]]
    avg_topn_dissimilarity = np.mean(top_n_values) if top_n_values else 0
    
    num_outliers = max(1, int(len(dissim_list) * (top_percentile / 100.0)))
    outlier_pixels_data = dissim_list[:num_outliers]
    print(f"  Valid pixels: {len(dissim_list)}, Outliers: {num_outliers}")
    
    # Create outlier list
    outlier_mask = np.zeros((height, width), dtype=bool)
    outlier_pixels = []
    for x, y, dissim_value in outlier_pixels_data:
        outlier_mask[x, y] = True
        neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if analysis_mask[nx, ny]]
        neighbor_curves = np.array([t2_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        avg_neighbor_dissim = np.mean([calculate_dissimilarity(t2_slice[nx, ny, :], avg_neighbor_curve, similarity_metric) for nx, ny in neighbors])
        outlier_pixels.append((x, y, dissim_value, avg_neighbor_dissim))
    
    if outlier_pixels:
        print(f"  {similarity_metric.upper()} range: {outlier_pixels[-1][2]:.4f} to {outlier_pixels[0][2]:.4f}")
        print(f"  Avg top {actual_top_n}: {avg_topn_dissimilarity:.4f}")
    
    # Create visualization
    first_image = t2_slice[:, :, 0].copy()
    img_min, img_max = first_image.min(), first_image.max()
    normalized = (first_image - img_min) / (img_max - img_min) if img_max > img_min else first_image
    highlighted = np.stack([normalized] * 3, axis=-1)
    
    # Cyan boundary
    mask_boundary = mask_2d & ~ndimage.binary_erosion(mask_2d)
    highlighted[mask_boundary, 0] = 0.0
    highlighted[mask_boundary, 1] = 1.0
    highlighted[mask_boundary, 2] = 1.0
    
    # Red outliers
    highlighted[outlier_mask, 0] = 1.0
    highlighted[outlier_mask, 1] = 0.0
    highlighted[outlier_mask, 2] = 0.0
    
    plt.figure(figsize=(12, 12))
    plt.imshow(highlighted, origin='lower')
    plt.title(f'{subject_id} - TE Outliers (Red) - Top {top_percentile}% by {similarity_metric.upper()}\n'
              f'Slice {slice_index}, Mask: {analysis_mask.sum()} px, Outliers: {num_outliers}')
    plt.axis('off')
    plt.savefig(os.path.join(output_dir, f'{subject_id}_TE_slice{slice_index}_{similarity_metric}_outliers.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Individual plots
    print(f"  Saving individual plots...")
    for idx, (x, y, pixel_dissim, neighbor_dissim) in enumerate(outlier_pixels):
        pixel_curve = t2_slice[x, y, :]
        neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if analysis_mask[nx, ny]]
        avg_neighbor_curve = np.mean([t2_slice[nx, ny, :] for nx, ny in neighbors], axis=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(te_values, pixel_curve, 'r-o', lw=2, ms=8, label=f'Pixel ({x},{y})')
        ax.plot(te_values, avg_neighbor_curve, 'b--s', lw=2, ms=6, label='Avg neighbors')
        ax.set_xlabel('TE (ms)')
        ax.set_ylabel('Intensity')
        ax.set_title(f'{subject_id} - TE Outlier ({x},{y}) - Rank #{idx+1}\n{similarity_metric.upper()}: {pixel_dissim:.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{subject_id}_TE_slice{slice_index}_{similarity_metric}_pixel_{x}_{y}_rank{idx+1:02d}.png'), dpi=150)
        plt.close()
    
    return outlier_pixels, outlier_mask, slice_index, avg_topn_dissimilarity




def plot_max_dissimilarity_comparison(results, similarity_metric, top_n, seg_types, output_dir='outlier_pixels'):
    """Create comparison plot showing average top-N dissimilarity values with patient labels."""
    h_tr, o_tr, h_te, o_te = [], [], [], []
    h_ids, o_ids = [], []
    
    for sid, info in results.items():
        # Extract numeric ID without leading zeros (e.g., "H_004" -> "4")
        numeric_id = sid.split('_')[1].lstrip('0') or '0'
        if info['label'] == 'H':
            h_tr.append(info['tr_avg_topn_dissimilarity'])
            h_te.append(info['te_avg_topn_dissimilarity'])
            h_ids.append(numeric_id)
        else:
            o_tr.append(info['tr_avg_topn_dissimilarity'])
            o_te.append(info['te_avg_topn_dissimilarity'])
            o_ids.append(numeric_id)
    
    # Export data to JSON
    seg_types_str = str(sorted(seg_types))
    json_data = {
        'metric': similarity_metric,
        'top_n': top_n,
        'seg_types': sorted(seg_types),
        'healthy': {
            'ids': h_ids,
            'tr_values': h_tr,
            'te_values': h_te
        },
        'osteoporosis': {
            'ids': o_ids,
            'tr_values': o_tr,
            'te_values': o_te
        }
    }
    
    json_filename = f'avg_dissimilarity_comparison_{similarity_metric}_masked_areas_{seg_types_str}.json'
    json_path = os.path.join(output_dir, json_filename)
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"\nJSON data saved to: {json_path}")
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 14))
    metric_name = similarity_metric.upper()
    np.random.seed(42)
    h_x = np.random.normal(0, 0.06, len(h_tr))
    o_x = np.random.normal(1, 0.06, len(o_tr))
    
    # -------------------------
    # TR plot
    # -------------------------
    ax = axes[0]
    ax.plot(h_x, h_tr, 'o', color='#00FF00', ms=15, mec='black', mew=2, label=f'Healthy (n={len(h_tr)})')
    ax.plot(o_x, o_tr, 's', color='#FF0000', ms=15, mec='black', mew=2, label=f'Osteoporosis (n={len(o_tr)})')

    # Add labels to points
    for x, y, label in zip(h_x, h_tr, h_ids):
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    for x, y, label in zip(o_x, o_tr, o_ids):
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')

    # Healthy TR shading
    if h_tr:
        h_mean = np.mean(h_tr)
        h_std = np.std(h_tr)
        ax.fill_between([-0.2, 0.2], h_mean - h_std, h_mean + h_std,
                        color='green', alpha=0.15)
        ax.axhline(h_mean, xmin=0, xmax=0.4, color='green', lw=2, ls='--', alpha=0.5)

    # Osteoporosis TR shading
    if o_tr:
        o_mean = np.mean(o_tr)
        o_std = np.std(o_tr)
        ax.fill_between([0.8, 1.2], o_mean - o_std, o_mean + o_std,
                        color='red', alpha=0.15)
        ax.axhline(o_mean, xmin=0.6, xmax=1.0, color='red', lw=2, ls='--', alpha=0.5)

    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Healthy', 'Osteoporosis'], fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Avg Top-{top_n} {metric_name}', fontsize=13, fontweight='bold')
    ax.set_title(f'TR Response - Avg Top-{top_n} Dissimilarity\nMetric: {metric_name}, Areas: {seg_types_str}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # -------------------------
    # TE plot
    # -------------------------
    ax = axes[1]
    ax.plot(h_x, h_te, 'o', color='#00FF00', ms=15, mec='black', mew=2, label=f'Healthy (n={len(h_te)})')
    ax.plot(o_x, o_te, 's', color='#FF0000', ms=15, mec='black', mew=2, label=f'Osteoporosis (n={len(o_te)})')

    # Add labels to points
    for x, y, label in zip(h_x, h_te, h_ids):
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    for x, y, label in zip(o_x, o_te, o_ids):
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')

    # Healthy TE shading
    if h_te:
        h_mean = np.mean(h_te)
        h_std = np.std(h_te)
        ax.fill_between([-0.2, 0.2], h_mean - h_std, h_mean + h_std,
                        color='green', alpha=0.15)
        ax.axhline(h_mean, xmin=0, xmax=0.4, color='green', lw=2, ls='--', alpha=0.5)

    # Osteoporosis TE shading
    if o_te:
        o_mean = np.mean(o_te)
        o_std = np.std(o_te)
        ax.fill_between([0.8, 1.2], o_mean - o_std, o_mean + o_std,
                        color='red', alpha=0.15)
        ax.axhline(o_mean, xmin=0.6, xmax=1.0, color='red', lw=2, ls='--', alpha=0.5)

    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Healthy', 'Osteoporosis'], fontsize=13, fontweight='bold')
    ax.set_ylabel(f'Avg Top-{top_n} {metric_name}', fontsize=13, fontweight='bold')
    ax.set_title(f'TE Response - Avg Top-{top_n} Dissimilarity\nMetric: {metric_name}, Areas: {seg_types_str}', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'avg_dissimilarity_comparison_{similarity_metric}_masked_areas_{seg_types_str}.png'), dpi=150)
    plt.close()


def analyze_all_subjects(dataset, seg_types, mask_dir='Data_s', top_percentile=0.02,
                         percentile_threshold=25, slice_method='sharpest',
                         similarity_metric='mse', output_dir='outlier_pixels',
                         top_n_for_comparison=7):
    """Analyze all subjects using segmentation masks."""
    print("="*70)
    print("OUTLIER PIXEL ANALYSIS WITH SEGMENTATION MASKS")
    print("="*70)
    print(f"Segmentation types: {seg_types}")
    print(f"Slice selection: {slice_method} (among slices with masks)")
    print(f"Similarity metric: {similarity_metric.upper()}")
    print(f"Top N for comparison: {top_n_for_comparison}")
    
    results = {}
    
    for subject_id, data in dataset.subject_data.items():
        if data['t1'] is None or data['t2'] is None:
            print(f"\nSkipping {subject_id}: Missing T1 or T2")
            continue
        
        print(f"\n{'='*70}")
        print(f"Processing {subject_id}")
        print(f"{'='*70}")
        
        parts = subject_id.split('_')
        label, subject_folder = parts[0], parts[1]
        condition = 'Healthy' if label == 'H' else 'Osteoporosis'
        
        # T1 masks
        print(f"  Looking for T1 masks...")
        t1_masks_by_slice = scan_available_masks(mask_dir, condition, subject_folder, 'fse_t1', seg_types)
        if not t1_masks_by_slice:
            print(f"  WARNING: No T1 masks found, skipping")
            continue
        t1_candidate_slices = list(t1_masks_by_slice.keys())
        print(f"  T1 candidate slices: {sorted(t1_candidate_slices)}")
        t1_selected_slice = select_best_slice_from_candidates(data['t1'], t1_candidate_slices, slice_method)
        print(f"  T1 selected slice ({slice_method}): {t1_selected_slice}")
        
        t1_masks_for_slice = t1_masks_by_slice[t1_selected_slice]
        missing = set(seg_types) - set(t1_masks_for_slice.keys())
        if missing:
            print(f"  Note: T1 masks not on slice {t1_selected_slice}: {missing}")
        print(f"  Using T1 masks: {sorted(t1_masks_for_slice.keys())}")
        
        t1_mask, _ = load_and_combine_masks_for_slice(t1_masks_for_slice, t1_selected_slice, data['t1'].shape[1:3])
        if t1_mask is None or not t1_mask.any():
            print(f"  WARNING: Failed to load T1 masks, skipping")
            continue
        print(f"  T1 combined mask: {t1_mask.sum()} pixels")
        
        # T2 masks
        print(f"  Looking for T2 masks...")
        t2_masks_by_slice = scan_available_masks(mask_dir, condition, subject_folder, 'fse_t2', seg_types)
        if not t2_masks_by_slice:
            print(f"  WARNING: No T2 masks found, skipping")
            continue
        t2_candidate_slices = list(t2_masks_by_slice.keys())
        print(f"  T2 candidate slices: {sorted(t2_candidate_slices)}")
        t2_selected_slice = select_best_slice_from_candidates(data['t2'], t2_candidate_slices, slice_method)
        print(f"  T2 selected slice ({slice_method}): {t2_selected_slice}")
        
        t2_masks_for_slice = t2_masks_by_slice[t2_selected_slice]
        missing = set(seg_types) - set(t2_masks_for_slice.keys())
        if missing:
            print(f"  Note: T2 masks not on slice {t2_selected_slice}: {missing}")
        print(f"  Using T2 masks: {sorted(t2_masks_for_slice.keys())}")
        
        t2_mask, _ = load_and_combine_masks_for_slice(t2_masks_for_slice, t2_selected_slice, data['t2'].shape[1:3])
        if t2_mask is None or not t2_mask.any():
            print(f"  WARNING: Failed to load T2 masks, skipping")
            continue
        print(f"  T2 combined mask: {t2_mask.sum()} pixels")
        
        # Analyze
        tr_outliers, _, tr_slice, tr_avg = analyze_outlier_pixels_tr(
            data['t1'], subject_id, t1_mask, t1_selected_slice,
            top_percentile, percentile_threshold, similarity_metric, output_dir, top_n_for_comparison)
        
        te_outliers, _, te_slice, te_avg = analyze_outlier_pixels_te(
            data['t2'], subject_id, t2_mask, t2_selected_slice,
            top_percentile, percentile_threshold, similarity_metric, output_dir, top_n_for_comparison)
        
        results[subject_id] = {
            'label': data['label'],
            'tr_outliers': len(tr_outliers), 'te_outliers': len(te_outliers),
            'tr_slice': tr_slice, 'te_slice': te_slice,
            'tr_avg_topn_dissimilarity': tr_avg, 'te_avg_topn_dissimilarity': te_avg,
            'tr_mask_pixels': t1_mask.sum(), 'te_mask_pixels': t2_mask.sum(),
        }
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if not results:
        print("\nNo subjects processed!")
        return results
    
    df = pd.DataFrame([{
        'Subject': sid, 'Label': info['label'],
        'TR Mask': info['tr_mask_pixels'], 'TR Outliers': info['tr_outliers'],
        'TR Slice': info['tr_slice'], f'TR Top{top_n_for_comparison}': info['tr_avg_topn_dissimilarity'],
        'TE Mask': info['te_mask_pixels'], 'TE Outliers': info['te_outliers'],
        'TE Slice': info['te_slice'], f'TE Top{top_n_for_comparison}': info['te_avg_topn_dissimilarity'],
    } for sid, info in results.items()])
    
    print("\n", df.to_string(index=False))
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(os.path.join(output_dir, 'outlier_summary_masked.csv'), index=False)
    
    if results:
        plot_max_dissimilarity_comparison(results, similarity_metric, top_n_for_comparison, seg_types, output_dir)
    
    return results


def main():
    print("="*70)
    print("TEMPORAL OUTLIER PIXEL DETECTION WITH SEGMENTATION MASKS")
    print(f"Version {__version__} - {__copyright__}")
    print("="*70)
    
    dataset = load_data_from_directory('Data')
    print(f"\nLoaded {len(dataset.subjects)} files")
    complete_subjects = sum(1 for sid, data in dataset.subject_data.items() if data['t1'] is not None and data['t2'] is not None)
    print(f"Subjects with T1 and T2: {complete_subjects}")
    
    analyze_all_subjects(
        dataset,
        seg_types=SEGMENTATION_TYPES_TO_USE,
        mask_dir='Data_s',
        top_percentile=0.02,
        percentile_threshold=0,
        slice_method='sharpest',
        similarity_metric='ncc',
        output_dir='outlier_pixels_masked',
        top_n_for_comparison=TOP_N_FOR_COMPARISON
    )
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()