#!/usr/bin/env python3
"""
Temporal Outlier Pixel Detection - Unified Analysis v2
=======================================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Version 2: Uses ALL segmented slices for calculations, sharpest for visualization.
"""

import os
import re
import json
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import warnings
from scipy import ndimage
from scipy.optimize import curve_fit
from collections import defaultdict
from itertools import combinations

try:
    from kneed import KneeLocator
    KNEELOCATOR_AVAILABLE = True
except ImportError:
    KNEELOCATOR_AVAILABLE = False
    print("Warning: kneed library not installed. Install with: pip install kneed")

warnings.filterwarnings('ignore')

__version__ = "4.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

# =============================================================================
# CONFIGURATION
# =============================================================================

SEGMENTATION_TYPES = ['A', 'B', 'C', 'D', 'E']
GENERATE_ALL_COMBINATIONS = True
MIN_COMBINATION_SIZE = 1
USE_KNEELOCATOR = True
KNEELOCATOR_SENSITIVITY = 1.0  # Higher = knee found lower = more pixels included
USE_EXPONENTIAL_FIT = False
TOP_N_FOR_COMPARISON = 7
VISUALIZATION_TOP_PERCENTILE = 2.0
SIMILARITY_METRIC = 'ncc'
OUTPUT_BASE_DIR = 'comparison_results'
SHOW_LABELS = True
CONNECT_PATIENTS = True

def generate_all_combinations(types, min_size=1):
    all_combos = []
    for r in range(min_size, len(types) + 1):
        for combo in combinations(types, r):
            all_combos.append(list(combo))
    return all_combos

def t1_recovery_model(tr, S0, T1):
    return S0 * (1 - np.exp(-tr / T1))

def t2_decay_model(te, S0, T2):
    return S0 * np.exp(-te / T2)

def fit_t1_curve(tr_values, intensities):
    try:
        p0 = [np.max(intensities), 500]
        bounds = ([0, 1], [np.inf, 5000])
        popt, _ = curve_fit(t1_recovery_model, tr_values, intensities, p0=p0, bounds=bounds, maxfev=5000)
        return t1_recovery_model(tr_values, *popt), popt
    except:
        return intensities, None

def fit_t2_curve(te_values, intensities):
    try:
        p0 = [intensities[0], 100]
        bounds = ([0, 1], [np.inf, 1000])
        popt, _ = curve_fit(t2_decay_model, te_values, intensities, p0=p0, bounds=bounds, maxfev=5000)
        return t2_decay_model(te_values, *popt), popt
    except:
        return intensities, None

def find_dissimilarity_threshold_with_plot(dissim_values, output_path=None, subject_id="", response_type="TR", sensitivity=1.0):
    if not KNEELOCATOR_AVAILABLE or len(dissim_values) < 3:
        return None, None
    sorted_values = np.sort(dissim_values)
    x = np.arange(len(sorted_values))
    try:
        kneedle = KneeLocator(x, sorted_values, curve='convex', direction='increasing', interp_method='interp1d', S=sensitivity)
        knee_index = kneedle.knee
        threshold = sorted_values[knee_index] if knee_index is not None else None
        if output_path is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(x, sorted_values, 'b-', lw=2, label='Sorted Dissimilarity')
            if knee_index is not None:
                ax.axvline(x=knee_index, color='red', ls='--', lw=2, label=f'Knee at index {knee_index}')
                ax.axhline(y=threshold, color='green', ls='--', lw=2, label=f'Threshold = {threshold:.4f}')
                ax.plot(knee_index, threshold, 'ro', ms=15, mec='black', mew=2, zorder=10)
                ax.fill_between(x, sorted_values, threshold, where=(sorted_values >= threshold), color='red', alpha=0.2, label='Selected pixels')
                n_selected = np.sum(sorted_values >= threshold)
                ax.set_title(f'{subject_id} - {response_type} KneeLocator (S={sensitivity})\nKnee at index {knee_index}, Threshold = {threshold:.4f}, Selected = {n_selected}/{len(sorted_values)} pixels', fontsize=12, fontweight='bold')
            else:
                ax.set_title(f'{subject_id} - {response_type} KneeLocator\nNo knee found - using all {len(sorted_values)} pixels', fontsize=12, fontweight='bold')
            ax.set_xlabel('Pixel Index (sorted by dissimilarity)', fontsize=11)
            ax.set_ylabel('Dissimilarity', fontsize=11)
            ax.legend(loc='lower right', fontsize=10)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
        return threshold, knee_index
    except Exception as e:
        print(f"    KneeLocator error: {e}")
        return None, None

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

def scan_available_masks_all_slices(mask_dir, condition, subject_folder, sequence, seg_types):
    """Scan and return ALL masks organized by slice and type."""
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

def get_sharpest_slice(data_4d, candidate_slices, timepoint=0):
    if not candidate_slices:
        return None
    if len(candidate_slices) == 1:
        return candidate_slices[0]
    best_slice, best_score = None, -np.inf
    for slice_idx in candidate_slices:
        slice_2d = data_4d[slice_idx, :, :, timepoint]
        laplacian = ndimage.laplace(slice_2d)
        score = np.var(laplacian)
        if score > best_score:
            best_score, best_slice = score, slice_idx
    return best_slice

def load_mask_for_slice(filepath, expected_shape):
    try:
        mask_nii = nib.load(filepath)
        mask_data = mask_nii.get_fdata()
        if mask_data.ndim == 4:
            mask_2d = mask_data[0, :, :, 0]
        elif mask_data.ndim == 3:
            mask_2d = mask_data[0, :, :]
        else:
            mask_2d = mask_data
        return mask_2d > 0
    except:
        return None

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

def calculate_normalized_cross_correlation(curve1, curve2):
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
        return calculate_normalized_cross_correlation(curve1, curve2)
    elif metric == 'cosine':
        return calculate_cosine_dissimilarity(curve1, curve2)
    raise ValueError(f"Unknown metric: {metric}")

def compute_dissimilarity_for_slice(data_slice, mask_2d, similarity_metric, use_exponential_fit, is_tr=True):
    """Compute dissimilarity values for a single slice. Returns list of dissimilarity values."""
    if is_tr:
        time_values = np.array([280, 320, 360, 400, 500, 600, 800, 1000, 1200, 2000])
        fit_func = fit_t1_curve
    else:
        time_values = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225])
        fit_func = fit_t2_curve
    
    height, width, n_timepoints = data_slice.shape
    if mask_2d is None or not mask_2d.any():
        return []
    
    analysis_coords = np.argwhere(mask_2d)
    
    if use_exponential_fit:
        fitted_slice = np.zeros_like(data_slice)
        for x, y in analysis_coords:
            fitted_curve, _ = fit_func(time_values, data_slice[x, y, :])
            fitted_slice[x, y, :] = fitted_curve
        working_slice = fitted_slice
    else:
        working_slice = data_slice
    
    dissim_list = []
    for x, y in analysis_coords:
        pixel_curve = working_slice[x, y, :]
        all_neighbors = get_8_neighbors(x, y, height, width)
        neighbors = [(nx, ny) for nx, ny in all_neighbors if mask_2d[nx, ny]]
        if len(neighbors) < 3:
            continue
        neighbor_curves = np.array([working_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
        dissim_list.append(pixel_dissim)
    
    return dissim_list

def analyze_subject_tr_multislice(t1_data, subject_id, masks_by_slice, seg_types, similarity_metric,
                                   use_kneelocator, top_n_for_comparison, use_exponential_fit,
                                   visualization_top_percentile, output_dir, sensitivity):
    """Analyze TR using ALL segmented slices. Visualization on sharpest slice only."""
    os.makedirs(output_dir, exist_ok=True)
    tr_values = np.array([280, 320, 360, 400, 500, 600, 800, 1000, 1200, 2000])
    
    # Collect all slices that have any of our seg_types
    all_slices_with_masks = list(masks_by_slice.keys())
    if not all_slices_with_masks:
        return 0, 0, False
    
    # Track how many slices are used per seg_type
    slices_per_type = defaultdict(list)
    for slice_idx, type_dict in masks_by_slice.items():
        for seg_type in type_dict.keys():
            if seg_type in seg_types:
                slices_per_type[seg_type].append(slice_idx)
    
    # Check if any type has multiple slices
    multi_slice_warning = any(len(slices) > 1 for slices in slices_per_type.values())
    
    # Compute dissimilarity for each slice/mask combination
    all_slice_averages = []
    
    for slice_idx in all_slices_with_masks:
        slice_data = t1_data[slice_idx, :, :, :]
        height, width = slice_data.shape[:2]
        
        # Combine masks for this slice
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice[slice_idx].items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if not combined_mask.any():
            continue
        
        dissim_values = compute_dissimilarity_for_slice(slice_data, combined_mask, similarity_metric, 
                                                         use_exponential_fit, is_tr=True)
        if not dissim_values:
            continue
        
        # Apply KneeLocator or top_n
        if use_kneelocator:
            sorted_vals = np.sort(dissim_values)
            x = np.arange(len(sorted_vals))
            try:
                kneedle = KneeLocator(x, sorted_vals, curve='convex', direction='increasing', 
                                      interp_method='interp1d', S=sensitivity)
                if kneedle.knee is not None:
                    threshold = sorted_vals[kneedle.knee]
                    selected = [d for d in dissim_values if d >= threshold]
                else:
                    selected = dissim_values
            except:
                selected = dissim_values
        else:
            sorted_vals = sorted(dissim_values, reverse=True)
            selected = sorted_vals[:min(top_n_for_comparison, len(sorted_vals))]
        
        if selected:
            slice_avg = np.mean(selected)
            all_slice_averages.append(slice_avg)
    
    if not all_slice_averages:
        return 0, 0, False
    
    # Final average across all slices
    final_avg = np.mean(all_slice_averages)
    total_slices_used = len(all_slice_averages)
    
    # Visualization on sharpest slice only
    sharpest_slice = get_sharpest_slice(t1_data, all_slices_with_masks)
    if sharpest_slice is not None:
        slice_data = t1_data[sharpest_slice, :, :, :]
        height, width = slice_data.shape[:2]
        
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice.get(sharpest_slice, {}).items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if combined_mask.any():
            dissim_list = []
            if use_exponential_fit:
                fitted_slice = np.zeros_like(slice_data)
                for x, y in np.argwhere(combined_mask):
                    fitted_curve, _ = fit_t1_curve(tr_values, slice_data[x, y, :])
                    fitted_slice[x, y, :] = fitted_curve
                working_slice = fitted_slice
            else:
                working_slice = slice_data
            
            for x, y in np.argwhere(combined_mask):
                pixel_curve = working_slice[x, y, :]
                neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                if len(neighbors) < 3:
                    continue
                neighbor_curves = np.array([working_slice[nx, ny, :] for nx, ny in neighbors])
                avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
                pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
                dissim_list.append((x, y, pixel_dissim))
            
            if dissim_list:
                dissim_list.sort(key=lambda item: item[2], reverse=True)
                all_dissim_values = [item[2] for item in dissim_list]
                
                # KneeLocator plot
                knee_plot_path = os.path.join(output_dir, f'{subject_id}_TR_kneelocator.png')
                find_dissimilarity_threshold_with_plot(all_dissim_values, knee_plot_path, subject_id, "TR", sensitivity)
                
                # Outlier visualization
                num_outliers = max(1, int(len(dissim_list) * (visualization_top_percentile / 100.0)))
                outlier_pixels_data = dissim_list[:num_outliers]
                
                outlier_mask = np.zeros((height, width), dtype=bool)
                for x, y, _ in outlier_pixels_data:
                    outlier_mask[x, y] = True
                
                first_image = slice_data[:, :, 0].copy()
                img_min, img_max = first_image.min(), first_image.max()
                normalized = (first_image - img_min) / (img_max - img_min) if img_max > img_min else first_image
                highlighted = np.stack([normalized] * 3, axis=-1)
                mask_boundary = combined_mask & ~ndimage.binary_erosion(combined_mask)
                highlighted[mask_boundary, 0] = 0.0
                highlighted[mask_boundary, 1] = 1.0
                highlighted[mask_boundary, 2] = 1.0
                highlighted[outlier_mask, 0] = 1.0
                highlighted[outlier_mask, 1] = 0.0
                highlighted[outlier_mask, 2] = 0.0
                
                plt.figure(figsize=(12, 12))
                plt.imshow(highlighted, origin='lower')
                warning_text = " [MULTI-SLICE]" if multi_slice_warning else ""
                plt.title(f'{subject_id} - TR Outliers{warning_text}\nSlice {sharpest_slice} (sharpest), Visualized: {num_outliers}')
                plt.axis('off')
                plt.savefig(os.path.join(output_dir, f'{subject_id}_TR_slice{sharpest_slice}_{similarity_metric}_outliers.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                # Individual pixel plots
                for idx, (x, y, pixel_dissim) in enumerate(outlier_pixels_data):
                    raw_curve = slice_data[x, y, :]
                    neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                    raw_neighbor_curves = np.array([slice_data[nx, ny, :] for nx, ny in neighbors])
                    avg_raw_neighbor = np.mean(raw_neighbor_curves, axis=0)
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(tr_values, raw_curve, 'r-o', lw=2, ms=8, label=f'Pixel ({x},{y}) - raw')
                    ax.plot(tr_values, avg_raw_neighbor, 'b--s', lw=2, ms=6, label='Avg neighbors - raw')
                    if use_exponential_fit:
                        ax.plot(tr_values, working_slice[x, y, :], 'r-', lw=1, alpha=0.5, label='Pixel - fitted')
                    ax.set_xlabel('TR (ms)', fontsize=11)
                    ax.set_ylabel('Intensity', fontsize=11)
                    ax.set_title(f'{subject_id} - TR Outlier ({x},{y}) - Rank #{idx+1}\n{similarity_metric.upper()}: {pixel_dissim:.4f}', fontsize=12, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'{subject_id}_TR_slice{sharpest_slice}_{similarity_metric}_pixel_{x}_{y}_rank{idx+1:02d}.png'), dpi=150)
                    plt.close()
    
    return final_avg, total_slices_used, multi_slice_warning

def analyze_subject_te_multislice(t2_data, subject_id, masks_by_slice, seg_types, similarity_metric,
                                   use_kneelocator, top_n_for_comparison, use_exponential_fit,
                                   visualization_top_percentile, output_dir, sensitivity):
    """Analyze TE using ALL segmented slices. Visualization on sharpest slice only."""
    os.makedirs(output_dir, exist_ok=True)
    te_values = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225])
    
    all_slices_with_masks = list(masks_by_slice.keys())
    if not all_slices_with_masks:
        return 0, 0, False
    
    slices_per_type = defaultdict(list)
    for slice_idx, type_dict in masks_by_slice.items():
        for seg_type in type_dict.keys():
            if seg_type in seg_types:
                slices_per_type[seg_type].append(slice_idx)
    
    multi_slice_warning = any(len(slices) > 1 for slices in slices_per_type.values())
    
    all_slice_averages = []
    
    for slice_idx in all_slices_with_masks:
        slice_data = t2_data[slice_idx, :, :, :]
        height, width = slice_data.shape[:2]
        
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice[slice_idx].items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if not combined_mask.any():
            continue
        
        dissim_values = compute_dissimilarity_for_slice(slice_data, combined_mask, similarity_metric,
                                                         use_exponential_fit, is_tr=False)
        if not dissim_values:
            continue
        
        if use_kneelocator:
            sorted_vals = np.sort(dissim_values)
            x = np.arange(len(sorted_vals))
            try:
                kneedle = KneeLocator(x, sorted_vals, curve='convex', direction='increasing',
                                      interp_method='interp1d', S=sensitivity)
                if kneedle.knee is not None:
                    threshold = sorted_vals[kneedle.knee]
                    selected = [d for d in dissim_values if d >= threshold]
                else:
                    selected = dissim_values
            except:
                selected = dissim_values
        else:
            sorted_vals = sorted(dissim_values, reverse=True)
            selected = sorted_vals[:min(top_n_for_comparison, len(sorted_vals))]
        
        if selected:
            slice_avg = np.mean(selected)
            all_slice_averages.append(slice_avg)
    
    if not all_slice_averages:
        return 0, 0, False
    
    final_avg = np.mean(all_slice_averages)
    total_slices_used = len(all_slice_averages)
    
    # Visualization on sharpest slice only
    sharpest_slice = get_sharpest_slice(t2_data, all_slices_with_masks)
    if sharpest_slice is not None:
        slice_data = t2_data[sharpest_slice, :, :, :]
        height, width = slice_data.shape[:2]
        
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice.get(sharpest_slice, {}).items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if combined_mask.any():
            dissim_list = []
            if use_exponential_fit:
                fitted_slice = np.zeros_like(slice_data)
                for x, y in np.argwhere(combined_mask):
                    fitted_curve, _ = fit_t2_curve(te_values, slice_data[x, y, :])
                    fitted_slice[x, y, :] = fitted_curve
                working_slice = fitted_slice
            else:
                working_slice = slice_data
            
            for x, y in np.argwhere(combined_mask):
                pixel_curve = working_slice[x, y, :]
                neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                if len(neighbors) < 3:
                    continue
                neighbor_curves = np.array([working_slice[nx, ny, :] for nx, ny in neighbors])
                avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
                pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
                dissim_list.append((x, y, pixel_dissim))
            
            if dissim_list:
                dissim_list.sort(key=lambda item: item[2], reverse=True)
                all_dissim_values = [item[2] for item in dissim_list]
                
                knee_plot_path = os.path.join(output_dir, f'{subject_id}_TE_kneelocator.png')
                find_dissimilarity_threshold_with_plot(all_dissim_values, knee_plot_path, subject_id, "TE", sensitivity)
                
                num_outliers = max(1, int(len(dissim_list) * (visualization_top_percentile / 100.0)))
                outlier_pixels_data = dissim_list[:num_outliers]
                
                outlier_mask = np.zeros((height, width), dtype=bool)
                for x, y, _ in outlier_pixels_data:
                    outlier_mask[x, y] = True
                
                first_image = slice_data[:, :, 0].copy()
                img_min, img_max = first_image.min(), first_image.max()
                normalized = (first_image - img_min) / (img_max - img_min) if img_max > img_min else first_image
                highlighted = np.stack([normalized] * 3, axis=-1)
                mask_boundary = combined_mask & ~ndimage.binary_erosion(combined_mask)
                highlighted[mask_boundary, 0] = 0.0
                highlighted[mask_boundary, 1] = 1.0
                highlighted[mask_boundary, 2] = 1.0
                highlighted[outlier_mask, 0] = 1.0
                highlighted[outlier_mask, 1] = 0.0
                highlighted[outlier_mask, 2] = 0.0
                
                plt.figure(figsize=(12, 12))
                plt.imshow(highlighted, origin='lower')
                warning_text = " [MULTI-SLICE]" if multi_slice_warning else ""
                plt.title(f'{subject_id} - TE Outliers{warning_text}\nSlice {sharpest_slice} (sharpest), Visualized: {num_outliers}')
                plt.axis('off')
                plt.savefig(os.path.join(output_dir, f'{subject_id}_TE_slice{sharpest_slice}_{similarity_metric}_outliers.png'), dpi=150, bbox_inches='tight')
                plt.close()
                
                for idx, (x, y, pixel_dissim) in enumerate(outlier_pixels_data):
                    raw_curve = slice_data[x, y, :]
                    neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                    raw_neighbor_curves = np.array([slice_data[nx, ny, :] for nx, ny in neighbors])
                    avg_raw_neighbor = np.mean(raw_neighbor_curves, axis=0)
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(te_values, raw_curve, 'r-o', lw=2, ms=8, label=f'Pixel ({x},{y}) - raw')
                    ax.plot(te_values, avg_raw_neighbor, 'b--s', lw=2, ms=6, label='Avg neighbors - raw')
                    if use_exponential_fit:
                        ax.plot(te_values, working_slice[x, y, :], 'r-', lw=1, alpha=0.5, label='Pixel - fitted')
                    ax.set_xlabel('TE (ms)', fontsize=11)
                    ax.set_ylabel('Intensity', fontsize=11)
                    ax.set_title(f'{subject_id} - TE Outlier ({x},{y}) - Rank #{idx+1}\n{similarity_metric.upper()}: {pixel_dissim:.4f}', fontsize=12, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'{subject_id}_TE_slice{sharpest_slice}_{similarity_metric}_pixel_{x}_{y}_rank{idx+1:02d}.png'), dpi=150)
                    plt.close()
    
    return final_avg, total_slices_used, multi_slice_warning

def analyze_combination(dataset, seg_types, mask_dir, similarity_metric,
                        use_kneelocator, top_n_for_comparison, use_exponential_fit,
                        visualization_top_percentile, output_dir, sensitivity):
    results = {}
    for subject_id, data in dataset.subject_data.items():
        if data['t1'] is None or data['t2'] is None:
            continue
        parts = subject_id.split('_')
        label, subject_folder = parts[0], parts[1]
        condition = 'Healthy' if label == 'H' else 'Osteoporosis'
        
        t1_masks = scan_available_masks_all_slices(mask_dir, condition, subject_folder, 'fse_t1', seg_types)
        t2_masks = scan_available_masks_all_slices(mask_dir, condition, subject_folder, 'fse_t2', seg_types)
        
        if not t1_masks or not t2_masks:
            continue
        
        print(f"    Processing {subject_id}...")
        
        tr_avg, tr_slices, tr_warning = analyze_subject_tr_multislice(
            data['t1'], subject_id, t1_masks, seg_types, similarity_metric,
            use_kneelocator, top_n_for_comparison, use_exponential_fit,
            visualization_top_percentile, output_dir, sensitivity)
        
        te_avg, te_slices, te_warning = analyze_subject_te_multislice(
            data['t2'], subject_id, t2_masks, seg_types, similarity_metric,
            use_kneelocator, top_n_for_comparison, use_exponential_fit,
            visualization_top_percentile, output_dir, sensitivity)
        
        results[subject_id] = {
            'label': data['label'],
            'tr_avg_dissimilarity': tr_avg,
            'te_avg_dissimilarity': te_avg,
            'tr_slices_used': tr_slices,
            'te_slices_used': te_slices,
            'tr_multi_slice': tr_warning,
            'te_multi_slice': te_warning,
        }
    return results

def results_to_json_data(results, seg_types, similarity_metric, use_kneelocator, use_exponential_fit):
    h_tr, o_tr, h_te, o_te = [], [], [], []
    h_ids, o_ids = [], []
    h_tr_warn, o_tr_warn, h_te_warn, o_te_warn = [], [], [], []
    for sid, info in results.items():
        numeric_id = sid.split('_')[1].lstrip('0') or '0'
        if info['label'] == 'H':
            h_tr.append(info['tr_avg_dissimilarity'])
            h_te.append(info['te_avg_dissimilarity'])
            h_ids.append(numeric_id)
            h_tr_warn.append(info['tr_multi_slice'])
            h_te_warn.append(info['te_multi_slice'])
        else:
            o_tr.append(info['tr_avg_dissimilarity'])
            o_te.append(info['te_avg_dissimilarity'])
            o_ids.append(numeric_id)
            o_tr_warn.append(info['tr_multi_slice'])
            o_te_warn.append(info['te_multi_slice'])
    return {
        'metric': similarity_metric,
        'use_kneelocator': use_kneelocator,
        'use_exponential_fit': use_exponential_fit,
        'seg_types': sorted(seg_types),
        'healthy': {'ids': h_ids, 'tr_values': h_tr, 'te_values': h_te, 'tr_multi_slice': h_tr_warn, 'te_multi_slice': h_te_warn},
        'osteoporosis': {'ids': o_ids, 'tr_values': o_tr, 'te_values': o_te, 'tr_multi_slice': o_tr_warn, 'te_multi_slice': o_te_warn}
    }

def create_comparison_plot(data_list, output_path, response_type='TR', show_labels=False, connect_patients=True):
    n_plots = len(data_list)
    if n_plots == 0:
        return
    value_key = 'tr_values' if response_type == 'TR' else 'te_values'
    warn_key = 'tr_multi_slice' if response_type == 'TR' else 'te_multi_slice'
    
    all_values = []
    for data in data_list:
        all_values.extend(data['healthy'][value_key])
        all_values.extend(data['osteoporosis'][value_key])
    if not all_values:
        return
    
    y_min, y_max = min(all_values), max(all_values)
    y_margin = (y_max - y_min) * 0.15
    y_min -= y_margin
    y_max += y_margin
    
    fig_width = max(6, 4 * n_plots)
    fig, axes = plt.subplots(1, n_plots, figsize=(fig_width, 8), sharey=True)
    if n_plots == 1:
        axes = [axes]
    np.random.seed(42)
    patient_positions_h, patient_positions_o = {}, {}
    
    for idx, (ax, data) in enumerate(zip(axes, data_list)):
        seg_types_str = ''.join(sorted(data['seg_types']))
        h_ids = data['healthy']['ids']
        h_values = data['healthy'][value_key]
        h_warns = data['healthy'].get(warn_key, [False]*len(h_ids))
        o_ids = data['osteoporosis']['ids']
        o_values = data['osteoporosis'][value_key]
        o_warns = data['osteoporosis'].get(warn_key, [False]*len(o_ids))
        
        h_x = np.random.normal(0, 0.06, len(h_values))
        o_x = np.random.normal(1, 0.06, len(o_values))
        
        for pid, x, y in zip(h_ids, h_x, h_values):
            if pid not in patient_positions_h:
                patient_positions_h[pid] = []
            patient_positions_h[pid].append((idx, x, y))
        for pid, x, y in zip(o_ids, o_x, o_values):
            if pid not in patient_positions_o:
                patient_positions_o[pid] = []
            patient_positions_o[pid].append((idx, x, y))
        
        ax.plot(h_x, h_values, 'o', color='#00FF00', ms=12, mec='black', mew=2, label=f'Healthy (n={len(h_values)})', zorder=10)
        ax.plot(o_x, o_values, 's', color='#FF0000', ms=12, mec='black', mew=2, label=f'Osteoporosis (n={len(o_values)})', zorder=10)
        
        # Add labels and asterisks for multi-slice warnings
        if show_labels:
            for x, y, label, warn in zip(h_x, h_values, h_ids, h_warns):
                text = f"{label}*" if warn else label
                fontsize = 10 if warn else 8
                color = 'darkgreen' if warn else 'black'
                ax.annotate(text, (x, y), xytext=(4, 4), textcoords='offset points', 
                           fontsize=fontsize, fontweight='bold', color=color)
            for x, y, label, warn in zip(o_x, o_values, o_ids, o_warns):
                text = f"{label}*" if warn else label
                fontsize = 10 if warn else 8
                color = 'darkred' if warn else 'black'
                ax.annotate(text, (x, y), xytext=(4, 4), textcoords='offset points',
                           fontsize=fontsize, fontweight='bold', color=color)
        else:
            # Even without labels, show asterisk for warnings
            for x, y, warn in zip(h_x, h_values, h_warns):
                if warn:
                    ax.annotate('*', (x, y), xytext=(2, 2), textcoords='offset points',
                               fontsize=16, fontweight='bold', color='darkgreen')
            for x, y, warn in zip(o_x, o_values, o_warns):
                if warn:
                    ax.annotate('*', (x, y), xytext=(2, 2), textcoords='offset points',
                               fontsize=16, fontweight='bold', color='darkred')
        
        if h_values:
            h_mean, h_std = np.mean(h_values), np.std(h_values)
            ax.fill_between([-0.2, 0.2], h_mean - h_std, h_mean + h_std, color='green', alpha=0.15)
            ax.axhline(h_mean, xmin=0, xmax=0.4, color='green', lw=2, ls='--', alpha=0.5)
        if o_values:
            o_mean, o_std = np.mean(o_values), np.std(o_values)
            ax.fill_between([0.8, 1.2], o_mean - o_std, o_mean + o_std, color='red', alpha=0.15)
            ax.axhline(o_mean, xmin=0.6, xmax=1.0, color='red', lw=2, ls='--', alpha=0.5)
        
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['H', 'O'], fontsize=11, fontweight='bold')
        ax.set_title(f'{seg_types_str}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        if idx == 0:
            ax.legend(fontsize=9, loc='lower right')
            ax.set_ylabel(f'Avg Dissimilarity', fontsize=12, fontweight='bold')
    
    if connect_patients and n_plots > 1:
        for pid, positions in patient_positions_h.items():
            if len(positions) > 1:
                positions.sort(key=lambda p: p[0])
                for i in range(len(positions) - 1):
                    panel1, x1, y1 = positions[i]
                    panel2, x2, y2 = positions[i + 1]
                    con = plt.matplotlib.patches.ConnectionPatch(xyA=(x1, y1), xyB=(x2, y2), coordsA="data", coordsB="data",
                                                                  axesA=axes[panel1], axesB=axes[panel2], color='green', alpha=0.3, lw=1, zorder=1)
                    fig.add_artist(con)
        for pid, positions in patient_positions_o.items():
            if len(positions) > 1:
                positions.sort(key=lambda p: p[0])
                for i in range(len(positions) - 1):
                    panel1, x1, y1 = positions[i]
                    panel2, x2, y2 = positions[i + 1]
                    con = plt.matplotlib.patches.ConnectionPatch(xyA=(x1, y1), xyB=(x2, y2), coordsA="data", coordsB="data",
                                                                  axesA=axes[panel1], axesB=axes[panel2], color='red', alpha=0.3, lw=1, zorder=1)
                    fig.add_artist(con)
    
    # Add footnote about asterisks
    fig.text(0.5, -0.02, '* = averaged across multiple slices', ha='center', fontsize=10, style='italic')
    
    fig.suptitle(f'{response_type} Response Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

def main():
    print("="*70)
    print("TEMPORAL OUTLIER PIXEL DETECTION - UNIFIED ANALYSIS v2")
    print(f"Version {__version__} - {__copyright__}")
    print("="*70)
    print("NEW: Uses ALL segmented slices for calculations")
    
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    print("\nLoading NIfTI data...")
    dataset = load_data_from_directory('Data')
    print(f"Loaded {len(dataset.subjects)} files")
    complete_subjects = sum(1 for sid, data in dataset.subject_data.items() if data['t1'] is not None and data['t2'] is not None)
    print(f"Subjects with T1 and T2: {complete_subjects}")
    
    if GENERATE_ALL_COMBINATIONS:
        combinations_to_test = generate_all_combinations(SEGMENTATION_TYPES, MIN_COMBINATION_SIZE)
    else:
        combinations_to_test = [SEGMENTATION_TYPES]
    
    print(f"\nWill analyze {len(combinations_to_test)} combination(s)")
    print(f"\nSettings:")
    print(f"  Similarity metric: {SIMILARITY_METRIC}")
    print(f"  Use KneeLocator: {USE_KNEELOCATOR} (S={KNEELOCATOR_SENSITIVITY})")
    print(f"  Use Exponential Fit: {USE_EXPONENTIAL_FIT}")
    print(f"  Visualization top percentile: {VISUALIZATION_TOP_PERCENTILE}%")
    
    all_json_data = []
    
    for combo_idx, seg_types in enumerate(combinations_to_test):
        combo_str = ''.join(sorted(seg_types))
        combo_output_dir = os.path.join(OUTPUT_BASE_DIR, combo_str)
        os.makedirs(combo_output_dir, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"[{combo_idx+1}/{len(combinations_to_test)}] Analyzing: {combo_str}")
        print(f"{'='*70}")
        
        results = analyze_combination(dataset, seg_types, 'Data_s', SIMILARITY_METRIC,
                                       USE_KNEELOCATOR, TOP_N_FOR_COMPARISON, USE_EXPONENTIAL_FIT,
                                       VISUALIZATION_TOP_PERCENTILE, combo_output_dir, KNEELOCATOR_SENSITIVITY)
        
        if not results:
            print(f"  No results")
            continue
        
        print(f"  Processed {len(results)} subjects")
        
        json_data = results_to_json_data(results, seg_types, SIMILARITY_METRIC, USE_KNEELOCATOR, USE_EXPONENTIAL_FIT)
        all_json_data.append(json_data)
        
        json_path = os.path.join(combo_output_dir, f'dissimilarity_{SIMILARITY_METRIC}_{combo_str}.json')
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"  Saved: {json_path}")
    
    if all_json_data:
        print(f"\n{'='*70}")
        print("Generating comparison plots...")
        print(f"{'='*70}")
        
        create_comparison_plot(all_json_data, os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_TR.png'), 'TR', SHOW_LABELS, CONNECT_PATIENTS)
        create_comparison_plot(all_json_data, os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_TE.png'), 'TE', SHOW_LABELS, CONNECT_PATIENTS)
    
    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()
