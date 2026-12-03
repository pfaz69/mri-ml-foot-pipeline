#!/usr/bin/env python3
"""
Temporal Outlier Pixel Detection - NCC Analysis v5
===================================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Version 5: Simplified - removed KneeLocator and exponential fit.
Uses ALL segmented slices for calculations, sharpest for visualization.
Modular structure with ratio support.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import warnings
from scipy import ndimage
from collections import defaultdict

from data_loading import (
    NIfTIDataset, load_data_from_directory, scan_available_masks_all_slices,
    load_mask_for_slice, get_sharpest_slice, generate_all_combinations, get_8_neighbors
)
from plotting import create_comparison_plot, compute_ratio_data

warnings.filterwarnings('ignore')

__version__ = "5.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

# =============================================================================
# CONFIGURATION
# =============================================================================

SEGMENTATION_TYPES = ['A', 'D']
SEGMENTATION_DIV = ['E']  # e.g., ['E'] to compute ratios A/E, B/E, etc.
GENERATE_RECIPROCALS = False  # If True, also generate E/A, E/B, etc.
GENERATE_ALL_COMBINATIONS = True
MIN_COMBINATION_SIZE = 1
TOP_N_FOR_COMPARISON = 70000000
VISUALIZATION_TOP_PERCENTILE = 0.02
SIMILARITY_METRIC = 'mse'# 'ncc'  # 'ncc', 'mse', or 'cosine'
OUTPUT_BASE_DIR = 'comparison_results_' + SIMILARITY_METRIC
SHOW_LABELS = True
CONNECT_PATIENTS = True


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


def calculate_dissimilarity(curve1, curve2, metric='ncc'):
    if metric == 'mse':
        return calculate_mse(curve1, curve2)
    elif metric == 'ncc':
        return calculate_normalized_cross_correlation(curve1, curve2)
    elif metric == 'cosine':
        return calculate_cosine_dissimilarity(curve1, curve2)
    raise ValueError(f"Unknown metric: {metric}")


def compute_dissimilarity_for_slice(data_slice, mask_2d, similarity_metric):
    """Compute dissimilarity values for a single slice. Returns list of dissimilarity values."""
    height, width, n_timepoints = data_slice.shape
    if mask_2d is None or not mask_2d.any():
        return []
    
    analysis_coords = np.argwhere(mask_2d)
    
    dissim_list = []
    for x, y in analysis_coords:
        pixel_curve = data_slice[x, y, :]
        all_neighbors = get_8_neighbors(x, y, height, width)
        neighbors = [(nx, ny) for nx, ny in all_neighbors if mask_2d[nx, ny]]
        if len(neighbors) < 3: # This is a bit of a magic number, but sensible
            continue
        neighbor_curves = np.array([data_slice[nx, ny, :] for nx, ny in neighbors])
        avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
        pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
        dissim_list.append(pixel_dissim)
    
    return dissim_list


def analyze_subject_multislice(data_4d, subject_id, masks_by_slice, seg_types, similarity_metric,
                                top_n_for_comparison, visualization_top_percentile, output_dir, 
                                response_type, time_values):
    """Analyze using ALL segmented slices. Visualization on sharpest slice only."""
    os.makedirs(output_dir, exist_ok=True)
    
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
        slice_data = data_4d[slice_idx, :, :, :]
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
        
        dissim_values = compute_dissimilarity_for_slice(slice_data, combined_mask, similarity_metric)
        if not dissim_values:
            continue
        
        # Select top N dissimilarity values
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
    sharpest_slice = get_sharpest_slice(data_4d, all_slices_with_masks)
    if sharpest_slice is not None:
        slice_data = data_4d[sharpest_slice, :, :, :]
        height, width = slice_data.shape[:2]
        
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice.get(sharpest_slice, {}).items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if combined_mask.any():
            dissim_list = []
            
            for x, y in np.argwhere(combined_mask):
                pixel_curve = slice_data[x, y, :]
                neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                if len(neighbors) < 3:
                    continue
                neighbor_curves = np.array([slice_data[nx, ny, :] for nx, ny in neighbors])
                avg_neighbor_curve = np.mean(neighbor_curves, axis=0)
                pixel_dissim = calculate_dissimilarity(pixel_curve, avg_neighbor_curve, similarity_metric)
                dissim_list.append((x, y, pixel_dissim))
            
            if dissim_list:
                dissim_list.sort(key=lambda item: item[2], reverse=True)
                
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
                plt.title(f'{subject_id} - {response_type} Outliers{warning_text}\n'
                         f'Slice {sharpest_slice} (sharpest), Visualized: {num_outliers}')
                plt.axis('off')
                plt.savefig(os.path.join(output_dir, f'{subject_id}_{response_type}_slice{sharpest_slice}_{similarity_metric}_outliers.png'), 
                           dpi=150, bbox_inches='tight')
                plt.close()
                
                # Individual pixel plots
                for idx, (x, y, pixel_dissim) in enumerate(outlier_pixels_data):
                    raw_curve = slice_data[x, y, :]
                    neighbors = [(nx, ny) for nx, ny in get_8_neighbors(x, y, height, width) if combined_mask[nx, ny]]
                    raw_neighbor_curves = np.array([slice_data[nx, ny, :] for nx, ny in neighbors])
                    avg_raw_neighbor = np.mean(raw_neighbor_curves, axis=0)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.plot(time_values, raw_curve, 'r-o', lw=2, ms=8, label=f'Pixel ({x},{y})')
                    ax.plot(time_values, avg_raw_neighbor, 'b--s', lw=2, ms=6, label='Avg neighbors')
                    ax.set_xlabel(f'{response_type} (ms)', fontsize=11)
                    ax.set_ylabel('Intensity', fontsize=11)
                    ax.set_title(f'{subject_id} - {response_type} Outlier ({x},{y}) - Rank #{idx+1}\n'
                                f'{similarity_metric.upper()}: {pixel_dissim:.4f}', fontsize=12, fontweight='bold')
                    ax.legend(fontsize=10)
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'{subject_id}_{response_type}_slice{sharpest_slice}_{similarity_metric}_pixel_{x}_{y}_rank{idx+1:02d}.png'), 
                               dpi=150)
                    plt.close()
    
    return final_avg, total_slices_used, multi_slice_warning


def analyze_combination(dataset, seg_types, mask_dir, similarity_metric,
                        top_n_for_comparison, visualization_top_percentile, output_dir):
    tr_values = np.array([280, 320, 360, 400, 500, 600, 800, 1000, 1200, 2000])
    te_values = np.array([25, 50, 75, 100, 125, 150, 175, 200, 225])
    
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
        
        tr_avg, tr_slices, tr_warning = analyze_subject_multislice(
            data['t1'], subject_id, t1_masks, seg_types, similarity_metric,
            top_n_for_comparison, visualization_top_percentile, output_dir, "TR", tr_values)
        
        te_avg, te_slices, te_warning = analyze_subject_multislice(
            data['t2'], subject_id, t2_masks, seg_types, similarity_metric,
            top_n_for_comparison, visualization_top_percentile, output_dir, "TE", te_values)
        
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


def results_to_json_data(results, seg_types, similarity_metric):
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
        'seg_types': sorted(seg_types),
        'healthy': {'ids': h_ids, 'tr_values': h_tr, 'te_values': h_te, 
                    'tr_multi_slice': h_tr_warn, 'te_multi_slice': h_te_warn},
        'osteoporosis': {'ids': o_ids, 'tr_values': o_tr, 'te_values': o_te, 
                         'tr_multi_slice': o_tr_warn, 'te_multi_slice': o_te_warn}
    }


def main():
    print("="*70)
    print("TEMPORAL OUTLIER PIXEL DETECTION - NCC ANALYSIS v5")
    print(f"Version {__version__} - {__copyright__}")
    print("="*70)
    print("Uses ALL segmented slices for calculations")
    
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    print("\nLoading NIfTI data...")
    dataset = load_data_from_directory('Data')
    print(f"Loaded {len(dataset.subjects)} files")
    complete_subjects = sum(1 for sid, data in dataset.subject_data.items() 
                           if data['t1'] is not None and data['t2'] is not None)
    print(f"Subjects with T1 and T2: {complete_subjects}")
    
    # Determine all segmentation types needed (including divisors)
    all_seg_types = list(set(SEGMENTATION_TYPES) | set(SEGMENTATION_DIV))
    
    if GENERATE_ALL_COMBINATIONS:
        combinations_to_test = generate_all_combinations(SEGMENTATION_TYPES, MIN_COMBINATION_SIZE)
    else:
        combinations_to_test = [SEGMENTATION_TYPES]
    
    # Add divisor combinations if not already present
    for div_type in SEGMENTATION_DIV:
        if [div_type] not in combinations_to_test:
            combinations_to_test.append([div_type])
    
    print(f"\nWill analyze {len(combinations_to_test)} combination(s)")
    print(f"\nSettings:")
    print(f"  Similarity metric: {SIMILARITY_METRIC}")
    print(f"  Top N for comparison: {TOP_N_FOR_COMPARISON}")
    print(f"  Visualization top percentile: {VISUALIZATION_TOP_PERCENTILE}%")
    if SEGMENTATION_DIV:
        print(f"  Ratio divisors: {SEGMENTATION_DIV}")
        print(f"  Generate reciprocals: {GENERATE_RECIPROCALS}")
    
    all_json_data = []
    json_data_by_combo = {}
    
    for combo_idx, seg_types in enumerate(combinations_to_test):
        combo_str = ''.join(sorted(seg_types))
        combo_output_dir = os.path.join(OUTPUT_BASE_DIR, combo_str)
        os.makedirs(combo_output_dir, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"[{combo_idx+1}/{len(combinations_to_test)}] Analyzing: {combo_str}")
        print(f"{'='*70}")
        
        results = analyze_combination(dataset, seg_types, 'Data_s', SIMILARITY_METRIC,
                                       TOP_N_FOR_COMPARISON, VISUALIZATION_TOP_PERCENTILE, combo_output_dir)
        
        if not results:
            print(f"  No results")
            continue
        
        print(f"  Processed {len(results)} subjects")
        
        json_data = results_to_json_data(results, seg_types, SIMILARITY_METRIC)
        all_json_data.append(json_data)
        json_data_by_combo[combo_str] = json_data
        
        json_path = os.path.join(combo_output_dir, f'dissimilarity_{SIMILARITY_METRIC}_{combo_str}.json')
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"  Saved: {json_path}")
    
    if all_json_data:
        print(f"\n{'='*70}")
        print("Generating comparison plots...")
        print(f"{'='*70}")
        
        create_comparison_plot(all_json_data, 
                              os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_TR.png'), 
                              'TR', SHOW_LABELS, CONNECT_PATIENTS, 'Avg Dissimilarity')
        create_comparison_plot(all_json_data, 
                              os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_TE.png'), 
                              'TE', SHOW_LABELS, CONNECT_PATIENTS, 'Avg Dissimilarity')
        
        # Generate ratio plots if divisors specified
        if SEGMENTATION_DIV:
            for div_type in SEGMENTATION_DIV:
                div_str = ''.join(sorted([div_type]))
                if div_str not in json_data_by_combo:
                    print(f"  Warning: Divisor {div_type} not found in results, skipping ratios")
                    continue
                
                denominator_data = json_data_by_combo[div_str]
                ratio_data = compute_ratio_data(all_json_data, denominator_data, GENERATE_RECIPROCALS)
                
                if ratio_data:
                    print(f"\nGenerating ratio plots (divisor: {div_type})...")
                    create_comparison_plot(ratio_data, 
                                          os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_ratios_{div_type}_TR.png'),
                                          'TR', SHOW_LABELS, CONNECT_PATIENTS, f'Dissimilarity Ratio (÷{div_type})')
                    create_comparison_plot(ratio_data, 
                                          os.path.join(OUTPUT_BASE_DIR, f'comparison_{SIMILARITY_METRIC}_ratios_{div_type}_TE.png'),
                                          'TE', SHOW_LABELS, CONNECT_PATIENTS, f'Dissimilarity Ratio (÷{div_type})')
                    
                    # Save ratio data to JSON
                    ratio_json_path = os.path.join(OUTPUT_BASE_DIR, f'{SIMILARITY_METRIC}_ratios_{div_type}.json')
                    with open(ratio_json_path, 'w') as f:
                        json.dump(ratio_data, f, indent=2)
                    print(f"  Saved: {ratio_json_path}")
    
    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
