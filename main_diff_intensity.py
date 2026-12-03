#!/usr/bin/env python3
"""
Local Difference Analysis - Unified v2 (First Timepoint Only)
==============================================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Computes |pixel_intensity - mean_8_neighbors| for first timepoint.
Uses ALL segmented slices for calculations.
Version 2: Modular structure with ratio support. Simplified pixel selection.
"""

import os
import json
import numpy as np
import warnings
from collections import defaultdict

from data_loading import (
    load_data_from_directory, scan_available_masks_all_slices,
    load_mask_for_slice, generate_all_combinations, get_8_neighbors
)
from plotting import create_comparison_plot, compute_ratio_data

warnings.filterwarnings('ignore')

__version__ = "2.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

# =============================================================================
# CONFIGURATION
# =============================================================================

SEGMENTATION_TYPES = ['A','D']
SEGMENTATION_DIV =  ['E']  # e.g., ['E'] to compute ratios A/E, B/E, etc.
GENERATE_RECIPROCALS = False  # If True, also generate E/A, E/B, etc.
GENERATE_ALL_COMBINATIONS = True
MIN_COMBINATION_SIZE = 1
TOP_N_FOR_COMPARISON = 70000000  # Number of top local diff pixels to average
OUTPUT_BASE_DIR = 'local_diff_comparison'
SHOW_LABELS = True
CONNECT_PATIENTS = True


def compute_local_diff_for_slice(first_image, mask_2d):
    """Compute |pixel - mean_neighbors| for all pixels in mask."""
    height, width = first_image.shape
    diff_list = []
    
    for x, y in np.argwhere(mask_2d):
        neighbors = get_8_neighbors(x, y, height, width)
        # Only consider neighbors within mask
        valid_neighbors = [(nx, ny) for nx, ny in neighbors if mask_2d[nx, ny]]
        if len(valid_neighbors) < 3:
            continue
        
        pixel_val = first_image[x, y]
        neighbor_vals = [first_image[nx, ny] for nx, ny in valid_neighbors]
        mean_neighbor = np.mean(neighbor_vals)
        local_diff = abs(pixel_val - mean_neighbor)
        
        diff_list.append(local_diff)
    
    return diff_list


def analyze_local_diff_multislice(data_4d, subject_id, masks_by_slice, seg_types,
                                   top_n_for_comparison, output_dir, response_type):
    """Analyze local difference using ALL segmented slices."""
    os.makedirs(output_dir, exist_ok=True)
    
    all_slices = list(masks_by_slice.keys())
    if not all_slices:
        return 0, 0, False
    
    # Check for multi-slice per type
    slices_per_type = defaultdict(list)
    for slice_idx, type_dict in masks_by_slice.items():
        for seg_type in type_dict.keys():
            if seg_type in seg_types:
                slices_per_type[seg_type].append(slice_idx)
    multi_slice_warning = any(len(slices) > 1 for slices in slices_per_type.values())
    
    # Compute local diff for each slice
    all_slice_averages = []
    
    for slice_idx in all_slices:
        first_image = data_4d[slice_idx, :, :, 0]
        height, width = first_image.shape
        
        combined_mask = np.zeros((height, width), dtype=bool)
        for seg_type, filepath in masks_by_slice[slice_idx].items():
            if seg_type in seg_types:
                mask = load_mask_for_slice(filepath, (height, width))
                if mask is not None:
                    combined_mask |= mask
        
        if not combined_mask.any():
            continue
        
        diff_values = compute_local_diff_for_slice(first_image, combined_mask)
        
        if not diff_values:
            continue
        
        # Select top N local difference values
        sorted_vals = sorted(diff_values, reverse=True)
        selected = sorted_vals[:min(top_n_for_comparison, len(sorted_vals))]
        
        if selected:
            all_slice_averages.append(np.mean(selected))
    
    if not all_slice_averages:
        return 0, 0, False
    
    final_avg = np.mean(all_slice_averages)
    
    return final_avg, len(all_slice_averages), multi_slice_warning


def analyze_combination(dataset, seg_types, mask_dir, top_n_for_comparison, output_dir):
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
        
        tr_avg, tr_slices, tr_warn = analyze_local_diff_multislice(
            data['t1'], subject_id, t1_masks, seg_types, top_n_for_comparison, output_dir, "TR")
        te_avg, te_slices, te_warn = analyze_local_diff_multislice(
            data['t2'], subject_id, t2_masks, seg_types, top_n_for_comparison, output_dir, "TE")
        
        results[subject_id] = {
            'label': data['label'],
            'tr_avg_local_diff': tr_avg,
            'te_avg_local_diff': te_avg,
            'tr_multi_slice': tr_warn,
            'te_multi_slice': te_warn,
        }
    return results


def results_to_json_data(results, seg_types):
    h_tr, o_tr, h_te, o_te = [], [], [], []
    h_ids, o_ids = [], []
    h_tr_warn, o_tr_warn, h_te_warn, o_te_warn = [], [], [], []
    for sid, info in results.items():
        numeric_id = sid.split('_')[1].lstrip('0') or '0'
        if info['label'] == 'H':
            h_tr.append(info['tr_avg_local_diff'])
            h_te.append(info['te_avg_local_diff'])
            h_ids.append(numeric_id)
            h_tr_warn.append(info['tr_multi_slice'])
            h_te_warn.append(info['te_multi_slice'])
        else:
            o_tr.append(info['tr_avg_local_diff'])
            o_te.append(info['te_avg_local_diff'])
            o_ids.append(numeric_id)
            o_tr_warn.append(info['tr_multi_slice'])
            o_te_warn.append(info['te_multi_slice'])
    return {
        'metric': 'local_diff',
        'seg_types': sorted(seg_types),
        'healthy': {'ids': h_ids, 'tr_values': h_tr, 'te_values': h_te, 
                    'tr_multi_slice': h_tr_warn, 'te_multi_slice': h_te_warn},
        'osteoporosis': {'ids': o_ids, 'tr_values': o_tr, 'te_values': o_te, 
                         'tr_multi_slice': o_tr_warn, 'te_multi_slice': o_te_warn}
    }


def main():
    print("="*70)
    print("LOCAL DIFFERENCE ANALYSIS - UNIFIED v2 (First Timepoint)")
    print(f"Version {__version__} - {__copyright__}")
    print("="*70)
    print("Metric: |pixel_intensity - mean_8_neighbors|")
    print("Uses ALL segmented slices for calculations")
    
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    
    print("\nLoading NIfTI data...")
    dataset = load_data_from_directory('Data')
    complete = sum(1 for d in dataset.subject_data.values() if d['t1'] is not None and d['t2'] is not None)
    print(f"Subjects with T1 and T2: {complete}")
    
    if GENERATE_ALL_COMBINATIONS:
        combos = generate_all_combinations(SEGMENTATION_TYPES, MIN_COMBINATION_SIZE)
    else:
        combos = [SEGMENTATION_TYPES]
    
    # Add divisor combinations if not already present
    for div_type in SEGMENTATION_DIV:
        if [div_type] not in combos:
            combos.append([div_type])
    
    print(f"\nWill analyze {len(combos)} combination(s)")
    print(f"Settings: TOP_N_FOR_COMPARISON={TOP_N_FOR_COMPARISON}")
    if SEGMENTATION_DIV:
        print(f"Ratio divisors: {SEGMENTATION_DIV}")
        print(f"Generate reciprocals: {GENERATE_RECIPROCALS}")
    
    all_json_data = []
    json_data_by_combo = {}
    
    for combo_idx, seg_types in enumerate(combos):
        combo_str = ''.join(sorted(seg_types))
        combo_dir = os.path.join(OUTPUT_BASE_DIR, combo_str)
        os.makedirs(combo_dir, exist_ok=True)
        
        print(f"\n[{combo_idx+1}/{len(combos)}] Analyzing: {combo_str}")
        
        results = analyze_combination(dataset, seg_types, 'Data_s', TOP_N_FOR_COMPARISON, combo_dir)
        
        if not results:
            continue
        
        print(f"  Processed {len(results)} subjects")
        
        json_data = results_to_json_data(results, seg_types)
        all_json_data.append(json_data)
        json_data_by_combo[combo_str] = json_data
        
        json_path = os.path.join(combo_dir, f'local_diff_{combo_str}.json')
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"  Saved: {json_path}")
    
    if all_json_data:
        print(f"\nGenerating comparison plots...")
        create_comparison_plot(all_json_data, 
                              os.path.join(OUTPUT_BASE_DIR, 'comparison_localdiff_TR.png'), 
                              'TR', SHOW_LABELS, CONNECT_PATIENTS, 'Avg |Pixel - Neighbors|')
        create_comparison_plot(all_json_data, 
                              os.path.join(OUTPUT_BASE_DIR, 'comparison_localdiff_TE.png'), 
                              'TE', SHOW_LABELS, CONNECT_PATIENTS, 'Avg |Pixel - Neighbors|')
        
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
                                          os.path.join(OUTPUT_BASE_DIR, f'comparison_localdiff_ratios_{div_type}_TR.png'),
                                          'TR', SHOW_LABELS, CONNECT_PATIENTS, f'Local Diff Ratio (÷{div_type})')
                    create_comparison_plot(ratio_data, 
                                          os.path.join(OUTPUT_BASE_DIR, f'comparison_localdiff_ratios_{div_type}_TE.png'),
                                          'TE', SHOW_LABELS, CONNECT_PATIENTS, f'Local Diff Ratio (÷{div_type})')
                    
                    # Save ratio data to JSON
                    ratio_json_path = os.path.join(OUTPUT_BASE_DIR, f'localdiff_ratios_{div_type}.json')
                    with open(ratio_json_path, 'w') as f:
                        json.dump(ratio_data, f, indent=2)
                    print(f"  Saved: {ratio_json_path}")
    
    print(f"\n{'='*70}")
    print("COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
