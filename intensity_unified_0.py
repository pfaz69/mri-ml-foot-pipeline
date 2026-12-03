#!/usr/bin/env python3
"""
Intensity Analysis - Unified Analysis (Simplified)
===================================================

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Simplified version that analyzes only the first timepoint of TR and TE series.
Uses KneeLocator to select high-intensity pixels and computes mean intensity.

Usage:
    python intensity_unified.py
"""

import os
import re
import json
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import warnings
from scipy import ndimage
from collections import defaultdict
from itertools import combinations

try:
    from kneed import KneeLocator
    KNEELOCATOR_AVAILABLE = True
except ImportError:
    KNEELOCATOR_AVAILABLE = False
    print("Warning: kneed library not installed. Install with: pip install kneed")

warnings.filterwarnings('ignore')

__version__ = "1.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"
__license__ = "All rights reserved"

# =============================================================================
# CONFIGURATIO
# =============================================================================

SEGMENTATION_TYPES = ['A', 'D']
GENERATE_ALL_COMBINATIONS = True
MIN_COMBINATION_SIZE = 1
USE_KNEELOCATOR = False
OUTPUT_BASE_DIR = 'intensity_comparison'
SHOW_LABELS = True
CONNECT_PATIENTS = True

def generate_all_combinations(types, min_size=1):
    all_combos = []
    for r in range(min_size, len(types) + 1):
        for combo in combinations(types, r):
            all_combos.append(list(combo))
    return all_combos

def find_intensity_threshold_with_plot(intensity_values, output_path=None, subject_id="", response_type="TR"):
    """Use KneeLocator on intensity distribution to find threshold for high-intensity pixels."""
    if not KNEELOCATOR_AVAILABLE or len(intensity_values) < 3:
        return None, None
    sorted_values = np.sort(intensity_values)
    x = np.arange(len(sorted_values))
    try:
        kneedle = KneeLocator(x, sorted_values, curve='convex', direction='increasing', interp_method='interp1d')
        knee_index = kneedle.knee
        threshold = sorted_values[knee_index] if knee_index is not None else None
        if output_path is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(x, sorted_values, 'b-', lw=2, label='Sorted Intensity')
            if knee_index is not None:
                ax.axvline(x=knee_index, color='red', ls='--', lw=2, label=f'Knee at index {knee_index}')
                ax.axhline(y=threshold, color='green', ls='--', lw=2, label=f'Threshold = {threshold:.2f}')
                ax.plot(knee_index, threshold, 'ro', ms=15, mec='black', mew=2, zorder=10)
                ax.fill_between(x, sorted_values, threshold, where=(sorted_values >= threshold), color='red', alpha=0.2, label='Selected pixels')
                n_selected = np.sum(sorted_values >= threshold)
                ax.set_title(f'{subject_id} - {response_type} Intensity KneeLocator\nKnee at index {knee_index}, Threshold = {threshold:.2f}, Selected = {n_selected}/{len(sorted_values)} pixels', fontsize=12, fontweight='bold')
            else:
                ax.set_title(f'{subject_id} - {response_type} Intensity KneeLocator\nNo knee found - using all {len(sorted_values)} pixels', fontsize=12, fontweight='bold')
            ax.set_xlabel('Pixel Index (sorted by intensity)', fontsize=11)
            ax.set_ylabel('Intensity', fontsize=11)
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

def scan_available_masks(mask_dir, condition, subject_folder, sequence, seg_types):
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

def load_and_combine_masks_for_slice(masks_for_slice, slice_idx, expected_shape):
    combined_mask = np.zeros(expected_shape, dtype=bool)
    loaded_types = []
    for seg_type, filepath in masks_for_slice.items():
        try:
            mask_nii = nib.load(filepath)
            mask_data = mask_nii.get_fdata()
            if mask_data.ndim == 4:
                mask_2d = mask_data[0, :, :, 0]
            elif mask_data.ndim == 3:
                mask_2d = mask_data[0, :, :]
            else:
                mask_2d = mask_data
            binary_mask = mask_2d > 0
            combined_mask |= binary_mask
            loaded_types.append(seg_type)
        except Exception as e:
            print(f"    Warning: Could not load mask {filepath}: {e}")
    return combined_mask, loaded_types

def analyze_subject_tr_intensity(t1_data, subject_id, mask_2d, mask_slice_idx, use_kneelocator, output_dir):
    """Analyze TR first timepoint intensity."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get first timepoint only
    first_image = t1_data[mask_slice_idx, :, :, 0]
    height, width = first_image.shape
    
    if mask_2d is None or not mask_2d.any():
        return 0, 0
    
    # Extract intensities within mask
    intensity_values = first_image[mask_2d]
    
    if len(intensity_values) == 0:
        return 0, 0
    
    # Use KneeLocator to select high-intensity pixels
    if use_kneelocator:
        knee_plot_path = os.path.join(output_dir, f'{subject_id}_TR_intensity_kneelocator.png')
        threshold, _ = find_intensity_threshold_with_plot(intensity_values, knee_plot_path, subject_id, "TR")
        if threshold is not None:
            selected_values = intensity_values[intensity_values >= threshold]
        else:
            selected_values = intensity_values
    else:
        selected_values = intensity_values
    
    n_selected = len(selected_values)
    avg_intensity = np.mean(selected_values) if len(selected_values) > 0 else 0
    
    return avg_intensity, n_selected

def analyze_subject_te_intensity(t2_data, subject_id, mask_2d, mask_slice_idx, use_kneelocator, output_dir):
    """Analyze TE first timepoint intensity."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Get first timepoint only
    first_image = t2_data[mask_slice_idx, :, :, 0]
    height, width = first_image.shape
    
    if mask_2d is None or not mask_2d.any():
        return 0, 0
    
    # Extract intensities within mask
    intensity_values = first_image[mask_2d]
    
    if len(intensity_values) == 0:
        return 0, 0
    
    # Use KneeLocator to select high-intensity pixels
    if use_kneelocator:
        knee_plot_path = os.path.join(output_dir, f'{subject_id}_TE_intensity_kneelocator.png')
        threshold, _ = find_intensity_threshold_with_plot(intensity_values, knee_plot_path, subject_id, "TE")
        if threshold is not None:
            selected_values = intensity_values[intensity_values >= threshold]
        else:
            selected_values = intensity_values
    else:
        selected_values = intensity_values
    
    n_selected = len(selected_values)
    avg_intensity = np.mean(selected_values) if len(selected_values) > 0 else 0
    
    return avg_intensity, n_selected

def analyze_combination(dataset, seg_types, mask_dir, use_kneelocator, output_dir):
    """Analyze all subjects for a specific segmentation type combination."""
    results = {}
    for subject_id, data in dataset.subject_data.items():
        if data['t1'] is None or data['t2'] is None:
            continue
        parts = subject_id.split('_')
        label, subject_folder = parts[0], parts[1]
        condition = 'Healthy' if label == 'H' else 'Osteoporosis'
        
        # T1 masks
        t1_masks_by_slice = scan_available_masks(mask_dir, condition, subject_folder, 'fse_t1', seg_types)
        if not t1_masks_by_slice:
            continue
        t1_candidate_slices = list(t1_masks_by_slice.keys())
        t1_selected_slice = select_best_slice_from_candidates(data['t1'], t1_candidate_slices, 'sharpest')
        if t1_selected_slice is None:
            continue
        t1_masks_for_slice = t1_masks_by_slice[t1_selected_slice]
        t1_mask, _ = load_and_combine_masks_for_slice(t1_masks_for_slice, t1_selected_slice, data['t1'].shape[1:3])
        if t1_mask is None or not t1_mask.any():
            continue
        
        # T2 masks
        t2_masks_by_slice = scan_available_masks(mask_dir, condition, subject_folder, 'fse_t2', seg_types)
        if not t2_masks_by_slice:
            continue
        t2_candidate_slices = list(t2_masks_by_slice.keys())
        t2_selected_slice = select_best_slice_from_candidates(data['t2'], t2_candidate_slices, 'sharpest')
        if t2_selected_slice is None:
            continue
        t2_masks_for_slice = t2_masks_by_slice[t2_selected_slice]
        t2_mask, _ = load_and_combine_masks_for_slice(t2_masks_for_slice, t2_selected_slice, data['t2'].shape[1:3])
        if t2_mask is None or not t2_mask.any():
            continue
        
        print(f"    Processing {subject_id}...")
        
        tr_avg, tr_n = analyze_subject_tr_intensity(data['t1'], subject_id, t1_mask, t1_selected_slice, 
                                                     use_kneelocator, output_dir)
        te_avg, te_n = analyze_subject_te_intensity(data['t2'], subject_id, t2_mask, t2_selected_slice,
                                                     use_kneelocator, output_dir)
        
        results[subject_id] = {
            'label': data['label'],
            'tr_avg_intensity': tr_avg,
            'te_avg_intensity': te_avg,
            'tr_n_selected': tr_n,
            'te_n_selected': te_n,
        }
    return results

def results_to_json_data(results, seg_types, use_kneelocator):
    """Convert results dict to JSON-compatible format."""
    h_tr, o_tr, h_te, o_te = [], [], [], []
    h_ids, o_ids = [], []
    h_n_tr, o_n_tr, h_n_te, o_n_te = [], [], [], []
    for sid, info in results.items():
        numeric_id = sid.split('_')[1].lstrip('0') or '0'
        if info['label'] == 'H':
            h_tr.append(info['tr_avg_intensity'])
            h_te.append(info['te_avg_intensity'])
            h_ids.append(numeric_id)
            h_n_tr.append(info['tr_n_selected'])
            h_n_te.append(info['te_n_selected'])
        else:
            o_tr.append(info['tr_avg_intensity'])
            o_te.append(info['te_avg_intensity'])
            o_ids.append(numeric_id)
            o_n_tr.append(info['tr_n_selected'])
            o_n_te.append(info['te_n_selected'])
    return {
        'metric': 'intensity',
        'use_kneelocator': use_kneelocator,
        'seg_types': sorted(seg_types),
        'healthy': {'ids': h_ids, 'tr_values': h_tr, 'te_values': h_te, 'tr_n_selected': h_n_tr, 'te_n_selected': h_n_te},
        'osteoporosis': {'ids': o_ids, 'tr_values': o_tr, 'te_values': o_te, 'tr_n_selected': o_n_tr, 'te_n_selected': o_n_te}
    }

def create_comparison_plot(data_list, output_path, response_type='TR', show_labels=False, connect_patients=True):
    """Create comparison plot with multiple panels sharing Y scale."""
    n_plots = len(data_list)
    if n_plots == 0:
        print("No data to plot!")
        return
    value_key = 'tr_values' if response_type == 'TR' else 'te_values'
    all_values = []
    for data in data_list:
        all_values.extend(data['healthy'][value_key])
        all_values.extend(data['osteoporosis'][value_key])
    if not all_values:
        print(f"No {response_type} values found!")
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
        h_ids, h_values = data['healthy']['ids'], data['healthy'][value_key]
        o_ids, o_values = data['osteoporosis']['ids'], data['osteoporosis'][value_key]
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
        
        if show_labels:
            for x, y, label in zip(h_x, h_values, h_ids):
                ax.annotate(label, (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8, fontweight='bold')
            for x, y, label in zip(o_x, o_values, o_ids):
                ax.annotate(label, (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8, fontweight='bold')
        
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
            ax.set_ylabel(f'Avg Intensity', fontsize=12, fontweight='bold')
    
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
    
    fig.suptitle(f'{response_type} Intensity Comparison (First Timepoint)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

def main():
    print("="*70)
    print("INTENSITY ANALYSIS - UNIFIED (First Timepoint Only)")
    print(f"Version {__version__} - {__copyright__}")
    print("="*70)
    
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
    
    print(f"\nWill analyze {len(combinations_to_test)} combination(s):")
    for combo in combinations_to_test:
        print(f"  - {''.join(combo)}")
    
    print(f"\nSettings:")
    print(f"  Use KneeLocator: {USE_KNEELOCATOR}")
    print(f"  Analyzing: First timepoint only (TR[0], TE[0])")
    
    all_json_data = []
    
    for combo_idx, seg_types in enumerate(combinations_to_test):
        combo_str = ''.join(sorted(seg_types))
        combo_output_dir = os.path.join(OUTPUT_BASE_DIR, combo_str)
        os.makedirs(combo_output_dir, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"[{combo_idx+1}/{len(combinations_to_test)}] Analyzing combination: {combo_str}")
        print(f"  Output directory: {combo_output_dir}")
        print(f"{'='*70}")
        
        results = analyze_combination(dataset, seg_types, 'Data_s', USE_KNEELOCATOR, combo_output_dir)
        
        if not results:
            print(f"  No results for combination {combo_str}")
            continue
        
        print(f"  Processed {len(results)} subjects")
        
        json_data = results_to_json_data(results, seg_types, USE_KNEELOCATOR)
        all_json_data.append(json_data)
        
        json_filename = f'intensity_{combo_str}.json'
        json_path = os.path.join(combo_output_dir, json_filename)
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        print(f"  Saved: {json_path}")
    
    if all_json_data:
        print(f"\n{'='*70}")
        print("Generating comparison plots...")
        print(f"{'='*70}")
        
        tr_output = os.path.join(OUTPUT_BASE_DIR, f'comparison_intensity_TR.png')
        create_comparison_plot(all_json_data, tr_output, 'TR', SHOW_LABELS, CONNECT_PATIENTS)
        
        te_output = os.path.join(OUTPUT_BASE_DIR, f'comparison_intensity_TE.png')
        create_comparison_plot(all_json_data, te_output, 'TE', SHOW_LABELS, CONNECT_PATIENTS)
    
    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved in: {OUTPUT_BASE_DIR}/")

if __name__ == "__main__":
    main()
