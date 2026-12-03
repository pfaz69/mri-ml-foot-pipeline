#!/usr/bin/env python3
"""
Plotting Module
===============

Copyright (c) 2024 Paolo Fazzini
All rights reserved.

Common functions for creating comparison plots.
"""

import numpy as np
import matplotlib.pyplot as plt

__version__ = "1.0.0"
__author__ = "Paolo Fazzini"
__copyright__ = "Copyright (c) 2024 Paolo Fazzini"


def create_comparison_plot(data_list, output_path, response_type='TR', show_labels=False, 
                           connect_patients=True, metric_label='Avg Value'):
    """
    Create a comparison plot for multiple segmentation combinations.
    
    Parameters
    ----------
    data_list : list of dict
        Each dict contains 'seg_types', 'healthy', 'osteoporosis' with values
    output_path : str
        Path to save the figure
    response_type : str
        'TR' or 'TE'
    show_labels : bool
        Whether to show patient ID labels
    connect_patients : bool
        Whether to connect same patient across panels
    metric_label : str
        Y-axis label for the metric
    """
    n_plots = len(data_list)
    if n_plots == 0:
        return
    
    value_key = 'tr_values' if response_type == 'TR' else 'te_values'
    warn_key = 'tr_multi_slice' if response_type == 'TR' else 'te_multi_slice'
    
    # Collect all values for consistent y-axis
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
        seg_types_str = data.get('label', ''.join(sorted(data['seg_types'])))
        h_ids = data['healthy']['ids']
        h_values = data['healthy'][value_key]
        h_warns = data['healthy'].get(warn_key, [False] * len(h_ids))
        o_ids = data['osteoporosis']['ids']
        o_values = data['osteoporosis'][value_key]
        o_warns = data['osteoporosis'].get(warn_key, [False] * len(o_ids))
        
        h_x = np.random.normal(0, 0.06, len(h_values))
        o_x = np.random.normal(1, 0.06, len(o_values))
        
        # Track positions for connecting lines
        for pid, x, y in zip(h_ids, h_x, h_values):
            if pid not in patient_positions_h:
                patient_positions_h[pid] = []
            patient_positions_h[pid].append((idx, x, y))
        for pid, x, y in zip(o_ids, o_x, o_values):
            if pid not in patient_positions_o:
                patient_positions_o[pid] = []
            patient_positions_o[pid].append((idx, x, y))
        
        # Plot points
        ax.plot(h_x, h_values, 'o', color='#00FF00', ms=12, mec='black', mew=2, 
                label=f'Healthy (n={len(h_values)})', zorder=10)
        ax.plot(o_x, o_values, 's', color='#FF0000', ms=12, mec='black', mew=2, 
                label=f'Osteoporosis (n={len(o_values)})', zorder=10)
        
        # Add labels/warnings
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
            for x, y, warn in zip(h_x, h_values, h_warns):
                if warn:
                    ax.annotate('*', (x, y), xytext=(2, 2), textcoords='offset points',
                               fontsize=16, fontweight='bold', color='darkgreen')
            for x, y, warn in zip(o_x, o_values, o_warns):
                if warn:
                    ax.annotate('*', (x, y), xytext=(2, 2), textcoords='offset points',
                               fontsize=16, fontweight='bold', color='darkred')
        
        # Add mean ± std bands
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
            ax.set_ylabel(metric_label, fontsize=12, fontweight='bold')
    
    # Connect same patients across panels
    if connect_patients and n_plots > 1:
        for pid, positions in patient_positions_h.items():
            if len(positions) > 1:
                positions.sort(key=lambda p: p[0])
                for i in range(len(positions) - 1):
                    panel1, x1, y1 = positions[i]
                    panel2, x2, y2 = positions[i + 1]
                    con = plt.matplotlib.patches.ConnectionPatch(
                        xyA=(x1, y1), xyB=(x2, y2), coordsA="data", coordsB="data",
                        axesA=axes[panel1], axesB=axes[panel2], 
                        color='green', alpha=0.3, lw=1, zorder=1)
                    fig.add_artist(con)
        for pid, positions in patient_positions_o.items():
            if len(positions) > 1:
                positions.sort(key=lambda p: p[0])
                for i in range(len(positions) - 1):
                    panel1, x1, y1 = positions[i]
                    panel2, x2, y2 = positions[i + 1]
                    con = plt.matplotlib.patches.ConnectionPatch(
                        xyA=(x1, y1), xyB=(x2, y2), coordsA="data", coordsB="data",
                        axesA=axes[panel1], axesB=axes[panel2], 
                        color='red', alpha=0.3, lw=1, zorder=1)
                    fig.add_artist(con)
    
    fig.text(0.5, -0.02, '* = averaged across multiple slices', ha='center', fontsize=10, style='italic')
    fig.suptitle(f'{response_type} {metric_label}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def compute_ratio_data(numerator_data_list, denominator_data, generate_reciprocals=False):
    """
    Compute ratio data (numerator/denominator) for each segmentation combination.
    
    Parameters
    ----------
    numerator_data_list : list of dict
        List of JSON data dictionaries for numerator segmentations
    denominator_data : dict
        JSON data dictionary for denominator segmentation (e.g., E)
    generate_reciprocals : bool
        If True, also generate denominator/numerator ratios
    
    Returns
    -------
    list of dict
        Ratio data in the same format as input, with 'label' indicating the ratio
    """
    ratio_data_list = []
    
    # Build lookup for denominator values by patient ID
    denom_h = {pid: (tr, te) for pid, tr, te in zip(
        denominator_data['healthy']['ids'],
        denominator_data['healthy']['tr_values'],
        denominator_data['healthy']['te_values']
    )}
    denom_o = {pid: (tr, te) for pid, tr, te in zip(
        denominator_data['osteoporosis']['ids'],
        denominator_data['osteoporosis']['tr_values'],
        denominator_data['osteoporosis']['te_values']
    )}
    
    denom_label = ''.join(sorted(denominator_data['seg_types']))
    
    for num_data in numerator_data_list:
        num_label = ''.join(sorted(num_data['seg_types']))
        
        # Skip if numerator equals denominator
        if set(num_data['seg_types']) == set(denominator_data['seg_types']):
            continue
        
        # Compute numerator / denominator
        ratio_h_ids, ratio_h_tr, ratio_h_te = [], [], []
        ratio_h_tr_warn, ratio_h_te_warn = [], []
        
        for i, pid in enumerate(num_data['healthy']['ids']):
            if pid in denom_h:
                denom_tr, denom_te = denom_h[pid]
                if denom_tr > 0 and denom_te > 0:
                    ratio_h_ids.append(pid)
                    ratio_h_tr.append(num_data['healthy']['tr_values'][i] / denom_tr)
                    ratio_h_te.append(num_data['healthy']['te_values'][i] / denom_te)
                    ratio_h_tr_warn.append(num_data['healthy'].get('tr_multi_slice', [False]*len(num_data['healthy']['ids']))[i])
                    ratio_h_te_warn.append(num_data['healthy'].get('te_multi_slice', [False]*len(num_data['healthy']['ids']))[i])
        
        ratio_o_ids, ratio_o_tr, ratio_o_te = [], [], []
        ratio_o_tr_warn, ratio_o_te_warn = [], []
        
        for i, pid in enumerate(num_data['osteoporosis']['ids']):
            if pid in denom_o:
                denom_tr, denom_te = denom_o[pid]
                if denom_tr > 0 and denom_te > 0:
                    ratio_o_ids.append(pid)
                    ratio_o_tr.append(num_data['osteoporosis']['tr_values'][i] / denom_tr)
                    ratio_o_te.append(num_data['osteoporosis']['te_values'][i] / denom_te)
                    ratio_o_tr_warn.append(num_data['osteoporosis'].get('tr_multi_slice', [False]*len(num_data['osteoporosis']['ids']))[i])
                    ratio_o_te_warn.append(num_data['osteoporosis'].get('te_multi_slice', [False]*len(num_data['osteoporosis']['ids']))[i])
        
        if ratio_h_ids or ratio_o_ids:
            ratio_data_list.append({
                'label': f'{num_label}/{denom_label}',
                'seg_types': num_data['seg_types'],
                'healthy': {
                    'ids': ratio_h_ids, 
                    'tr_values': ratio_h_tr, 
                    'te_values': ratio_h_te,
                    'tr_multi_slice': ratio_h_tr_warn,
                    'te_multi_slice': ratio_h_te_warn
                },
                'osteoporosis': {
                    'ids': ratio_o_ids, 
                    'tr_values': ratio_o_tr, 
                    'te_values': ratio_o_te,
                    'tr_multi_slice': ratio_o_tr_warn,
                    'te_multi_slice': ratio_o_te_warn
                }
            })
        
        # Generate reciprocal if requested
        if generate_reciprocals and (ratio_h_ids or ratio_o_ids):
            recip_h_tr = [1.0 / v if v > 0 else 0 for v in ratio_h_tr]
            recip_h_te = [1.0 / v if v > 0 else 0 for v in ratio_h_te]
            recip_o_tr = [1.0 / v if v > 0 else 0 for v in ratio_o_tr]
            recip_o_te = [1.0 / v if v > 0 else 0 for v in ratio_o_te]
            
            ratio_data_list.append({
                'label': f'{denom_label}/{num_label}',
                'seg_types': denominator_data['seg_types'],
                'healthy': {
                    'ids': ratio_h_ids, 
                    'tr_values': recip_h_tr, 
                    'te_values': recip_h_te,
                    'tr_multi_slice': ratio_h_tr_warn,
                    'te_multi_slice': ratio_h_te_warn
                },
                'osteoporosis': {
                    'ids': ratio_o_ids, 
                    'tr_values': recip_o_tr, 
                    'te_values': recip_o_te,
                    'tr_multi_slice': ratio_o_tr_warn,
                    'te_multi_slice': ratio_o_te_warn
                }
            })
    
    return ratio_data_list
