"""
build_report.py
===============
Generates a LaTeX report comparing images from two result folders
(Marcos_results and Alessandras_results) side by side.

Both folders must share identical subfolder structure.
Images are matched by filename (.png only).
Only the first level of subfolders is scanned.

Usage:
    python build_report.py

Output:
    comparison_report.tex
"""

import os
import sys


# ============================================================================
# CONFIGURATION
# ============================================================================

MARCO_FOLDER = "Marcos_results"
ALESSANDRA_FOLDER = "Alessandras_results"
OUTPUT_FILE = "comparison_report.tex"


# ============================================================================
# FOLDER SCANNING
# ============================================================================

def get_subfolders(base_path):
    """
    Get sorted list of first-level subfolders in base_path.
    
    Parameters:
    -----------
    base_path : str
        Path to the base folder
    
    Returns:
    --------
    list of str : sorted subfolder names
    """
    if not os.path.isdir(base_path):
        print(f"ERROR: Folder '{base_path}' does not exist.")
        sys.exit(1)
    
    subfolders = [
        name for name in sorted(os.listdir(base_path))
        if os.path.isdir(os.path.join(base_path, name))
    ]
    
    if not subfolders:
        print(f"WARNING: No subfolders found in '{base_path}'.")
    
    return subfolders


def get_png_files(folder_path):
    """
    Get sorted list of .png filenames in a folder (no recursion).
    
    Parameters:
    -----------
    folder_path : str
        Path to the folder to scan
    
    Returns:
    --------
    list of str : sorted .png filenames
    """
    return sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith('.png') and os.path.isfile(os.path.join(folder_path, f))
    ])


def scan_folders():
    """
    Scan both result folders and return matched structure.
    
    Returns:
    --------
    dict : { subfolder_name: [matched .png filenames] }
    
    Prints warnings for mismatches.
    """
    marco_subfolders = set(get_subfolders(MARCO_FOLDER))
    alessandra_subfolders = set(get_subfolders(ALESSANDRA_FOLDER))
    
    # Check for subfolder mismatches
    only_marco = marco_subfolders - alessandra_subfolders
    only_alessandra = alessandra_subfolders - marco_subfolders
    common_subfolders = marco_subfolders & alessandra_subfolders
    
    if only_marco:
        print(f"WARNING: Subfolders only in Marcos_results (skipped): {sorted(only_marco)}")
    if only_alessandra:
        print(f"WARNING: Subfolders only in Alessandras_results (skipped): {sorted(only_alessandra)}")
    if not common_subfolders:
        print("ERROR: No common subfolders found between the two folders.")
        sys.exit(1)
    
    # For each common subfolder, match .png filenames
    matched = {}
    
    for subfolder in sorted(common_subfolders):
        marco_path = os.path.join(MARCO_FOLDER, subfolder)
        alessandra_path = os.path.join(ALESSANDRA_FOLDER, subfolder)
        
        marco_pngs = set(get_png_files(marco_path))
        alessandra_pngs = set(get_png_files(alessandra_path))
        
        only_marco_pngs = marco_pngs - alessandra_pngs
        only_alessandra_pngs = alessandra_pngs - marco_pngs
        common_pngs = marco_pngs & alessandra_pngs
        
        if only_marco_pngs:
            print(f"WARNING: [{subfolder}] PNGs only in Marco's folder (skipped): {sorted(only_marco_pngs)}")
        if only_alessandra_pngs:
            print(f"WARNING: [{subfolder}] PNGs only in Alessandra's folder (skipped): {sorted(only_alessandra_pngs)}")
        
        if not common_pngs:
            print(f"WARNING: [{subfolder}] No matching .png files found. Skipping subfolder.")
            continue
        
        matched[subfolder] = sorted(common_pngs)
        print(f"[{subfolder}] Matched {len(common_pngs)} image(s)")
    
    return matched


# ============================================================================
# LATEX GENERATION
# ============================================================================

def sanitize_latex(text):
    """
    Sanitize a string for safe use in LaTeX (e.g., in captions/labels).
    Replaces characters that have special meaning in LaTeX.
    """
    replacements = {
        '_': r'\_',
        '#': r'\#',
        '%': r'\%',
        '&': r'\&',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
        '$': r'\$',
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    return text


def sanitize_label(text):
    """
    Sanitize a string for use as a LaTeX label.
    Labels should only contain letters, numbers, colons, and hyphens.
    """
    return ''.join(c if c.isalnum() or c in ':-' else '-' for c in text)


def generate_preamble():
    """Generate the LaTeX document preamble."""
    return (
        r"\documentclass[12pt]{article}" "\n"
        r"\usepackage[utf8]{inputenc}" "\n"
        r"\usepackage[T1]{fontenc}" "\n"
        r"\usepackage{graphicx}" "\n"
        r"\usepackage{subcaption}" "\n"
        r"\usepackage{float}" "\n"
        r"\usepackage[margin=2.5cm]{geometry}" "\n"
        r"\usepackage{booktabs}" "\n"
        "\n"
        r"\title{Results Comparison: Marco vs Alessandra}" "\n"
        r"\author{}" "\n"
        r"\date{\today}" "\n"
        "\n"
    )


def generate_figure(subfolder, filename):
    """
    Generate a LaTeX figure with Marco's and Alessandra's images side by side.
    
    Parameters:
    -----------
    subfolder : str
        Name of the subfolder
    filename : str
        PNG filename (same in both folders)
    
    Returns:
    --------
    str : LaTeX figure block
    """
    marco_path = os.path.join(MARCO_FOLDER, subfolder, filename)
    alessandra_path = os.path.join(ALESSANDRA_FOLDER, subfolder, filename)
    
    # Strip .png for caption
    name_no_ext = os.path.splitext(filename)[0]
    
    caption_text = sanitize_latex(f"{name_no_ext} — {subfolder}")
    label_text = sanitize_label(f"fig:{subfolder}-{name_no_ext}")
    
    figure = (
        r"\begin{figure}[H]" "\n"
        r"    \centering" "\n"
        r"    \begin{subfigure}[b]{0.48\textwidth}" "\n"
        r"        \centering" "\n"
        f"        \\includegraphics[width=\\textwidth]{{{marco_path}}}" "\n"
        r"        \caption{Marco}" "\n"
        r"    \end{subfigure}" "\n"
        r"    \hfill" "\n"
        r"    \begin{subfigure}[b]{0.48\textwidth}" "\n"
        r"        \centering" "\n"
        f"        \\includegraphics[width=\\textwidth]{{{alessandra_path}}}" "\n"
        r"        \caption{Alessandra}" "\n"
        r"    \end{subfigure}" "\n"
        f"    \\caption{{{caption_text}}}" "\n"
        f"    \\label{{{label_text}}}" "\n"
        r"\end{figure}" "\n"
        "\n"
    )
    
    return figure


def generate_report(matched):
    """
    Generate the full LaTeX report.
    
    Parameters:
    -----------
    matched : dict
        { subfolder_name: [matched .png filenames] }
    
    Returns:
    --------
    str : full LaTeX document
    """
    doc = generate_preamble()
    doc += r"\begin{document}" "\n"
    doc += r"\maketitle" "\n\n"
    
    for subfolder, filenames in matched.items():
        # Section for each subfolder
        section_title = sanitize_latex(subfolder)
        doc += f"\\section{{{section_title}}}\n\n"
        
        for filename in filenames:
            doc += generate_figure(subfolder, filename)
    
    doc += r"\end{document}" "\n"
    
    return doc


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*60)
    print("SCANNING FOLDERS")
    print("="*60)
    
    matched = scan_folders()
    
    if not matched:
        print("ERROR: No matched images found. Nothing to report.")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("GENERATING LATEX REPORT")
    print("="*60)
    
    report = generate_report(matched)
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write(report)
    
    print(f"\nReport saved as: {OUTPUT_FILE}")
    print(f"Total sections: {len(matched)}")
    print(f"Total figures: {sum(len(v) for v in matched.values())}")
