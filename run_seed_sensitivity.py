#!/usr/bin/env python3
"""
Batch seed-sensitivity analysis: random seeds in eroded domains, clamped region growing.

Usage:
    python run_seed_sensitivity.py --N 100 --seed 42 --output seed_sensitivity_out
    python run_seed_sensitivity.py --mock --N 5 --output /tmp/seed_mock_out

See docs/protocollo-sampling-seme.md and README (seed-sensitivity workflow).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import sys
import tempfile
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib

from data_loading import get_sharpest_slice, load_data_from_directory
from region_growing import RegionGrower, normalize_slice
from sampling_io import scan_sampling_domains, vertices_to_mask, save_domain_annotation
from sampling_metrics import (
    compute_slice_metric,
    generate_panels,
    multislice_mean,
)


def subject_key(condition: str, folder: str) -> str:
    label = "H" if condition == "Healthy" else "O"
    return f"{label}_{folder}"


SEQ_TO_AXIS = {"T1": "tr", "T2": "te"}


def grow_letter_mask(
    norm_slice: np.ndarray,
    domain: dict,
    tolerance: float,
    rng: np.random.Generator,
) -> np.ndarray | None:
    clamp = domain["_clamp_mask"]
    coords = domain["_seed_coords"]
    if coords.size == 0:
        return None
    pick = int(rng.choice(coords))
    seed_y, seed_x = np.unravel_index(pick, clamp.shape)
    grower = RegionGrower(norm_slice, tolerance)
    mask = grower.grow_from_seed(seed_y, seed_x, clamp_mask=clamp)
    if not mask.any():
        return None
    return mask


def get_volume(dataset, key: tuple, log: logging.Logger) -> np.ndarray | None:
    condition, folder, sequence = key
    sid = subject_key(condition, folder)
    subj = dataset.subject_data.get(sid)
    if subj is None:
        log.warning("%s %s: annotated but no NIfTI loaded from data-dir — skip", sid, sequence)
        return None
    vol = subj["t1"] if sequence == "T1" else subj["t2"]
    if vol is None:
        log.warning("%s %s: fse_%s volume missing — skip", sid, sequence, sequence.lower())
        return None
    if vol.ndim == 3:
        vol = vol[..., np.newaxis]
    return vol


def validate_domains(domain_tree: dict, dataset, log: logging.Logger) -> dict:
    """Drop annotations whose volume is missing or whose slice/shape do not match it."""
    valid: dict = {}
    for key in sorted(domain_tree):
        vol = get_volume(dataset, key, log)
        if vol is None:
            continue
        sid = subject_key(key[0], key[1])
        slices = {}
        for slice_idx in sorted(domain_tree[key]):
            if not 0 <= slice_idx < vol.shape[0]:
                log.warning(
                    "%s %s slice %d: out of range (volume has %d slices) — skip",
                    sid, key[2], slice_idx, vol.shape[0],
                )
                continue
            letters = {}
            for letter, dom in sorted(domain_tree[key][slice_idx].items()):
                if dom["_clamp_mask"].shape != vol.shape[1:3]:
                    log.warning(
                        "%s %s slice %d letter %s: annotation shape %s != image shape %s — skip",
                        sid, key[2], slice_idx, letter, dom["_clamp_mask"].shape, vol.shape[1:3],
                    )
                    continue
                if dom["_seed_coords"].size == 0:
                    log.warning(
                        "%s %s slice %d letter %s: empty eroded seed domain (k=%s) — skip",
                        sid, key[2], slice_idx, letter, dom.get("erosion_k"),
                    )
                    continue
                letters[letter] = dom
            if letters:
                slices[slice_idx] = letters
        if slices:
            valid[key] = slices
    return require_both_sequences(valid, log)


def require_both_sequences(domain_tree: dict, log: logging.Logger) -> dict:
    """As in main_*: keep a subject only if both T1 (TR) and T2 (TE) are usable."""
    subjects = {(c, f) for c, f, _ in domain_tree}
    kept = {}
    for condition, folder in sorted(subjects):
        keys = [(condition, folder, seq) for seq in SEQ_TO_AXIS]
        missing = [k[2] for k in keys if k not in domain_tree]
        if missing:
            log.warning(
                "%s: no usable %s volume/annotations — subject dropped from TR and TE",
                subject_key(condition, folder), "/".join(missing),
            )
            continue
        for k in keys:
            kept[k] = domain_tree[k]
    return kept


def grow_run_masks(
    domain_tree: dict,
    dataset,
    tolerance: float,
    rng: np.random.Generator,
    log: logging.Logger,
) -> dict:
    """
    One independent seed and growth per (subject, sequence, slice, letter) for this run.
    Iteration order is sorted so a given --seed always maps to the same seeds.
    """
    masks: dict = {}
    for key in sorted(domain_tree):
        vol = get_volume(dataset, key, log)
        if vol is None:
            continue
        sid = subject_key(key[0], key[1])
        per_slice = {}
        for slice_idx in sorted(domain_tree[key]):
            norm = normalize_slice(vol[slice_idx, :, :, 0])
            per_letter = {}
            for letter in sorted(domain_tree[key][slice_idx]):
                mask = grow_letter_mask(norm, domain_tree[key][slice_idx][letter], tolerance, rng)
                if mask is None:
                    log.warning("%s %s slice %d letter %s: grow failed", sid, key[2], slice_idx, letter)
                    continue
                per_letter[letter] = mask
            per_slice[slice_idx] = per_letter
        masks[key] = per_slice
    return masks


def union_mask(letter_masks: dict[str, np.ndarray], letters: list[str]) -> np.ndarray | None:
    if any(ch not in letter_masks for ch in letters):
        return None
    combined = letter_masks[letters[0]].copy()
    for ch in letters[1:]:
        combined |= letter_masks[ch]
    return combined


def subject_panel_value(
    metric: str,
    vol: np.ndarray,
    slice_masks: dict[int, dict[str, np.ndarray]],
    panel_letters: list[str],
    divisor: str | None,
    cache: dict,
) -> float | None:
    """
    Unweighted mean over slices where every required letter grew.
    Ratio panels follow plotting.compute_ratio_data: mean(numerator) / mean(divisor)
    per subject, both over the same valid slices; requires divisor mean > 0.
    """

    def slice_metric(slice_idx: int, letters: list[str]) -> float | None:
        ck = (metric, slice_idx, "".join(letters))
        if ck not in cache:
            mask = union_mask(slice_masks[slice_idx], letters)
            cache[ck] = None if mask is None else compute_slice_metric(metric, vol, slice_idx, mask)
        return cache[ck]

    num_vals, den_vals = [], []
    for slice_idx in sorted(slice_masks):
        num = slice_metric(slice_idx, panel_letters)
        if num is None:
            continue
        if divisor is None:
            num_vals.append(num)
            continue
        den = slice_metric(slice_idx, [divisor])
        if den is None:
            continue
        num_vals.append(num)
        den_vals.append(den)
    num_mean = multislice_mean(num_vals)
    if divisor is None or num_mean is None:
        return num_mean
    den_mean = multislice_mean(den_vals)
    if den_mean is None or den_mean <= 0:
        return None
    return float(num_mean / den_mean)


def cohort_aggregate(run_rows: list[dict], log: logging.Logger | None = None) -> list[dict]:
    """Aggregate per-run cohort means into summary rows (runs with both H and O only)."""
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in run_rows:
        key = (row["metric"], row["panel"], row["axis"])
        grouped[key].append(row)
    summaries = []
    for (metric, panel, axis), rows in sorted(grouped.items()):
        ok = [r for r in rows if r["mean_H"] is not None and r["mean_O"] is not None]
        if not ok:
            if log:
                log.warning("%s %s %s: no run with both H and O — omitted from summary", metric, panel, axis)
            continue
        mh = float(np.mean([r["mean_H"] for r in ok]))
        mo = float(np.mean([r["mean_O"] for r in ok]))
        diff = mo - mh
        pct = (diff / mh * 100.0) if mh != 0 else float("nan")
        frac = float(np.mean([1.0 if r["mean_O"] > r["mean_H"] else 0.0 for r in ok]))
        n_h = [r["n_H"] for r in ok]
        n_o = [r["n_O"] for r in ok]
        if log and (len(set(n_h)) > 1 or len(set(n_o)) > 1):
            log.warning(
                "%s %s %s: subject counts vary across runs (n_H %d-%d, n_O %d-%d); reporting minimum",
                metric, panel, axis, min(n_h), max(n_h), min(n_o), max(n_o),
            )
        summaries.append(
            {
                "metric": metric,
                "panel": panel,
                "axis": axis,
                "mean_H": mh,
                "mean_O": mo,
                "diff_O_minus_H": diff,
                "pct": pct,
                "frac_runs_O_gt_H": frac,
                "N_ok": len(ok),
                "n_H": min(n_h),
                "n_O": min(n_o),
            }
        )
    return summaries


def run_one_simulation(
    metrics: list[str],
    panels: list[tuple],
    domain_tree: dict,
    dataset,
    tolerance: float,
    rng: np.random.Generator,
    log: logging.Logger,
    run_masks: dict | None = None,
) -> list[dict]:
    if run_masks is None:
        run_masks = grow_run_masks(domain_tree, dataset, tolerance, rng, log)
    caches = {key: {} for key in run_masks}
    run_rows = []
    for metric in metrics:
        for panel_code, panel_letters, is_ratio in panels:
            divisor = panel_code.split("/")[1] if is_ratio else None
            for seq_key, axis in SEQ_TO_AXIS.items():
                h_vals, o_vals = {}, {}
                for key in sorted(run_masks):
                    condition, folder, sequence = key
                    if sequence != seq_key:
                        continue
                    sid = subject_key(condition, folder)
                    vol = get_volume(dataset, key, log)
                    val = subject_panel_value(
                        metric, vol, run_masks[key], panel_letters, divisor, caches[key]
                    )
                    if val is None:
                        log.warning(
                            "%s %s panel %s %s: no valid slices — discard subject for run",
                            sid, metric, panel_code, axis,
                        )
                        continue
                    if condition == "Healthy":
                        h_vals[sid] = float(val)
                    else:
                        o_vals[sid] = float(val)
                if not h_vals and not o_vals:
                    continue
                run_rows.append(
                    {
                        "metric": metric,
                        "panel": panel_code,
                        "axis": axis,
                        "mean_H": _mean(h_vals),
                        "mean_O": _mean(o_vals),
                        "std_H": _sample_std(h_vals),
                        "std_O": _sample_std(o_vals),
                        "n_H": len(h_vals),
                        "n_O": len(o_vals),
                        "values_H": h_vals,
                        "values_O": o_vals,
                    }
                )
    return run_rows


def _mean(values: dict[str, float]) -> float | None:
    return float(np.mean(list(values.values()))) if values else None


def _sample_std(values: dict[str, float]) -> float | None:
    """Sample SD (ddof=1); None with fewer than 2 subjects."""
    return float(np.std(list(values.values()), ddof=1)) if len(values) >= 2 else None


LETTER_COLORS = {
    "A": (1.0, 0.0, 0.0),
    "B": (0.0, 1.0, 0.0),
    "C": (0.0, 0.0, 1.0),
    "D": (0.0, 1.0, 1.0),
    "E": (1.0, 0.0, 1.0),
}


def parse_viz_subject(viz_subject: str) -> tuple[str, str] | None:
    parts = viz_subject.split("_")
    if len(parts) != 2 or parts[0] not in ("H", "O"):
        return None
    return ("Healthy" if parts[0] == "H" else "Osteoporosis"), parts[1]


def maybe_visualize(
    output_dir: str,
    viz_run: int,
    viz_subject: str,
    run_masks: dict,
    domain_tree: dict,
    dataset,
    log: logging.Logger,
):
    """Overlay the masks actually grown in run *viz_run* on the sharpest annotated T1 slice."""
    parsed = parse_viz_subject(viz_subject)
    if parsed is None:
        log.warning("viz-subject should be like H_001 or O_002, got %r — skipping figure", viz_subject)
        return
    key = (parsed[0], parsed[1], "T1")
    slice_masks = run_masks.get(key)
    if not slice_masks:
        log.warning("viz: no valid T1 domains for %s — skipping figure", viz_subject)
        return
    t1 = get_volume(dataset, key, log)
    slice_list = sorted(slice_masks)
    best = get_sharpest_slice(t1, slice_list, timepoint=0)
    letter_masks = slice_masks[best]
    if not letter_masks:
        log.warning("viz: no mask grew on %s T1 slice %d in run %d", viz_subject, best, viz_run)
        return
    base = normalize_slice(t1[best, :, :, 0])
    rgb = np.stack([base, base, base], axis=-1)
    alpha = 0.45
    for letter in sorted(letter_masks):
        m = letter_masks[letter]
        color = LETTER_COLORS.get(letter, (1.0, 1.0, 0.0))
        for c in range(3):
            rgb[m, c] = (1 - alpha) * rgb[m, c] + alpha * color[c]
    out = os.path.join(output_dir, f"viz_run{viz_run}_{viz_subject}_slice{best:02d}.png")
    plt.figure(figsize=(8, 8))
    plt.imshow(rgb)
    for letter in sorted(letter_masks):
        clamp = domain_tree[key][best][letter]["_clamp_mask"]
        plt.contour(clamp, levels=[0.5], colors=[LETTER_COLORS.get(letter, (1, 1, 0))], linewidths=1)
    plt.title(f"Run {viz_run} | {viz_subject} T1 slice {best} | letters {''.join(sorted(letter_masks))}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()
    log.info("Wrote viz %s", out)


def create_mock_fixture(base: str) -> tuple[str, str]:
    data_dir = os.path.join(base, "Data")
    sampling_dir = os.path.join(base, "Data_sampling")
    h = 64
    w = 64
    n_slices = 3
    n_t = 6
    letter_boxes = {
        "A": [[4, 4], [4, 26], [26, 26], [26, 4]],
        "D": [[4, 36], [4, 58], [26, 58], [26, 36]],
        "E": [[36, 18], [36, 46], [58, 46], [58, 18]],
    }
    gen = np.random.default_rng(0)
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.arange(n_t)
    subjects = (("Healthy", "001", 0.05), ("Healthy", "003", 0.06), ("Osteoporosis", "002", 0.15))
    for condition, sid, noise in subjects:
        for seq in ("t1", "t2"):
            arr = np.zeros((n_slices, h, w, n_t), dtype=np.float32)
            base = 0.5 + 0.3 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
            for z in range(n_slices):
                decay = np.exp(-t / (3.0 + z))[np.newaxis, np.newaxis, :]
                arr[z] = base[..., np.newaxis] * decay + noise * gen.standard_normal((h, w, n_t))
            dwi = os.path.join(data_dir, condition, sid, "dwi")
            os.makedirs(dwi, exist_ok=True)
            nib.save(nib.Nifti1Image(arr, np.eye(4)), os.path.join(dwi, f"fse_{seq}.nii"))

    for condition, sid, _ in subjects:
        for seq, sequence in (("t1", "T1"), ("t2", "T2")):
            for slice_idx in (0, 1):
                for letter, vertices in letter_boxes.items():
                    meta = {
                        "version": 1,
                        "condition": condition,
                        "subject_id": sid,
                        "sequence": sequence,
                        "slice_index": slice_idx,
                        "letter": letter,
                        "erosion_k": 3,
                        "vertices_rc": vertices,
                        "image_shape": [h, w],
                    }
                    out = os.path.join(
                        sampling_dir,
                        condition,
                        sid,
                        "dwi",
                        f"fse_{seq}_slice{slice_idx:02d}_{letter}_domain.json",
                    )
                    save_domain_annotation(out, meta, vertices_to_mask(vertices, (h, w)), 3)
    return data_dir, sampling_dir


def parse_metrics(arg: str) -> list[str]:
    if arg == "ncc":
        return ["ncc"]
    if arg == "all":
        return ["ncc", "intensity", "local_diff"]
    raise ValueError(arg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed-sensitivity batch (clamped region growing).")
    parser.add_argument("--N", type=int, default=100, help="Number of random-seed runs")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed")
    parser.add_argument("--tolerance", type=float, default=0.1, help="Region-growing tolerance")
    parser.add_argument("--data-dir", default="Data")
    parser.add_argument("--sampling-dir", default="Data_sampling")
    parser.add_argument("--output", default="seed_sensitivity_out")
    parser.add_argument(
        "--erosion-k",
        type=int,
        default=None,
        help="Seed-domain erosion k; overrides erosion_k in every annotation JSON when given "
        "(omit to use the JSON value, default 3)",
    )
    parser.add_argument("--letters", default="A,D,E", help="Comma-separated panel letters")
    parser.add_argument("--metrics", default="ncc", choices=["ncc", "all"])
    parser.add_argument("--viz-run", type=int, default=None, help="Run index 0..N-1 for optional PNG overlay")
    parser.add_argument("--viz-subject", default=None, help="Subject id e.g. H_001 for --viz-run")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run on synthetic Data/ + Data_sampling/ in a temp directory",
    )
    args = parser.parse_args(argv)

    if args.N < 1:
        parser.error("--N must be >= 1")
    if args.viz_run is not None:
        if not 0 <= args.viz_run < args.N:
            parser.error(f"--viz-run must be in 0..{args.N - 1}")
        if args.viz_subject is None and not args.mock:
            parser.error("--viz-run requires --viz-subject (e.g. H_001)")

    mock_tmp = None
    if args.mock:
        mock_tmp = tempfile.mkdtemp(prefix="seed_sens_mock_")
        data_dir, sampling_dir = create_mock_fixture(mock_tmp)
        args.viz_subject = args.viz_subject or "H_001"
    else:
        data_dir, sampling_dir = args.data_dir, args.sampling_dir

    os.makedirs(args.output, exist_ok=True)
    log_path = os.path.join(args.output, "seed_sensitivity.log")
    log = logging.getLogger("seed_sensitivity")
    log.setLevel(logging.INFO)
    log.propagate = False
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_path, mode="w"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        log.addHandler(handler)

    letters = [x.strip().upper() for x in args.letters.split(",") if x.strip()]
    panels = generate_panels(letters, min_size=1, include_ratios_div="E" if "E" in letters else None)
    metrics = parse_metrics(args.metrics)

    if args.erosion_k is not None and args.erosion_k < 0:
        parser.error("--erosion-k must be >= 0")
    domain_tree = scan_sampling_domains(
        sampling_dir, letters="".join(letters), erosion_k_override=args.erosion_k
    )
    if args.erosion_k is not None:
        log.info("Seed-domain erosion k=%d (overrides annotation JSON values)", args.erosion_k)
    if not domain_tree:
        log.error("No domain JSON files under %s", sampling_dir)
        if mock_tmp:
            shutil.rmtree(mock_tmp, ignore_errors=True)
        return 1

    log.info("Loaded %d subject/sequence domain groups", len(domain_tree))
    log.info("Panels: %s | Metrics: %s | N=%d", [p[0] for p in panels], metrics, args.N)

    print("Loading NIfTI data...")
    dataset = load_data_from_directory(data_dir)
    domain_tree = validate_domains(domain_tree, dataset, log)
    if not domain_tree:
        log.error("No usable annotations after matching against %s", data_dir)
        if mock_tmp:
            shutil.rmtree(mock_tmp, ignore_errors=True)
        return 1

    all_run_rows: list[dict] = []
    master_rng = np.random.default_rng(args.seed)
    viz_masks = None

    for run_idx in range(args.N):
        run_seed = int(master_rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(run_seed)
        log.info("Run %d/%d (index %d, rng seed %d)", run_idx + 1, args.N, run_idx, run_seed)
        run_masks = grow_run_masks(domain_tree, dataset, args.tolerance, rng, log)
        if run_idx == args.viz_run:
            viz_masks = run_masks
        rows = run_one_simulation(
            metrics, panels, domain_tree, dataset, args.tolerance, rng, log, run_masks=run_masks
        )
        for row in rows:
            row["run_index"] = run_idx
            row["run_seed"] = run_seed
        all_run_rows.extend(rows)

    summary = cohort_aggregate(all_run_rows, log)

    json_path = os.path.join(args.output, "seed_sensitivity_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "panels": [p[0] for p in panels],
                "per_run": all_run_rows,
                "cohort_summary": summary,
            },
            f,
            indent=2,
        )

    csv_path = os.path.join(args.output, "seed_sensitivity_summary.csv")
    fieldnames = [
        "metric",
        "panel",
        "axis",
        "mean_H",
        "mean_O",
        "diff_O_minus_H",
        "pct",
        "frac_runs_O_gt_H",
        "N_ok",
        "n_H",
        "n_O",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    log.info("Wrote %s and %s", json_path, csv_path)

    if args.viz_run is not None:
        maybe_visualize(
            args.output,
            args.viz_run,
            args.viz_subject,
            viz_masks,
            domain_tree,
            dataset,
            log,
        )

    if mock_tmp:
        shutil.rmtree(mock_tmp, ignore_errors=True)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())