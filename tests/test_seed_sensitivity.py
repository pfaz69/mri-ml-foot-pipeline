"""Tests for the seed-sensitivity tools (run with: python -m pytest tests)."""

import csv
import logging
import os
import subprocess
import sys
from collections import deque

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from scipy.ndimage import binary_fill_holes

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import main_diff_curves  # noqa: E402
import main_diff_intensity  # noqa: E402
import run_seed_sensitivity as rss  # noqa: E402
from data_loading import load_data_from_directory  # noqa: E402
from region_growing import RegionGrower, normalize_slice  # noqa: E402
from sampling_io import erode_mask, scan_sampling_domains, vertices_to_mask  # noqa: E402
from sampling_metrics import compute_slice_metric  # noqa: E402


def marco_grow(image, seed_y, seed_x, tolerance):
    """Verbatim copy of RegionGrower.grow_from_seed from interactive_roi_segmentation_8.py (master)."""
    height, width = image.shape
    mask = np.zeros((height, width), dtype=bool)
    if not (0 <= seed_y < height and 0 <= seed_x < width):
        return mask
    seed_intensity = image[seed_y, seed_x]
    visited = np.zeros((height, width), dtype=bool)
    queue = deque([(seed_y, seed_x)])
    visited[seed_y, seed_x] = True
    while queue:
        y, x = queue.popleft()
        if abs(image[y, x] - seed_intensity) <= tolerance:
            mask[y, x] = True
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
    return binary_fill_holes(mask)


@pytest.fixture
def log():
    logger = logging.getLogger("seed_sensitivity_test")
    logger.addHandler(logging.NullHandler())
    return logger


@pytest.fixture(scope="module")
def mock_tree(tmp_path_factory):
    base = tmp_path_factory.mktemp("mock")
    data_dir, sampling_dir = rss.create_mock_fixture(str(base))
    dataset = load_data_from_directory(data_dir)
    tree = scan_sampling_domains(sampling_dir, letters="ADE")
    tree = rss.validate_domains(tree, dataset, logging.getLogger("x"))
    return data_dir, sampling_dir, dataset, tree


# --- region growing ---------------------------------------------------------


@pytest.mark.parametrize("tol", [0.05, 0.1, 0.3])
def test_grower_without_clamp_matches_marco(tol):
    gen = np.random.default_rng(1)
    for _ in range(5):
        img = normalize_slice(gen.random((40, 50)) + np.linspace(0, 2, 50)[None, :])
        sy, sx = int(gen.integers(40)), int(gen.integers(50))
        np.testing.assert_array_equal(
            RegionGrower(img, tol).grow_from_seed(sy, sx), marco_grow(img, sy, sx, tol)
        )


def test_interactive_tool_uses_shared_grower():
    import interactive_roi_segmentation_8 as tool

    assert tool.RegionGrower is RegionGrower


def test_clamp_restricts_growth_to_full_polygon():
    img = np.zeros((30, 30))
    clamp = vertices_to_mask([[5, 5], [5, 20], [20, 20], [20, 5]], img.shape)
    mask = RegionGrower(img, 0.1).grow_from_seed(10, 10, clamp_mask=clamp)
    np.testing.assert_array_equal(mask, clamp)
    seed_dom = erode_mask(clamp, 3)
    assert seed_dom.sum() < clamp.sum()
    assert not RegionGrower(img, 0.1).grow_from_seed(0, 0, clamp_mask=clamp).any()


def test_seeds_drawn_only_from_eroded_domain(monkeypatch, mock_tree):
    _, _, _, tree = mock_tree
    dom = next(iter(next(iter(tree.values())).values()))["A"]
    seen = []
    orig = RegionGrower.grow_from_seed

    def spy(self, y, x, clamp_mask=None):
        seen.append((int(y), int(x)))
        return orig(self, y, x, clamp_mask=clamp_mask)

    monkeypatch.setattr(RegionGrower, "grow_from_seed", spy)
    rng = np.random.default_rng(0)
    img = np.zeros(dom["_clamp_mask"].shape)
    for _ in range(200):
        rss.grow_letter_mask(img, dom, 0.1, rng)
    assert all(dom["_seed_domain"][y, x] for y, x in seen)
    assert len(set(seen)) > 50


# --- metrics parity ---------------------------------------------------------


def test_metrics_match_main_scripts():
    gen = np.random.default_rng(2)
    vol = gen.random((3, 20, 25, 7))
    mask = np.zeros((20, 25), dtype=bool)
    mask[3:12, 4:15] = True
    mask[15, 20] = True  # isolated voxel: < 3 neighbours, must be skipped
    s = 1
    ncc_ref = np.mean(main_diff_curves.compute_dissimilarity_for_slice(vol[s], mask, "ncc"))
    diff_ref = np.mean(main_diff_intensity.compute_local_diff_for_slice(vol[s, :, :, 0], mask))
    int_ref = np.mean(vol[s, :, :, 0][mask])
    assert compute_slice_metric("ncc", vol, s, mask) == pytest.approx(ncc_ref, rel=1e-12)
    assert compute_slice_metric("local_diff", vol, s, mask) == pytest.approx(diff_ref, rel=1e-12)
    assert compute_slice_metric("intensity", vol, s, mask) == pytest.approx(int_ref, rel=1e-12)


# --- per-run masks, panels, ratios -------------------------------------------


def test_one_seed_per_letter_shared_across_panels(mock_tree, log):
    _, _, dataset, tree = mock_tree
    rng = np.random.default_rng(7)
    run_masks = rss.grow_run_masks(tree, dataset, 0.1, rng, log)
    panels = rss.generate_panels(["A", "D", "E"], include_ratios_div="E")
    rows = rss.run_one_simulation(["ncc"], panels, tree, dataset, 0.1, rng, log, run_masks=run_masks)
    by = {(r["panel"], r["axis"]): r for r in rows}

    key = ("Healthy", "001", "T1")
    vol = rss.get_volume(dataset, key, log)
    sm = run_masks[key]

    def subj(letters):
        vals = [compute_slice_metric("ncc", vol, s, rss.union_mask(sm[s], letters)) for s in sorted(sm)]
        return float(np.mean(vals))

    a, e, ad = subj(["A"]), subj(["E"]), subj(["A", "D"])
    cache = {}
    assert rss.subject_panel_value("ncc", vol, sm, ["A"], None, cache) == pytest.approx(a)
    assert rss.subject_panel_value("ncc", vol, sm, ["A", "D"], None, cache) == pytest.approx(ad)
    assert rss.subject_panel_value("ncc", vol, sm, ["A"], "E", cache) == pytest.approx(a / e)
    assert rss.subject_panel_value("ncc", vol, sm, ["A", "D"], "E", cache) == pytest.approx(ad / e)
    assert {p for p, _ in by} == {"A", "D", "E", "AD", "A/E", "D/E", "AD/E"}
    assert by[("AD", "tr")]["n_H"] == 2 and by[("AD", "tr")]["n_O"] == 1


def test_failed_letter_skips_slice_for_combined_and_ratio_panels(log):
    vol = np.random.default_rng(3).random((2, 10, 10, 5))
    m = np.zeros((10, 10), dtype=bool)
    m[2:8, 2:8] = True
    slice_masks = {0: {"A": m, "E": m}, 1: {"A": m, "D": m, "E": m}}
    a1 = compute_slice_metric("ncc", vol, 1, m)
    a0 = compute_slice_metric("ncc", vol, 0, m)
    assert rss.subject_panel_value("ncc", vol, slice_masks, ["A", "D"], None, {}) == pytest.approx(a1)
    assert rss.subject_panel_value("ncc", vol, slice_masks, ["A"], None, {}) == pytest.approx((a0 + a1) / 2)
    assert rss.subject_panel_value("ncc", vol, slice_masks, ["A", "D"], "E", {}) == pytest.approx(1.0)
    assert rss.subject_panel_value("ncc", vol, {0: {"A": m}}, ["A"], "E", {}) is None
    assert rss.subject_panel_value("ncc", vol, {0: {"A": m}}, ["A", "D"], None, {}) is None


# --- aggregation ------------------------------------------------------------


def test_cohort_aggregate_sign_pct_frac_and_n(log):
    rows = [
        {"metric": "ncc", "panel": "A", "axis": "tr", "mean_H": 1.0, "mean_O": 1.5, "n_H": 3, "n_O": 2},
        {"metric": "ncc", "panel": "A", "axis": "tr", "mean_H": 1.0, "mean_O": 0.9, "n_H": 2, "n_O": 2},
        {"metric": "ncc", "panel": "A", "axis": "tr", "mean_H": 2.0, "mean_O": None, "n_H": 3, "n_O": 0},
        {"metric": "ncc", "panel": "D", "axis": "te", "mean_H": None, "mean_O": 1.0, "n_H": 0, "n_O": 1},
    ]
    (s,) = rss.cohort_aggregate(rows, log)
    assert s["mean_H"] == pytest.approx(1.0)
    assert s["mean_O"] == pytest.approx(1.2)
    assert s["diff_O_minus_H"] == pytest.approx(0.2)
    assert s["pct"] == pytest.approx(20.0)
    assert s["frac_runs_O_gt_H"] == pytest.approx(0.5)
    assert s["N_ok"] == 2
    assert (s["n_H"], s["n_O"]) == (2, 2)


# --- validation / failure logging --------------------------------------------


def test_missing_volume_and_bad_slice_are_logged_not_crashing(mock_tree, caplog):
    _, sampling_dir, dataset, _ = mock_tree
    tree = scan_sampling_domains(sampling_dir, letters="ADE")
    tree[("Healthy", "999", "T1")] = tree[("Healthy", "001", "T1")]
    tree[("Healthy", "001", "T2")] = {**tree[("Healthy", "001", "T2")], 99: tree[("Healthy", "001", "T2")][0]}
    logger = logging.getLogger("seed_sensitivity_caplog")
    with caplog.at_level(logging.WARNING, logger="seed_sensitivity_caplog"):
        valid = rss.validate_domains(tree, dataset, logger)
    assert ("Healthy", "999", "T1") not in valid
    assert 99 not in valid[("Healthy", "001", "T2")]
    assert "H_999" in caplog.text and "slice 99" in caplog.text


def test_subject_needs_both_t1_and_t2(mock_tree, caplog):
    _, sampling_dir, dataset, _ = mock_tree
    tree = scan_sampling_domains(sampling_dir, letters="ADE")
    del tree[("Osteoporosis", "002", "T2")]
    t2_backup = dataset.subject_data["H_003"]["t2"]
    dataset.subject_data["H_003"]["t2"] = None
    logger = logging.getLogger("seed_sensitivity_caplog")
    try:
        with caplog.at_level(logging.WARNING, logger="seed_sensitivity_caplog"):
            valid = rss.validate_domains(tree, dataset, logger)
    finally:
        dataset.subject_data["H_003"]["t2"] = t2_backup
    assert sorted(valid) == [("Healthy", "001", "T1"), ("Healthy", "001", "T2")]
    assert "O_002: no usable T2" in caplog.text and "H_003: no usable T2" in caplog.text


def test_erosion_k_cli_overrides_json(mock_tree):
    _, sampling_dir, _, _ = mock_tree
    from_json = scan_sampling_domains(sampling_dir, letters="A")
    overridden = scan_sampling_domains(sampling_dir, letters="A", erosion_k_override=6)
    key = ("Healthy", "001", "T1")
    dj, do = from_json[key][0]["A"], overridden[key][0]["A"]
    assert dj["erosion_k"] == 3 and do["erosion_k"] == 6
    np.testing.assert_array_equal(dj["_seed_domain"], erode_mask(dj["_clamp_mask"], 3))
    np.testing.assert_array_equal(do["_seed_domain"], erode_mask(do["_clamp_mask"], 6))
    assert do["_seed_coords"].size < dj["_seed_coords"].size


# --- CLI ---------------------------------------------------------------------


def _run_cli(tmp_path, name, *extra, hashseed="0"):
    out = tmp_path / name
    env = {**os.environ, "PYTHONHASHSEED": hashseed, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "run_seed_sensitivity.py"), "--mock", "--N", "3",
         "--output", str(out), *extra],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    return proc, out


def _read_csv(out):
    with open(out / "seed_sensitivity_summary.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_cli_reproducible_across_processes(tmp_path):
    p1, o1 = _run_cli(tmp_path, "a", "--seed", "5", hashseed="1")
    p2, o2 = _run_cli(tmp_path, "b", "--seed", "5", hashseed="2")
    p3, o3 = _run_cli(tmp_path, "c", "--seed", "6", hashseed="1")
    assert p1.returncode == p2.returncode == p3.returncode == 0, p1.stderr + p1.stdout
    r1, r2, r3 = _read_csv(o1), _read_csv(o2), _read_csv(o3)
    assert r1 == r2
    assert r1 != r3
    assert {r["panel"] for r in r1} == {"A", "D", "E", "AD", "A/E", "D/E", "AD/E"}
    assert all(r["N_ok"] == "3" and r["n_H"] == "2" and r["n_O"] == "1" for r in r1)
    assert os.path.getsize(o1 / "seed_sensitivity.log") > 0


def test_cli_viz_run_range_and_output(tmp_path):
    bad, _ = _run_cli(tmp_path, "bad", "--viz-run", "3")
    assert bad.returncode != 0 and "--viz-run" in bad.stderr
    ok, out = _run_cli(tmp_path, "ok", "--viz-run", "2", "--viz-subject", "O_002")
    assert ok.returncode == 0, ok.stderr + ok.stdout
    assert any(f.startswith("viz_run2_O_002_slice") for f in os.listdir(out))


def test_cli_erosion_k_changes_results(tmp_path):
    p1, o1 = _run_cli(tmp_path, "k3", "--seed", "5")
    p2, o2 = _run_cli(tmp_path, "k6", "--seed", "5", "--erosion-k", "6")
    assert p1.returncode == p2.returncode == 0, p2.stderr + p2.stdout
    assert _read_csv(o1) != _read_csv(o2)
    assert "overrides annotation JSON" in (o2 / "seed_sensitivity.log").read_text()


def test_cli_metrics_all(tmp_path):
    proc, out = _run_cli(tmp_path, "all", "--metrics", "all", "--letters", "A,E")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert {r["metric"] for r in _read_csv(out)} == {"ncc", "intensity", "local_diff"}


# --- annotator (headless) ---------------------------------------------------


def test_annotator_starts_and_saves_headless(tmp_path, mock_tree):
    import matplotlib.pyplot as plt
    from types import SimpleNamespace

    import sampling_domain_annotator as sda
    from sampling_io import domain_annotation_qc_path, save_domain_annotation

    data_dir = mock_tree[0]
    sampling = str(tmp_path / "Data_sampling")
    ann = sda.SamplingDomainAnnotator(data_dir, sampling, 3)
    ann.run()
    assert ann.img_artist.get_extent() == [-0.5, 63.5, 63.5, -0.5]
    assert ann.slice_prev_button is not None and ann.vol_next_button is not None
    path_label = ann.save_path_text.get_text()
    assert "Salvataggio:" in path_label and "root:" in path_label
    assert os.path.abspath(sampling) in path_label
    assert path_label == ann._save_path_display()
    for x, y in [(10, 12), (40, 12), (40, 30), (10, 30)]:
        ann.on_click(SimpleNamespace(inaxes=ann.ax, xdata=x, ydata=y))
    ann._save_current_polygon()
    saved = scan_sampling_domains(sampling)
    (key,) = saved
    (slice_idx,) = saved[key]
    dom = saved[key][slice_idx]["A"]
    assert dom["vertices_rc"][1] == [12, 40]
    assert dom["_clamp_mask"][20, 25] and not dom["_clamp_mask"][5, 25]

    # Persisted B overlay is shown after reload (not only in-session saves).
    b_meta = {
        "version": 1,
        "condition": ann.condition,
        "subject_id": ann.subject_id,
        "sequence": ann.sequence,
        "slice_index": ann.current_slice,
        "letter": "B",
        "erosion_k": 3,
        "vertices_rc": [[5, 5], [5, 55], [55, 55], [55, 5]],
        "image_shape": [64, 64],
        "source_nifti": ann.input_path,
    }
    b_json = ann._output_json_path("B")
    save_domain_annotation(b_json, b_meta, vertices_to_mask(b_meta["vertices_rc"], (64, 64)), 3)
    ann._reload_saved_from_disk()
    assert ann.current_slice in ann.saved_slices["B"]
    assert "B" in ann._slice_domains[ann.current_slice]
    ann._redraw()
    rgb_with_b = ann.img_artist.get_array()[8, 8].copy()
    ann._slice_domains[ann.current_slice].pop("B")
    ann._redraw()
    rgb_without_b = ann.img_artist.get_array()[8, 8]
    assert not np.allclose(rgb_with_b, rgb_without_b)

    # Auto-save when switching letter with 4 corners ready (no explicit save).
    ann.current_letter = "D"
    corners_d = [(15, 15), (35, 15), (35, 35), (15, 35)]
    for x, y in corners_d:
        ann.on_click(SimpleNamespace(inaxes=ann.ax, xdata=x, ydata=y))
    ann.on_letter_change("E")
    saved = scan_sampling_domains(sampling)
    assert "D" in saved[key][slice_idx]
    assert not ann.polygon_clicks

    # Clear removes on-disk JSON + QC for current letter/slice only.
    a_json = ann._output_json_path("A")
    ann.current_letter = "A"
    ann._clear_current_annotation()
    assert not os.path.isfile(a_json)
    assert not os.path.isfile(domain_annotation_qc_path(a_json))
    rescan = scan_sampling_domains(sampling)
    assert "A" not in rescan[key][ann.current_slice]

    plt.close("all")


def test_annotator_autosave_on_slice_nav_headless(tmp_path, mock_tree):
    import matplotlib.pyplot as plt
    from types import SimpleNamespace

    import sampling_domain_annotator as sda

    data_dir = mock_tree[0]
    sampling = str(tmp_path / "Data_sampling")
    ann = sda.SamplingDomainAnnotator(data_dir, sampling, 3)
    ann.run()
    start_slice = ann.current_slice
    for x, y in [(10, 12), (40, 12), (40, 30), (10, 30)]:
        ann.on_click(SimpleNamespace(inaxes=ann.ax, xdata=x, ydata=y))
    ann._go_slice(1)
    assert len(ann.polygon_clicks) == 0
    assert ann.current_slice == start_slice + 1
    saved = scan_sampling_domains(sampling)
    (key,) = saved
    assert start_slice in saved[key]
    plt.close("all")
