"""Tests for analyze_seed_pattern.py and the per-subject values in run_seed_sensitivity.py."""

import csv
import json
import logging
import math
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from scipy.stats import mannwhitneyu

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import analyze_seed_pattern as asp  # noqa: E402
import run_seed_sensitivity as rss  # noqa: E402
from data_loading import load_data_from_directory  # noqa: E402
from sampling_io import scan_sampling_domains  # noqa: E402


def _row(panel, axis, h, o, run=0):
    return {
        "metric": "ncc", "panel": panel, "axis": axis, "run_index": run,
        "mean_H": float(np.mean(list(h.values()))) if h else None,
        "mean_O": float(np.mean(list(o.values()))) if o else None,
        "n_H": len(h), "n_O": len(o), "values_H": h, "values_O": o,
    }


# --- per-subject values in the batch ----------------------------------------


def test_run_rows_store_subject_values_and_std(tmp_path):
    data_dir, sampling_dir = rss.create_mock_fixture(str(tmp_path))
    dataset = load_data_from_directory(data_dir)
    log = logging.getLogger("seed_pattern_test")
    tree = rss.validate_domains(scan_sampling_domains(sampling_dir, letters="ADE"), dataset, log)
    panels = rss.generate_panels(["A", "D", "E"], include_ratios_div="E")
    rows = rss.run_one_simulation(["ncc"], panels, tree, dataset, 0.1, np.random.default_rng(3), log)
    for r in rows:
        assert set(r["values_H"]) <= {"H_001", "H_003"} and set(r["values_O"]) <= {"O_002"}
        assert r["n_H"] == len(r["values_H"]) and r["n_O"] == len(r["values_O"])
        assert r["mean_H"] == pytest.approx(np.mean(list(r["values_H"].values())))
        if r["n_H"] >= 2:
            assert r["std_H"] == pytest.approx(np.std(list(r["values_H"].values()), ddof=1))
        assert r["std_O"] is None  # single O subject


def test_csv_summary_columns_unchanged(tmp_path):
    out = tmp_path / "o"
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "run_seed_sensitivity.py"), "--mock", "--N", "2", "--output", str(out)],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    with open(out / "seed_sensitivity_summary.csv", newline="") as f:
        header = next(csv.reader(f))
    assert header == ["metric", "panel", "axis", "mean_H", "mean_O", "diff_O_minus_H", "pct",
                      "frac_runs_O_gt_H", "N_ok", "n_H", "n_O"]
    data = json.loads((out / "seed_sensitivity_summary.json").read_text())
    assert all("values_H" in r and "std_O" in r for r in data["per_run"])


# --- statistics --------------------------------------------------------------


def test_cohens_d_pooled():
    h, o = [1.0, 2.0, 3.0], [3.0, 4.0, 5.0, 6.0]
    sp = math.sqrt((2 * np.var(h, ddof=1) + 3 * np.var(o, ddof=1)) / 5)
    assert asp.cohens_d(h, o) == pytest.approx((np.mean(o) - np.mean(h)) / sp)
    assert asp.cohens_d(o, h) == pytest.approx(-asp.cohens_d(h, o))
    assert math.isnan(asp.cohens_d([1.0], [2.0]))
    assert asp.cohens_d([1.0, 1.0], [1.0, 1.0]) == 0.0


def test_mannwhitney_scipy_and_fallback():
    gen = np.random.default_rng(0)
    h, o = list(gen.normal(0, 1, 30)), list(gen.normal(0.8, 1, 25))
    ref_asym = mannwhitneyu(o, h, alternative="two-sided", method="asymptotic").pvalue
    assert asp.mannwhitney_p(h, o) == pytest.approx(mannwhitneyu(o, h, alternative="two-sided").pvalue)
    assert asp.mannwhitney_p(h, o, use_scipy=False) == pytest.approx(ref_asym, rel=1e-9)
    tied_h, tied_o = [1, 1, 2, 2, 3], [2, 3, 3, 4, 4, 4]
    ref_tied = mannwhitneyu(tied_o, tied_h, alternative="two-sided", method="asymptotic").pvalue
    assert asp.mannwhitney_p(tied_h, tied_o, use_scipy=False) == pytest.approx(ref_tied, rel=1e-9)


def test_wilson_ci():
    lo, hi = asp.wilson_ci(80, 100)
    assert (lo, hi) == pytest.approx((0.7112, 0.8666), abs=1e-4)
    assert asp.wilson_ci(0, 10)[0] == pytest.approx(0.0) and asp.wilson_ci(10, 10)[1] == pytest.approx(1.0)


def test_parse_pattern():
    assert asp.parse_pattern("A/E:te:O>H, d:TR:h>o") == [("A/E", "te", 1), ("D", "tr", -1)]
    assert len(asp.parse_pattern(asp.DEFAULT_PATTERN)) == 8
    with pytest.raises(ValueError):
        asp.parse_pattern("A/E:xx:O>H")


# --- analysis ----------------------------------------------------------------


def test_analyze_confirm_rule_and_fractions():
    big = ({"H_1": 1.0, "H_2": 1.1, "H_3": 0.9}, {"O_1": 2.0, "O_2": 2.1, "O_3": 1.9})
    tiny = ({"H_1": 1.0, "H_2": 2.0, "H_3": 3.0}, {"O_1": 1.1, "O_2": 2.0, "O_3": 3.0})
    rows = [
        _row("A", "te", *big, run=0),
        _row("A", "te", *big, run=1),
        _row("A", "te", *tiny, run=2),               # right sign, |d| < 0.5, p large
        _row("A", "te", big[1], big[0], run=3),      # wrong sign
        _row("A", "te", {}, big[1], run=4),          # no H: excluded
    ]
    res = asp.analyze({"per_run": rows}, [("A", "te", 1)], references={})
    (r,) = res["rows"]
    assert r["N_runs"] == 4 and r["n_confirm"] == 2
    assert r["frac_confirm"] == pytest.approx(0.5)
    assert r["frac_sign_match"] == pytest.approx(0.75)
    assert r["verdict"] == "NON CONFERMATO"
    res = asp.analyze({"per_run": rows}, [("A", "te", 1)], d_min=0.01, references={})
    assert res["rows"][0]["n_confirm"] == 3 and res["rows"][0]["verdict"] == "CONFERMATO"
    res = asp.analyze({"per_run": rows}, [("A", "te", -1)], references={})
    assert res["rows"][0]["n_confirm"] == 1


def test_analyze_legacy_json_without_subject_values():
    rows = [{"metric": "ncc", "panel": "A", "axis": "te", "mean_H": 1.0, "mean_O": 2.0, "n_H": 3, "n_O": 3}]
    res = asp.analyze({"per_run": rows}, [("A", "te", 1)], references={})
    assert not res["per_run_has_subject_values"]
    assert res["rows"][0]["frac_sign_match"] == 1.0 and res["rows"][0]["n_confirm"] == 0
    assert "values_H/values_O" in asp.format_table(res)


def test_reference_values_from_marco_and_alessandra():
    refs = asp.parse_references(asp.DEFAULT_REFERENCES)
    for name, ref_dir in refs.items():
        for panel, axis, _ in asp.parse_pattern(asp.DEFAULT_PATTERN):
            h, o = asp.load_reference_values(ref_dir, "ncc", panel, axis)
            assert len(h) >= 3 and len(o) >= 3, (name, panel, axis)
    with open(os.path.join(REPO, "Marcos_results/comparison_results/A/dissimilarity_ncc_A.json")) as f:
        raw = json.load(f)
    stats = asp.reference_stats({"Marco": refs["Marco"]}, "ncc", "A", "te", True)["Marco"]
    assert stats["d"] == pytest.approx(asp.cohens_d(raw["healthy"]["te_values"], raw["osteoporosis"]["te_values"]))
    assert asp.load_reference_values(refs["Marco"], "ncc", "B", "te") is None


# --- CLI end-to-end ----------------------------------------------------------


def test_cli_mock_end_to_end(tmp_path):
    out = tmp_path / "mock"
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "run_seed_sensitivity.py"), "--mock", "--N", "4", "--output", str(out)],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "analyze_seed_pattern.py"),
         "--input", str(out / "seed_sensitivity_summary.json"), "--d-min", "0.8", "--alpha", "0.01"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "Verdetto complessivo" in proc.stdout and "d Marco" in proc.stdout and "d Alessandra" in proc.stdout
    assert "variabilita' dovuta al seme" in proc.stdout
    with open(out / "seed_pattern_analysis.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["panel"], r["axis"]) for r in rows] == [
        (p, a) for p, a, _ in asp.parse_pattern(asp.DEFAULT_PATTERN)
    ]
    assert all(r["d_Marco"] and r["d_Alessandra"] for r in rows)
    res = json.loads((out / "seed_pattern_analysis.json").read_text())
    assert res["d_min"] == 0.8 and res["alpha"] == 0.01
    assert res["per_run_has_subject_values"] and res["rows"][0]["N_runs"] >= 1


def test_cli_mock_flag_and_missing_input(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    out = tmp_path / "m"
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "analyze_seed_pattern.py"), "--mock", "--N", "2",
         "--output", str(out), "--no-references", "--no-scipy"],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "normal_approx" in proc.stdout
    assert (out / "seed_pattern_analysis.json").is_file()
    missing = subprocess.run(
        [sys.executable, os.path.join(REPO, "analyze_seed_pattern.py"), "--input", str(tmp_path / "nope.json")],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert missing.returncode == 1 and "run_seed_sensitivity.sh" in missing.stderr
