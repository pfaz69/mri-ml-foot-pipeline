#!/usr/bin/env python3
"""
Test whether the reference H-vs-O pattern (Marco) holds across the seed-sensitivity runs.

Reads the JSON written by run_seed_sensitivity.py and, for every panel/axis of the
reference pattern, computes per run Cohen's d (O - H, pooled SD) and the two-sided
Mann-Whitney U p-value. A run "confirms" when the sign of O - H matches the expected
sign AND (|d| >= --d-min OR p < --alpha).

Usage:
    python analyze_seed_pattern.py
    python analyze_seed_pattern.py --input seed_sensitivity_out/seed_sensitivity_summary.json
    python analyze_seed_pattern.py --mock --N 5 --output /tmp/seed_pattern_mock

The N runs only resample the region-growing seeds on the same subjects: they measure
seed variability, not subject sampling variability.

See docs/protocollo-sampling-seme.md (section "Analisi del pattern").
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile

import numpy as np

try:
    from scipy.stats import mannwhitneyu as _scipy_mannwhitneyu
except ImportError:  # pragma: no cover - exercised via the forced-fallback test
    _scipy_mannwhitneyu = None

REPO = os.path.dirname(os.path.abspath(__file__))

DEFAULT_PATTERN = (
    "A/E:te:O>H,D/E:te:O>H,AD/E:te:O>H,"
    "A/E:tr:H>O,D/E:tr:H>O,AD/E:tr:H>O,"
    "A:te:O>H,D:te:O>H"
)
DEFAULT_REFERENCES = "Marco=Marcos_results,Alessandra=Alessandras_results"

SEED_ONLY_NOTE = (
    "Gli N run ricampionano solo i semi del region growing sugli stessi soggetti: "
    "misurano la variabilita' dovuta al seme, non quella del campionamento dei soggetti."
)

# metric -> (subdir, single-panel file template, ratio file)
REFERENCE_LAYOUT = {
    "ncc": ("comparison_results", "dissimilarity_ncc_{panel}.json", "ncc_ratios_E.json"),
    "intensity": ("intensity_comparison", "intensity_{panel}.json", "intensity_ratios_E.json"),
    "local_diff": ("local_diff_comparison", "local_diff_{panel}.json", "localdiff_ratios_E.json"),
}


# --- pattern -----------------------------------------------------------------


def parse_pattern(spec: str) -> list[tuple[str, str, int]]:
    """'A/E:te:O>H,A/E:tr:H>O' -> [(panel, axis, +1 for O>H / -1 for H>O), ...]."""
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3:
            raise ValueError(f"pattern entry {item!r}: expected PANEL:AXIS:O>H|H>O")
        panel, axis, direction = parts[0].upper(), parts[1].lower(), parts[2].upper()
        if axis not in ("tr", "te"):
            raise ValueError(f"pattern entry {item!r}: axis must be tr or te")
        if direction not in ("O>H", "H>O"):
            raise ValueError(f"pattern entry {item!r}: direction must be O>H or H>O")
        out.append((panel, axis, 1 if direction == "O>H" else -1))
    if not out:
        raise ValueError("empty pattern")
    return out


def direction_label(sign: int) -> str:
    return "O>H" if sign > 0 else "H>O"


# --- statistics --------------------------------------------------------------


def cohens_d(h: list[float], o: list[float]) -> float:
    """(mean_O - mean_H) / pooled SD (ddof=1). NaN if undefined."""
    nh, no = len(h), len(o)
    if nh < 1 or no < 1 or nh + no < 3:
        return float("nan")
    h_arr, o_arr = np.asarray(h, float), np.asarray(o, float)
    ss = ((h_arr - h_arr.mean()) ** 2).sum() + ((o_arr - o_arr.mean()) ** 2).sum()
    sd = math.sqrt(ss / (nh + no - 2))
    diff = float(o_arr.mean() - h_arr.mean())
    if sd == 0:
        return 0.0 if diff == 0 else float("nan")
    return diff / sd


def _mannwhitney_normal(h: list[float], o: list[float]) -> float:
    """Two-sided Mann-Whitney U p-value, normal approximation with tie and continuity correction."""
    nh, no = len(h), len(o)
    data = np.concatenate([np.asarray(o, float), np.asarray(h, float)])
    order = np.argsort(data, kind="mergesort")
    ranks = np.empty(len(data))
    sorted_vals = data[order]
    i = 0
    tie_term = 0.0
    while i < len(data):
        j = i
        while j + 1 < len(data) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        tie_term += t**3 - t
        i = j + 1
    u = ranks[:no].sum() - no * (no + 1) / 2.0
    n = nh + no
    mu = nh * no / 2.0
    var = nh * no / 12.0 * ((n + 1) - tie_term / (n * (n - 1)))
    if var <= 0:
        return 1.0
    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    return float(min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0))))


def mannwhitney_p(h: list[float], o: list[float], use_scipy: bool = True) -> float:
    """Two-sided p-value; scipy (exact/auto) when available, else normal approximation."""
    if len(h) < 1 or len(o) < 1:
        return float("nan")
    if use_scipy and _scipy_mannwhitneyu is not None:
        return float(_scipy_mannwhitneyu(o, h, alternative="two-sided").pvalue)
    return _mannwhitney_normal(h, o)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def run_confirms(sign_ok: bool, d: float, p: float, d_min: float, alpha: float) -> bool:
    if not sign_ok:
        return False
    big = not math.isnan(d) and abs(d) >= d_min
    sig = not math.isnan(p) and p < alpha
    return big or sig


# --- reference results (Marco / Alessandra) ----------------------------------


def load_reference_values(ref_dir: str, metric: str, panel: str, axis: str):
    """Per-subject (H, O) values from main_* JSON output, or None if not found."""
    if metric not in REFERENCE_LAYOUT:
        return None
    subdir, single_tpl, ratio_file = REFERENCE_LAYOUT[metric]
    key = f"{axis}_values"
    if "/" in panel:
        path = os.path.join(ref_dir, subdir, ratio_file)
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            entries = json.load(f)
        entry = next((e for e in entries if e.get("label") == panel), None)
    else:
        path = os.path.join(ref_dir, subdir, panel, single_tpl.format(panel=panel))
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            entry = json.load(f)
    if entry is None:
        return None
    return list(entry["healthy"][key]), list(entry["osteoporosis"][key])


def reference_stats(references: dict[str, str], metric: str, panel: str, axis: str, use_scipy: bool) -> dict:
    out = {}
    for name, ref_dir in references.items():
        vals = load_reference_values(ref_dir, metric, panel, axis)
        if vals is None:
            out[name] = None
            continue
        h, o = vals
        out[name] = {
            "d": cohens_d(h, o),
            "p": mannwhitney_p(h, o, use_scipy),
            "n_H": len(h),
            "n_O": len(o),
        }
    return out


def parse_references(spec: str) -> dict[str, str]:
    refs = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, path = item.partition("=")
        if not path:
            raise ValueError(f"reference {item!r}: expected NAME=DIR")
        if not os.path.isabs(path) and not os.path.isdir(path):
            path = os.path.join(REPO, path)
        refs[name.strip()] = path
    return refs


# --- analysis ----------------------------------------------------------------


def _percentile(vals: list[float], q: float) -> float:
    finite = [v for v in vals if not math.isnan(v)]
    return float(np.percentile(finite, q)) if finite else float("nan")


def analyze(
    summary: dict,
    pattern: list[tuple[str, str, int]],
    metric: str = "ncc",
    d_min: float = 0.5,
    alpha: float = 0.05,
    references: dict[str, str] | None = None,
    use_scipy: bool = True,
) -> dict:
    references = references or {}
    per_run = [r for r in summary.get("per_run", []) if r.get("metric") == metric]
    has_values = any("values_H" in r for r in per_run)
    rows = []
    for panel, axis, expected in pattern:
        runs = [
            r for r in per_run
            if r["panel"] == panel and r["axis"] == axis
            and r.get("mean_H") is not None and r.get("mean_O") is not None
        ]
        ds, ps, n_sign, n_conf = [], [], 0, 0
        for r in runs:
            diff = r["mean_O"] - r["mean_H"]
            sign_ok = diff * expected > 0
            if "values_H" in r:
                h, o = list(r["values_H"].values()), list(r["values_O"].values())
                d, p = cohens_d(h, o), mannwhitney_p(h, o, use_scipy)
            else:
                d = p = float("nan")
            ds.append(d)
            ps.append(p)
            n_sign += sign_ok
            n_conf += run_confirms(sign_ok, d, p, d_min, alpha)
        n = len(runs)
        lo, hi = wilson_ci(n_conf, n)
        frac_conf = n_conf / n if n else float("nan")
        rows.append(
            {
                "metric": metric,
                "panel": panel,
                "axis": axis,
                "expected": direction_label(expected),
                "N_runs": n,
                "n_confirm": n_conf,
                "frac_confirm": frac_conf,
                "ci95_low": lo,
                "ci95_high": hi,
                "frac_sign_match": n_sign / n if n else float("nan"),
                "d_median": _percentile(ds, 50),
                "d_p05": _percentile(ds, 5),
                "d_p95": _percentile(ds, 95),
                "p_median": _percentile(ps, 50),
                "verdict": "CONFERMATO" if n and frac_conf > 0.5 else "NON CONFERMATO",
                "references": reference_stats(references, metric, panel, axis, use_scipy),
            }
        )
    n_ok = sum(r["verdict"] == "CONFERMATO" for r in rows)
    return {
        "metric": metric,
        "d_min": d_min,
        "alpha": alpha,
        "pattern": [f"{p}:{a}:{direction_label(s)}" for p, a, s in pattern],
        "mannwhitney_backend": "scipy" if use_scipy and _scipy_mannwhitneyu is not None else "normal_approx",
        "per_run_has_subject_values": has_values,
        "rows": rows,
        "overall": {
            "panels_confirmed": n_ok,
            "panels_total": len(rows),
            "verdict": "CONFERMATO" if n_ok > len(rows) / 2 else "NON CONFERMATO",
        },
        "note": SEED_ONLY_NOTE,
    }


# --- output ------------------------------------------------------------------


def _fmt(x, nd=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def _fmt_p(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.3f}" if x >= 0.001 else f"{x:.1e}"


def format_table(result: dict) -> str:
    ref_names = []
    for r in result["rows"]:
        for name in r["references"]:
            if name not in ref_names:
                ref_names.append(name)
    header = ["pannello", "asse", "atteso", "N", "conferma [IC95%]", "segno ok",
              "d mediana [p5, p95]", "p mediana"]
    for name in ref_names:
        header += [f"d {name}", f"p {name}"]
    header.append("verdetto")
    lines = []
    for r in result["rows"]:
        line = [
            r["panel"], r["axis"].upper(), r["expected"], str(r["N_runs"]),
            f"{_fmt(r['frac_confirm'])} [{_fmt(r['ci95_low'])}, {_fmt(r['ci95_high'])}]",
            _fmt(r["frac_sign_match"]),
            f"{_fmt(r['d_median'])} [{_fmt(r['d_p05'])}, {_fmt(r['d_p95'])}]",
            _fmt_p(r["p_median"]),
        ]
        for name in ref_names:
            ref = r["references"].get(name)
            line += [_fmt(ref["d"]) if ref else "n/a", _fmt_p(ref["p"]) if ref else "n/a"]
        line.append(r["verdict"])
        lines.append(line)
    widths = [max(len(h), *(len(l[i]) for l in lines)) if lines else len(h) for i, h in enumerate(header)]
    out = [
        f"Metrica: {result['metric']} | conferma = segno atteso E (|d| >= {result['d_min']} "
        f"O p < {result['alpha']}) | Mann-Whitney: {result['mannwhitney_backend']}",
        "  ".join(h.ljust(w) for h, w in zip(header, widths)),
        "  ".join("-" * w for w in widths),
    ]
    out += ["  ".join(c.ljust(w) for c, w in zip(l, widths)) for l in lines]
    ov = result["overall"]
    out.append("")
    out.append(
        f"Verdetto complessivo (maggioranza dei pannelli): {ov['verdict']} "
        f"({ov['panels_confirmed']}/{ov['panels_total']} pannelli confermati)"
    )
    if not result["per_run_has_subject_values"]:
        out.append(
            "ATTENZIONE: il JSON non contiene i valori per soggetto (values_H/values_O): "
            "d e p non calcolabili, rilanciare ./run_seed_sensitivity.sh con la versione aggiornata."
        )
    out.append("Nota: " + result["note"])
    return "\n".join(out)


CSV_FIELDS = [
    "metric", "panel", "axis", "expected", "N_runs", "n_confirm", "frac_confirm",
    "ci95_low", "ci95_high", "frac_sign_match", "d_median", "d_p05", "d_p95", "p_median", "verdict",
]


def write_outputs(result: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    ref_names = []
    for r in result["rows"]:
        for name in r["references"]:
            if name not in ref_names:
                ref_names.append(name)
    csv_path = os.path.join(out_dir, "seed_pattern_analysis.csv")
    fields = CSV_FIELDS[:-1] + [f"{k}_{n}" for n in ref_names for k in ("d", "p")] + ["verdict"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in result["rows"]:
            row = {k: r[k] for k in CSV_FIELDS}
            for n in ref_names:
                ref = r["references"].get(n)
                row[f"d_{n}"] = ref["d"] if ref else ""
                row[f"p_{n}"] = ref["p"] if ref else ""
            w.writerow(row)
    json_path = os.path.join(out_dir, "seed_pattern_analysis.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_nan_to_none(result), f, indent=2, allow_nan=False)
    return csv_path, json_path


def _nan_to_none(obj):
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


# --- CLI ---------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verifica del pattern H vs O sui run di seed-sensitivity.")
    parser.add_argument("--input", default="seed_sensitivity_out/seed_sensitivity_summary.json")
    parser.add_argument("--output", default=None, help="Output dir (default: directory of --input)")
    parser.add_argument("--metric", default="ncc", choices=sorted(REFERENCE_LAYOUT))
    parser.add_argument("--pattern", default=DEFAULT_PATTERN, help="PANEL:AXIS:O>H|H>O, comma-separated")
    parser.add_argument("--d-min", type=float, default=0.5, help="Minimum |Cohen's d| to confirm")
    parser.add_argument("--alpha", type=float, default=0.05, help="Mann-Whitney p threshold to confirm")
    parser.add_argument("--references", default=DEFAULT_REFERENCES, help="NAME=DIR, comma-separated")
    parser.add_argument("--no-references", action="store_true")
    parser.add_argument("--no-scipy", action="store_true", help="Force the normal-approximation Mann-Whitney")
    parser.add_argument("--mock", action="store_true", help="Run run_seed_sensitivity.py --mock first, then analyze")
    parser.add_argument("--N", type=int, default=5, help="Runs for --mock")
    args = parser.parse_args(argv)

    try:
        pattern = parse_pattern(args.pattern)
        references = {} if args.no_references else parse_references(args.references)
    except ValueError as exc:
        parser.error(str(exc))

    if args.mock:
        import run_seed_sensitivity

        mock_out = args.output or tempfile.mkdtemp(prefix="seed_pattern_mock_")
        rc = run_seed_sensitivity.main(["--mock", "--N", str(args.N), "--output", mock_out])
        if rc != 0:
            return rc
        args.input = os.path.join(mock_out, "seed_sensitivity_summary.json")
        args.output = mock_out

    if not os.path.isfile(args.input):
        print(f"File non trovato: {args.input} (eseguire prima ./run_seed_sensitivity.sh)", file=sys.stderr)
        return 1
    with open(args.input, encoding="utf-8") as f:
        summary = json.load(f)

    result = analyze(
        summary, pattern, args.metric, args.d_min, args.alpha, references, use_scipy=not args.no_scipy
    )
    result["input"] = os.path.abspath(args.input)
    print(format_table(result))
    csv_path, json_path = write_outputs(result, args.output or os.path.dirname(os.path.abspath(args.input)))
    print(f"\nScritti {csv_path} e {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
