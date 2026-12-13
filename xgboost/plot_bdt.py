#!/usr/bin/env python3
# Plots and performance metrics for the k-fold tau -> l h h BDT (run after train_bdt.py).
# Usage:  python3 plot_bdt.py <mode> [--output-dir DIR] [--region FILE] [--working-point KEY] [--cut X]
#         e.g.  python3 plot_bdt.py eKK                              (working point: best Punzi cut, 90% ellipse)
#               python3 plot_bdt.py eKK --working-point ellipse3     (best Punzi cut in the 3 delta ellipse)
#               python3 plot_bdt.py eKK --working-point box5 --cut 0.9   (fixed BDT cut, counted in the 5 delta box)
#         No retraining: only reads the fold scores/models of train_bdt.py. Another working point or cut writes to
#         <output_dir>/plots_<KEY>[_cut<X>], so the default report in <output_dir>/plots is kept.
# Optional: plothist (only its plot style is used; any version works, or none)
# Output: <output_dir>/plots/  ->  bdt_report_<mode>.pdf (all pages), one .pdf/.png per plot,
#                                metrics.json, regions.csv, yields.csv
# Classes: true signal, fake signal (signal file), crossfeed (other modes' signal MC, never trained on), background
# Analysis region = the 20 delta box of signal_region.C: every number, efficiency, score distribution and variable
# plot uses only candidates inside it (efficiencies relative to the box). Only the M and Delta E plots (fits, 1D,
# 2D, sculpting slices, their before/after pages) also draw the candidates outside, with the box marked.

import argparse
import json
import os
import re
import sys
import warnings

import numpy as np
import ROOT
import matplotlib
matplotlib.use("Agg")                      # no display needed
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.optimize import curve_fit
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from bdt_config import (backgrounds as background_samples, concat, delta_e, ellipse_r, event_keys, importances,
                        in_box, load_model, load_params, load_region, mass, mc_errors_branch, method, model_ext,
                        modes, n_folds, n_trees_key, parse_args, predict, read_files, train_in_box,
                        tree_name, true_signal_errors, variables, window)

warnings.filterwarnings("ignore", message="The recommended fonts")
try:
    import plothist                        # applies the plothist style if installed
    plothist.set_style("default")
except Exception:
    pass
plt.rcParams.update({"axes.labelsize": 13, "axes.titlesize": 11, "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "legend.fontsize": 9, "legend.title_fontsize": 9, "figure.titlesize": 12,   # one font scale
                     "legend.frameon": True, "legend.framealpha": 0.85, "legend.edgecolor": "white"})  # legends readable over lines

# ============================================================
# Settings
# ============================================================

# --working-point / --cut are read here (bdt_config.parse_args only knows the common options)
_wp = argparse.ArgumentParser(add_help=False)
_wp.add_argument("--working-point", default=None)
_wp.add_argument("--cut", type=float, default=None)
_wp_args, sys.argv[1:] = _wp.parse_known_args()
args = parse_args("Plots and metrics of the k-fold BDT (no retraining). Also: --working-point KEY = region whose "
                  "best Punzi cut is applied: box<k>, ellipse<k> (e.g. ellipse3, box5), ellipse90_skim, "
                  "ellipse90_bdt (default); --cut X = apply BDT > X instead of the best Punzi cut")
mode = args.mode
output_dir = args.output_dir

fold_files = [f"{output_dir}/bdt_fold{k}.root" for k in range(n_folds)]
model_files = [f"{output_dir}/bdt_{mode}_fold{k}.{model_ext}" for k in range(n_folds)]
kfold_csv = f"{output_dir}/kfold_metrics.csv"            # written by train_bdt.py
learning_curve_csv = f"{output_dir}/learning_curve.csv"  # written by train_bdt.py (optional)

# M and Delta E (branch names set in bdt_config.py) -> axis label, unit
spectators = {mass: r"$M_{\ell hh}$ [GeV/$c^2$]", delta_e: r"$\Delta E$ [GeV]"}
units = {mass: r"GeV/$c^2$", delta_e: "GeV"}   # for "Normalised / (width unit)"

# Signal region from signal_region.C: asymmetric Crystal Ball fits to the skimmed signal MC give mu, delta^L, delta^R
# of M and Delta E, and the rotation rho. Regions in the tables: the k delta box and k delta ellipse for each k in
# box_sigmas, and two 90 % ellipses inside the 20 delta box: n from the skimmed sample (signal_region.C) and n
# recomputed here on the BDT sample (the same shape; 90 % of its signal events with a candidate in the box).
box_sigmas = [3, 5, 20]
punzi_region = "ellipse90_bdt"  # working point, used in all after-cut plots: "ellipse90_bdt", "ellipse90_skim",
                                # "box20", "ellipse3", "box5", ...  (command line: --working-point KEY)
fixed_cut = None                # None = best Punzi cut in punzi_region; a number = apply BDT > fixed_cut (--cut X)
peaking_bins = 10               # bins of the BDT-score peaking check (mean background score vs M, Delta E)
before_after_in_region = True   # also make the before/after pages inside the working-point region (before_after_wp/)
punzi_a = 3.0                   # Punzi FOM = eff / (a/2 + sqrt(B))
n_bins = 50
# Regions outlined on the 2D M-Delta E plots: key -> (colour, line style). Keys as in the region table:
#   "box<k>", "ellipse<k>" (any k, e.g. "box5", "ellipse3"), "ellipse90_skim", "ellipse90_bdt".
# The zoomed 2D page shows every drawn ellipse smaller than the box.
regions_2d = {
    "box20": ("black", "--"),
    "ellipse90_skim": ("red", "-"),
    "ellipse90_bdt": ("magenta", "--"),
    "ellipse3": ("cyan", ":"),
    "ellipse5": ("orange", "-."),
}

# command-line working point / cut (override the two settings above)
default_region = punzi_region
if _wp_args.working_point:
    match = re.fullmatch(r"(box|ellipse)(\d+(?:\.\d+)?)", _wp_args.working_point)
    if match:                                          # box<k> / ellipse<k>: k is added to box_sigmas if needed
        k = float(match.group(2))
        if k not in box_sigmas:
            box_sigmas.append(k)
        punzi_region = f"{match.group(1)}{k:g}"
    elif _wp_args.working_point in ("ellipse90_skim", "ellipse90_bdt"):
        punzi_region = _wp_args.working_point
    else:
        raise SystemExit(f"--working-point {_wp_args.working_point}: use box<k>, ellipse<k>, ellipse90_skim "
                         "or ellipse90_bdt")
if _wp_args.cut is not None:
    fixed_cut = _wp_args.cut
regions_2d.setdefault(punzi_region, ("green", "-"))    # always outline the working-point region
plot_dir = f"{output_dir}/plots"
if punzi_region != default_region or fixed_cut is not None:   # keep the default report
    plot_dir += f"_{punzi_region}" + (f"_cut{fixed_cut:g}" if fixed_cut is not None else "")
perm_repeats = 3                # permutation importance: shuffles per variable (spread = error bar) ...
perm_max_candidates = 300_000   # ... on at most this many candidates of the training region (random subset)

# True signal = candidate from the signal file with mcErrors 0 or 2048 (true_signal_errors in bdt_config.py);
# fake signal = every other candidate from the signal file (incl. mcErrors = NaN, no MC match).
# All numbers (efficiencies, AUC, Punzi FOM, best cut, regions, fits) use true signal only;
# fake signal is drawn as an extra entry and listed separately in the tables.

signal_colour = "#d62728"
background_colour = "#1f77b4"
fake_colour = "#9400d3"       # fake signal: dashed dark-violet line everywhere
cross_colour = "#2ca02c"      # crossfeed: dash-dotted green line everywhere (same BF as the signal)
signal_fill, signal_edge = "#b3f6f7", "#3a75b8"        # signal in the Belle II style plots
belle2_extra = "Simulation (own work)"                 # drop "(own work)" only for approved plots
split_label = {"train": "fold-0 model, its training folds", "test": "out-of-fold, all folds"}

# Sample -> group used in all plots (samples not listed form a group of their own)
GROUP_OF = {
    "uubar": "continuum", "ddbar": "continuum", "ssbar": "continuum", "ccbar": "continuum",
    "mixed": "BBbar", "charged": "BBbar",
    "eeee": "twophoton", "eemumu": "twophoton", "eepipi": "twophoton",
    "eeKK": "twophoton", "eepp": "twophoton", "eetautau": "twophoton",
    "K0K0barISR": "ISR", "KKISR": "ISR", "pipiISR": "ISR", "pipipi0ISR": "ISR",
    "mumumumu": "fourlepton", "mumutautau": "fourlepton", "tautautautau": "fourlepton",
}
# group -> (legend label, colour); every group in GROUP_OF, and every sample not in it, needs an entry
GROUP_STYLE = {
    "taupair": (r"$\tau^+\tau^-$", "#c8372d"),
    "continuum": (r"$q\bar{q}$", "#4f9d3a"),
    "BBbar": (r"$B\bar{B}$", "#bcbd45"),
    "mumu": (r"$\mu^+\mu^-$", "#ef8636"),
    "ee": (r"$e^+e^-$", "#f5c242"),
    "gg": (r"$\gamma\gamma$", "#7f7f7f"),
    "twophoton": (r"$e^+e^-XX$ (two-photon)", "#8c5a4f"),
    "fourlepton": (r"four-lepton", "#e377c2"),
    "ISR": (r"$hh(\pi^0)\gamma_{\mathrm{ISR}}$", "#6b6ecf"),
}

# backgrounds in sampleID order (1-23), from bdt_config.py as in prepare_bdt_files.py
backgrounds = [name for name, _ in background_samples]


def sample_groups():
    """[(label, colour, [sampleIDs])] per group, in order of first appearance in `backgrounds`."""
    groups = {}
    for sample_id, name in enumerate(backgrounds, start=1):
        groups.setdefault(GROUP_OF.get(name, name), []).append(sample_id)
    return [(*GROUP_STYLE[g], ids) for g, ids in groups.items()]


def decay_label(mode):
    """'eKpi' -> '$\\tau \\to e\\, K \\pi$'"""
    lepton, hadrons = ("e", mode[1:]) if mode.startswith("e") else (r"\mu", mode[2:])
    hadrons = hadrons.replace("pi", r"\pi ").replace("K", "K ")
    return rf"$\tau \to {lepton}\, {hadrons}$"


plot_label = r"$\mathbf{Belle\ II}$ simulation (own work)" + "   " + decay_label(mode)

# ============================================================
# Load train/test samples with BDT scores
# ============================================================


def load_samples(region):
    """test = every candidate with its out-of-fold score; train = fold-0 model on its 4 training folds."""
    models = [load_model(f) for f in model_files]
    importance = dict(zip(variables, np.mean([importances(mm) for mm in models], axis=0)))
    present = set(map(str, ROOT.RDataFrame(tree_name, fold_files[0]).GetColumnNames()))
    keys = [k for k in event_keys if k in present]
    if len(keys) < len(event_keys):
        print("WARNING: event-key branches missing -> every candidate counted as one event")
    folds = [read_files([f], region, ["sampleID", mc_errors_branch] + keys) for f in fold_files]
    for k, d in enumerate(folds):
        d["score"] = predict(models[k], d)           # model k never saw fold k
        d["fold"] = np.full(len(d["score"]), k)
    test = concat(folds)
    test["event"] = (np.unique(np.column_stack([test["sampleID"]] + [test[k] for k in keys]), axis=0,
                               return_inverse=True)[1].ravel()           # one integer per event (and sample)
                     if keys else np.arange(len(test["score"])))
    train = concat(folds[1:])
    train["score"] = predict(models[0], train)
    return {"train": train, "test": test}, variables, importance, models


def subset(d, mask):
    """The candidates of d selected by mask (every array of d)."""
    return {k: v[mask] for k, v in d.items()}


def sample_sizes(test, box):
    """Candidates and events per class: all (= everything in the fold files, i.e. passing the preselection of the
    input ntuples) and inside the 20 delta box. An event counts if it has at least one candidate of that class."""
    rows = []
    for name, cls in (("true signal", test["true"]), ("fake signal", test["fake"]),
                      ("signal file (true + fake)", test["true"] | test["fake"]),
                      ("crossfeed", test["cross"]), ("background", test["bkg"])):
        row = dict(sample=name)
        for where, sel in (("all", cls), ("box", cls & box)):
            row[f"candidates_{where}"] = int(sel.sum())
            row[f"events_{where}"] = len(np.unique(test["event"][sel]))
            row[f"expected_{where}"] = float(test["EventWeight"][sel].sum()) if name == "background" else float("nan")
        rows.append(row)
    return rows


def add_classes(d):
    """Boolean masks d['true'], d['fake'], d['cross'], d['bkg']: every candidate is in exactly one of them."""
    from_signal_file = d["isSignalBDT"] == 1
    d["true"] = from_signal_file & np.isin(d[mc_errors_branch], true_signal_errors)   # NaN -> not true
    d["fake"] = from_signal_file & ~d["true"]
    d["cross"] = d["isSignalBDT"] == -1
    d["bkg"] = d["isSignalBDT"] == 0


# ============================================================
# Helpers
# ============================================================


def save(fig, name, report):
    fig.savefig(f"{plot_dir}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{plot_dir}/{name}.png", bbox_inches="tight", dpi=150)
    report.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def robust_range(*arrays, lo_q=0.005, hi_q=0.995):
    """Plot range covering 99 % of the entries, so outliers do not squash the plot."""
    values = np.concatenate([a[np.isfinite(a)] for a in arrays])
    lo, hi = np.quantile(values, [lo_q, hi_q])
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return float(lo), float(hi)


def binning(*arrays):
    """Integer variables get one bin per value, everything else n_bins equal bins."""
    lo, hi = robust_range(*arrays)
    values = np.concatenate([a[np.isfinite(a)] for a in arrays])
    if np.all(np.mod(values[:10000], 1) == 0) and hi - lo <= 40:
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5, 1.0)
    return np.linspace(lo, hi, n_bins + 1)


def make_h(x, w, bins, normalise=False):
    """Weighted histogram as a dict: bin edges, sum of weights, sum of weights squared."""
    ok = np.isfinite(x)
    w = np.broadcast_to(np.asarray(w, dtype=float), x.shape)[ok]
    if normalise and w.sum() > 0:
        w = w / w.sum()
    values, _ = np.histogram(x[ok], bins=bins, weights=w)
    variances, _ = np.histogram(x[ok], bins=bins, weights=w ** 2)
    return {"edges": np.asarray(bins, dtype=float), "values": values, "variances": variances}


def norm_hist(x, w, bins):
    """Histogram normalised to unit area (keeps correct weighted uncertainties)."""
    return make_h(x, w, bins, normalise=True)


def signal_hists(d, x, sel, bins):
    """True signal, fake signal and crossfeed among the candidates `sel`, scaled so that true + fake (the signal
    file) have unit area; crossfeed on the same scale (its EventWeight = same branching fraction as the signal).
    Returns (h_true, h_fake, h_cross, true share, fake share, crossfeed relative to the signal file)."""
    ok = sel & np.isfinite(x)
    w = d["EventWeight"]
    norm = max(w[ok & (d["true"] | d["fake"])].sum(), 1e-12)
    masks = [ok & d[c] for c in ("true", "fake", "cross")]
    return tuple(make_h(x[s], w[s] / norm, bins) for s in masks) + tuple(w[s].sum() / norm for s in masks)


def plot_cross(h, share, ax, label, **kwargs):
    """Crossfeed line (only if there is crossfeed)."""
    if share > 0:
        plot_hist(h, ax=ax, histtype="step", color=cross_colour, linestyle="-.", linewidth=1.5,
                  label=f"{label} ({share:.1%} of signal)", **kwargs)


def plot_hist(h, ax, histtype="step", **kwargs):
    """Step line or filled histogram."""
    ax.stairs(h["values"], h["edges"], fill=(histtype == "stepfilled"), **kwargs)


def plot_error_hist(h, ax, color="black", label=None):
    """Points with sqrt(sum w^2) error bars, empty bins skipped."""
    centres = 0.5 * (h["edges"][1:] + h["edges"][:-1])
    ok = h["values"] > 0
    ax.errorbar(centres[ok], h["values"][ok], yerr=np.sqrt(h["variances"][ok]), fmt="o", markersize=3,
                color=color, label=label, elinewidth=1)


def plot_comparison(h1, h2, ax, comparison="ratio", color="black", ylim=None, xlabel=None):
    """Lower panel: ratio h1/h2 (points) or pull (h1-h2)/sigma (bars)."""
    v1, v2, e1, e2 = h1["values"], h2["values"], h1["variances"], h2["variances"]
    centres = 0.5 * (h1["edges"][1:] + h1["edges"][:-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        if comparison == "pull":
            pull = np.where(e1 + e2 > 0, (v1 - v2) / np.sqrt(e1 + e2), np.nan)
            ax.stairs(np.nan_to_num(pull), h1["edges"], fill=True, color=color, alpha=0.8)
            ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        else:
            ratio = np.where(v2 > 0, v1 / v2, np.nan)
            err = np.where((v1 > 0) & (v2 > 0), ratio * np.sqrt(e1 / v1 ** 2 + e2 / v2 ** 2), np.nan)
            ax.errorbar(centres, ratio, yerr=err, fmt="o", markersize=3, color=color)
            ax.axhline(1, color="black", linestyle="--", linewidth=0.8)
    if ylim:
        ax.set_ylim(*ylim)
    if xlabel:
        ax.set_xlabel(xlabel)


def comparison_figure(figsize, height_ratios):
    fig, axes = plt.subplots(len(height_ratios), 1, figsize=figsize, sharex=True,
                             gridspec_kw={"height_ratios": height_ratios, "hspace": 0.08})
    return fig, axes


def add_text(text, ax, fontsize=10):
    ax.text(0.0, 1.01, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=fontsize)


def score_cuts():
    """BDT cuts for the scans: steps of 0.001 up to 0.99, then 1 - 10^-2 ... 1 - 10^-6 (fine near 1)."""
    return np.unique(np.concatenate([np.linspace(0, 0.99, 991), 1 - np.logspace(-2, -6, 401)]))


def cumulative_above(values, weights, cuts):
    """For every cut c: sum of weights of entries with value > c."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    above = np.append(np.cumsum(w[::-1])[::-1], 0.0)
    return above[np.searchsorted(v, cuts, side="right")]


def separation(x_sig, x_bkg, w_bkg, bins):
    """TMVA separation <S^2>: 0 = identical shapes, 1 = no overlap."""
    s, _ = np.histogram(x_sig[np.isfinite(x_sig)], bins=bins)
    ok = np.isfinite(x_bkg)
    b, _ = np.histogram(x_bkg[ok], bins=bins, weights=w_bkg[ok])
    s, b = s / max(s.sum(), 1e-12), b / max(b.sum(), 1e-12)
    m = (s + b) > 0
    return 0.5 * float(np.sum((s[m] - b[m]) ** 2 / (s[m] + b[m])))


def finish(ax, legend=True, **legend_kwargs):
    add_text(plot_label, ax=ax, fontsize=10)
    if legend:
        ax.legend(**legend_kwargs)


# ============================================================
# Metrics
# ============================================================


def sigma_eff(x, frac=0.6827):
    """Half-width of the narrowest interval containing 68.27 % of x (robust width, tails ignored)."""
    x = np.sort(x[np.isfinite(x)])
    k = int(np.ceil(frac * len(x)))
    widths = x[k - 1:] - x[:len(x) - k + 1]
    return 0.5 * float(widths.min())


def acb(x, mu, sigma_l, sigma_r, alpha_l, n_l, alpha_r, n_r):
    """Asymmetric double-sided Crystal Ball (as RooCrystalBall): Gaussian core with width sigma_l left of mu and
    sigma_r right of it, power-law tails; not normalised."""
    x = np.asarray(x, dtype=float)
    t = (x - mu) / np.where(x < mu, sigma_l, sigma_r)
    out = np.exp(-0.5 * t ** 2)
    left, right = t < -alpha_l, t > alpha_r
    out[left] = np.exp(-0.5 * alpha_l ** 2) * ((n_l / alpha_l) / (n_l / alpha_l - alpha_l - t[left])) ** n_l
    out[right] = np.exp(-0.5 * alpha_r ** 2) * ((n_r / alpha_r) / (n_r / alpha_r - alpha_r + t[right])) ** n_r
    return out


def fit_signal(x, n_fit_bins=100):
    """Binned fit: asymmetric double-sided Crystal Ball (normalised in the fit range) + flat term."""
    x = x[np.isfinite(x)]
    med = float(np.median(x))
    s0 = 0.5 * float(np.quantile(x, 0.8413) - np.quantile(x, 0.1587))
    lo = max(float(np.quantile(x, 0.002)), med - 25 * s0)
    hi = min(float(np.quantile(x, 0.998)), med + 25 * s0)
    counts, edges = np.histogram(x, bins=n_fit_bins, range=(lo, hi))
    centres = 0.5 * (edges[1:] + edges[:-1])
    width = edges[1] - edges[0]
    grid = np.linspace(lo, hi, 4001)

    def model(xx, n_sig, mu, sigma_l, sigma_r, alpha_l, n_l, alpha_r, n_r, flat):
        shape = (mu, abs(sigma_l), abs(sigma_r), abs(alpha_l), max(n_l, 1.01), abs(alpha_r), max(n_r, 1.01))
        norm = max(acb(grid, *shape).sum() * (grid[1] - grid[0]), 1e-300)   # never 0/0
        return np.nan_to_num(n_sig * width * acb(xx, *shape) / norm + flat)    # always finite

    p0 = [counts.sum(), med, 0.7 * s0, 0.7 * s0, 1.5, 3.0, 1.5, 3.0, 0.0]
    bounds = ([0, lo, 1e-3 * s0, 1e-3 * s0, 0.1, 1.01, 0.1, 1.01, 0],
              [np.inf, hi, hi - lo, hi - lo, 10, 100, 10, 100, np.inf])
    result = dict(range=(lo, hi), edges=edges, counts=counts, sigma_eff=sigma_eff(x), median=med, x=x)
    try:
        for fit_method in ("trf", "lm"):           # "lm" (MINPACK, no bounds, no LAPACK SVD) if "trf" fails
            try:
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    popt, pcov = curve_fit(model, centres, counts, p0=p0, sigma=np.sqrt(np.maximum(counts, 1)),
                                           method=fit_method, maxfev=40000,
                                           **({"bounds": bounds} if fit_method == "trf" else {}))
                break
            except Exception as error:
                print(f"Fit with method '{fit_method}' failed ({error})")
                if fit_method == "lm":
                    raise
        popt[[2, 3, 4, 6]] = np.abs(popt[[2, 3, 4, 6]])  # the model uses |sigma|, |alpha| and n >= 1.01
        popt[[5, 7]] = np.maximum(popt[[5, 7]], 1.01)
        perr = np.sqrt(np.abs(np.diag(pcov)))
        expected = model(centres, *popt)
        ok = counts > 0
        chi2 = float(np.sum((counts[ok] - expected[ok]) ** 2 / counts[ok]))
        result.update(fit_ok=True, popt=popt, model=model,
                      mu=float(popt[1]), mu_err=float(perr[1]), sigma_l=float(popt[2]), sigma_l_err=float(perr[2]),
                      sigma_r=float(popt[3]), sigma_r_err=float(perr[3]),
                      alpha_l=float(popt[4]), n_l=float(popt[5]), alpha_r=float(popt[6]), n_r=float(popt[7]),
                      chi2_ndf=chi2 / max(ok.sum() - len(popt), 1))
    except Exception as error:                     # fall back to robust estimates
        print(f"Fit failed ({error}); using median and sigma_eff")
        result.update(fit_ok=False, mu=med, mu_err=float("nan"), sigma_l=result["sigma_eff"], sigma_r=result["sigma_eff"],
                      sigma_l_err=float("nan"), sigma_r_err=float("nan"), alpha_l=float("nan"), n_l=float("nan"),
                      alpha_r=float("nan"), n_r=float("nan"), chi2_ndf=float("nan"))
    return result


def fit_spectators(samples):
    fits = {}
    for v in spectators:
        test = samples["test"]                      # every candidate once (all folds)
        fits[v] = fit_signal(test[v][test["true"]])        # fit true signal only
        f = fits[v]
        f["x_fake"] = test[v][test["fake"] & np.isfinite(test[v])]   # drawn on top, not fitted
        cross = test["cross"] & np.isfinite(test[v])
        w_signal = test["EventWeight"][test["true"]].mean()
        f["x_cross"], f["w_cross"] = test[v][cross], test["EventWeight"][cross] / w_signal   # same-BF scale
        print(f"{v:20s} BDT-sample ACB fit: mu = {f['mu']:.5g}   delta^L = {f['sigma_l']:.4g}   "
              f"delta^R = {f['sigma_r']:.4g}   chi2/ndf = {f['chi2_ndf']:.2f}")
    return fits


def ellipse_n(d, sel, r, frac):
    """As signal_region.C: the smallest n such that a fraction `frac` of the events with a candidate in `sel`
    have one with r < n (per event, the smallest r of its candidates in `sel`)."""
    r_min = np.full(d["event"].max() + 1, np.inf)
    np.minimum.at(r_min, d["event"][sel], r[sel])
    r_min = np.sort(r_min[np.isfinite(r_min)])
    if not len(r_min):
        return float("nan")                              # no true signal in the box
    return float(r_min[int(np.ceil(frac * len(r_min))) - 1])


def make_regions(d, R):
    """Every region of the tables: key -> (label, candidate mask). Every region is cut to the 20 delta box."""
    r, box = ellipse_r(d, R), in_box(d, R, R["nbox"])
    n_bdt = ellipse_n(d, d["true"] & box, r, R["frac"])
    regions = {}
    for k in box_sigmas:
        regions[f"box{k:g}"] = (f"{k:g} δ box", in_box(d, R, k))
        regions[f"ellipse{k:g}"] = (f"{k:g} δ ellipse", (r < k) & box)
    regions["ellipse90_skim"] = (f"{R['frac']:.0%} ellipse, skimmed (n = {R['n']:.2f})", (r < R["n"]) & box)
    regions["ellipse90_bdt"] = (f"{R['frac']:.0%} ellipse, BDT sample (n = {n_bdt:.2f})", (r < n_bdt) & box)
    return regions, n_bdt


def punzi_scan(test, in_region):
    """eff relative to all true signal candidates of `test` (the 20 delta box), B = expected background in the region.
    eff_fake and eff_cross (relative to all fake / crossfeed candidates) are only for display; not in the FOM."""
    sig, fake, bkg = test["true"], test["fake"], test["bkg"]
    cuts = score_cuts()
    w = test["EventWeight"]
    eff = cumulative_above(test["score"][sig & in_region], np.ones((sig & in_region).sum()), cuts) / sig.sum()
    eff_fake = (cumulative_above(test["score"][fake & in_region], np.ones((fake & in_region).sum()), cuts)
                / max(fake.sum(), 1))
    cross = test["cross"]
    eff_cross = cumulative_above(test["score"][cross & in_region], w[cross & in_region], cuts) / max(w[cross].sum(), 1e-12)
    b_exp = cumulative_above(test["score"][bkg & in_region], w[bkg & in_region], cuts)
    n_mc = cumulative_above(test["score"][bkg & in_region], np.ones((bkg & in_region).sum()), cuts)
    fom = eff / (punzi_a / 2.0 + np.sqrt(b_exp))
    return dict(cuts=cuts, eff=eff, eff_fake=eff_fake, eff_cross=eff_cross, b_exp=b_exp, n_mc=n_mc, fom=fom)


def region_table(test, regions):
    """Per region: true / fake signal, crossfeed and background before any BDT cut and at the region's own best
    Punzi cut. Also returns the Punzi scan of every region."""
    sig, fake, cross, bkg = test["true"], test["fake"], test["cross"], test["bkg"]
    w = test["EventWeight"]
    n_sig_events = len(np.unique(test["event"][sig]))
    rows, scans = {}, {}
    for key, (label, inside) in regions.items():
        scan = scans[key] = punzi_scan(test, inside)
        i = int(np.argmax(scan["fom"]))
        passed = test["score"] > scan["cuts"][i]
        rows[key] = dict(
            key=key, region=label,
            n_sig_mc=int((sig & inside).sum()), sig_eff=float((sig & inside).sum() / sig.sum()),
            sig_event_eff=len(np.unique(test["event"][sig & inside])) / max(n_sig_events, 1),
            n_fake_mc=int((fake & inside).sum()), n_cross_mc=int((cross & inside).sum()),
            n_bkg_mc=int((bkg & inside).sum()), b_expected=float(w[bkg & inside].sum()),
            best_cut=float(scan["cuts"][i]), fom=float(scan["fom"][i]),
            sig_eff_after_cut=float(scan["eff"][i]), fake_eff_after_cut=float(scan["eff_fake"][i]),
            n_fake_mc_after_cut=int((fake & inside & passed).sum()),
            n_cross_mc_after_cut=int((cross & inside & passed).sum()), cross_eff_after_cut=float(scan["eff_cross"][i]),
            cross_per_signal_after_cut=float(w[cross & inside & passed].sum()          # same BF as the signal
                                             / max(w[sig & inside & passed].sum(), 1e-12)),
            b_after_cut=float(scan["b_exp"][i]), n_bkg_mc_after_cut=int(scan["n_mc"][i]),
            n_sig_events_after_cut=len(np.unique(test["event"][sig & inside & passed])),     # events with >= 1 true
            sig_event_eff_after_cut=len(np.unique(test["event"][sig & inside & passed])) / max(n_sig_events, 1))
    return rows, scans


def auc(d, cls, sel=True):
    """Weighted ROC AUC of class mask d[cls] (true or fake signal) against background, within `sel`."""
    use = (d[cls] | d["bkg"]) & sel
    if not (d[cls] & use).any():
        return float("nan")
    return float(roc_auc_score(d[cls][use], d["score"][use], sample_weight=d["EventWeight"][use]))


def compute_metrics(samples, fits, R):
    test, train = samples["test"], samples["train"]
    m = {"train_in_box": list(train_in_box)}
    for split, d in samples.items():
        m[f"n_signal_{split}"] = int(d["true"].sum())
        m[f"n_fake_{split}"] = int(d["fake"].sum())
        m[f"n_cross_{split}"] = int(d["cross"].sum())
        m[f"n_background_{split}"] = int(d["bkg"].sum())
        m[f"auc_{split}"] = auc(d, "true")               # true signal vs background (main number)
        m[f"auc_fake_{split}"] = auc(d, "fake")          # fake signal vs background (information only)
        m[f"auc_region_{split}"] = auc(d, "true", d["use"])   # true signal vs background in the training region
    m["fake_fraction"] = m["n_fake_test"] / max(m["n_fake_test"] + m["n_signal_test"], 1)
    for name, cls in (("signal", "true"), ("fake", "fake"), ("background", "bkg")):   # training region only
        a, b = train["score"][train[cls] & train["use"]], test["score"][test[cls] & test["use"]]
        m[f"ks_p_{name}"] = float(ks_2samp(a, b).pvalue) if len(a) and len(b) else float("nan")
    m["fits"] = {v: {key: f[key] for key in ("mu", "mu_err", "sigma_l", "sigma_l_err", "sigma_r", "sigma_r_err",
                                             "sigma_eff", "alpha_l", "n_l", "alpha_r", "n_r", "chi2_ndf", "fit_ok")}
                 for v, f in fits.items()}

    # regions; working point = best Punzi cut in the region punzi_region
    regions, n_bdt = make_regions(test, R)
    m["region"] = dict(R, n_bdt=n_bdt)
    m["regions"], scans = region_table(test, regions)
    m["best_cut"] = m["regions"][punzi_region]["best_cut"] if fixed_cut is None else float(fixed_cut)
    m["signal_box"] = {v: window(R, v, R["nbox"]) for v in spectators}     # 20 delta windows, for the 1D plots
    in_wp = regions[punzi_region][1]

    # the applied working point: region + BDT cut (the region's best Punzi cut, or fixed_cut)
    sig, bkg, w = test["true"], test["bkg"], test["EventWeight"]
    sel = in_wp & (test["score"] > m["best_cut"])
    eff, b = float((sig & sel).sum() / sig.sum()), float(w[bkg & sel].sum())
    m["applied"] = dict(region=punzi_region, region_label=regions[punzi_region][0], cut=m["best_cut"],
                        cut_source="fixed (--cut)" if fixed_cut is not None else "best Punzi cut of the region",
                        sig_eff=eff, n_sig_mc=int((sig & sel).sum()),
                        n_sig_events=len(np.unique(test["event"][sig & sel])),
                        b_expected=b, n_bkg_mc=int((bkg & sel).sum()), fom=eff / (punzi_a / 2.0 + np.sqrt(b)))

    # efficiencies of the BDT cut alone, and sculpting: does the cut keep background preferentially in the box?
    sig, fake, bkg = test["true"], test["fake"], test["bkg"]
    w = test["EventWeight"]
    passed = test["score"] > m["best_cut"]
    m["signal_eff_bdt_only"] = float(passed[sig].mean())
    m["fake_eff_bdt_only"] = float(passed[fake].mean()) if fake.any() else float("nan")
    cross = test["cross"]
    m["cross_eff_bdt_only"] = float(w[cross & passed].sum() / w[cross].sum()) if cross.any() else float("nan")
    m["cross_channels"] = [modes[int(i) - 100] for i in np.unique(test["sampleID"][cross])]
    m["background_eff_bdt_only"] = float(w[bkg & passed].sum() / w[bkg].sum())
    frac_before = w[bkg & in_wp].sum() / w[bkg].sum()
    frac_after = w[bkg & in_wp & passed].sum() / max(w[bkg & passed].sum(), 1e-12)
    m["box_fraction_bkg_before"], m["box_fraction_bkg_after"] = float(frac_before), float(frac_after)
    m["box_enrichment"] = float(frac_after / frac_before) if frac_before > 0 else float("nan")
    return m, scans, in_wp


def yields_table(test, in_wp, best_cut):
    w = test["EventWeight"]
    passed = test["score"] > best_cut
    rows = []
    for sample_id, name in enumerate(backgrounds, start=1):
        s = test["bkg"] & (test["sampleID"] == sample_id)
        if not s.any():
            continue
        rows.append(dict(sample=name,
                         n_mc=int(s.sum()),
                         expected_total=float(w[s].sum()),
                         bdt_eff=float(w[s & passed].sum() / w[s].sum()),
                         expected_box_after_cut=float(w[s & passed & in_wp].sum()),
                         n_mc_box_after_cut=int((s & passed & in_wp).sum())))
    rows.sort(key=lambda r: -r["expected_total"])
    signal_rows = [("signal, true", test["true"]), ("signal, fake", test["fake"])]
    signal_rows += [(f"crossfeed {modes[int(i) - 100]}", test["cross"] & (test["sampleID"] == i))
                    for i in np.unique(test["sampleID"][test["cross"]])]
    for name, s in signal_rows:                 # no luminosity normalisation: expected yields left empty
        rows.append(dict(sample=name, n_mc=int(s.sum()), expected_total=float("nan"),
                         bdt_eff=float(passed[s].mean()) if s.any() else float("nan"),
                         expected_box_after_cut=float("nan"),
                         n_mc_box_after_cut=int((s & passed & in_wp).sum())))
    return rows


# ============================================================
# Plots
# ============================================================


def draw_table(ax, title, cells, col_labels, col_widths, cell_loc="left"):
    """Table that fills the axes exactly (so stacked tables never overlap), with a title above it."""
    ax.axis("off")
    t = ax.table(cellText=cells, colLabels=col_labels, colWidths=col_widths, cellLoc=cell_loc, bbox=[0, 0, 1, 1])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    ax.set_title(title, loc="left", fontsize=11)


def page_summary(m, rows, report):
    R, regs = m["region"], m["regions"]
    box_label = f"{R['nbox']:g} δ box"
    wp_keys = [f"box{R['nbox']:g}", "ellipse90_skim", "ellipse90_bdt"]
    short = {wp_keys[0]: f"{R['nbox']:g} δ box", "ellipse90_skim": "90% ellipse, skim",
             "ellipse90_bdt": "90% ellipse, BDT"}
    if punzi_region not in wp_keys:                              # extra column for the working-point region
        wp_keys.append(punzi_region)
        short[punzi_region] = regs[punzi_region]["region"]
    a = m["applied"]
    fmt = lambda x, f: "-" if x != x else format(x, f)          # NaN -> "-"
    sizes_rows = [[r["sample"], r["candidates_all"], r["events_all"], fmt(r["expected_all"], ".4g"),
                   r["candidates_box"], r["events_box"], fmt(r["expected_box"], ".4g")] for r in m["sample_sizes"]]
    general = [
        (f"True signal / fake signal / crossfeed / background candidates in the {box_label}",
         f"{m['n_signal_test']} / {m['n_fake_test']} / {m['n_cross_test']} / {m['n_background_test']}"),
        ("Crossfeed channels found", ", ".join(m["cross_channels"]) or "none"),
        ("Fake fraction of the signal file", f"{m['fake_fraction']:.3f}"),
        (f"Training: classes restricted to the {R['nbox']:g} δ box", ", ".join(m["train_in_box"]) or "none"),
        (f"ROC AUC true sig. vs bkg, {box_label}: fold-0 train / out-of-fold",
         f"{m['auc_train']:.4f} / {m['auc_test']:.4f}"),
        ("ROC AUC true sig. vs bkg, training region: train / out-of-fold",
         f"{m['auc_region_train']:.4f} / {m['auc_region_test']:.4f}"),
        ("KS p train vs out-of-fold, training region: true / fake / bkg",
         f"{m['ks_p_signal']:.3f} / {fmt(m['ks_p_fake'], '.3f')} / {m['ks_p_background']:.3f}"),
        ("Signal region M (ACB fit, skimmed): mu, δL, δR", f"{R['muM']:.5g},  {R['dML']:.3g},  {R['dMR']:.3g}"),
        ("Signal region ΔE (ACB fit, skimmed): mu, δL, δR", f"{R['muE']:.4g},  {R['dEL']:.3g},  {R['dER']:.3g}"),
        ("Ellipse rotation rho [deg];  90% ellipse n: skimmed / BDT sample",
         f"{np.degrees(R['rho']):.2f};   {R['n']:.3f} / {R['n_bdt']:.3f}"),
    ] + [(f"ACB fit on the BDT sample, {v}: mu, δL, δR", f"{f['mu']:.5g},  {f['sigma_l']:.3g},  {f['sigma_r']:.3g}")
         for v, f in m["fits"].items()]
    point = [("Best BDT cut (max Punzi FOM, a = %g)" % punzi_a, "best_cut", ".3f"),
             ("Punzi FOM at the best cut", "fom", ".4g"),
             ("True-signal eff.: region alone (candidates / events)", "sig_eff", ".3f"),
             ("True-signal eff.: region + BDT cut", "sig_eff_after_cut", ".3f"),
             ("Fake-signal eff.: region + BDT cut (rel. to all fake)", "fake_eff_after_cut", ".3f"),
             ("Crossfeed / true signal: region + BDT cut (same BF)", "cross_per_signal_after_cut", ".3g"),
             ("Expected background: region + BDT cut", "b_after_cut", ".3g"),
             ("Background MC candidates: region + BDT cut", "n_bkg_mc_after_cut", "d")]
    point = [[label] + [fmt(regs[k][key], f) + (f" / {regs[k]['sig_event_eff']:.3f}" if key == "sig_eff" else "")
                        for k in wp_keys] for label, key, f in point]
    applied = [
        ("Cut", f"BDT > {a['cut']:.3f}  ({a['cut_source']})"),
        ("True-signal eff.: region + cut (candidates; events with a true cand.)",
         f"{a['sig_eff']:.3f}  ({a['n_sig_mc']} cand.; {a['n_sig_events']} events)"),
        ("Expected background: region + cut (MC candidates)", f"{a['b_expected']:.3g}  ({a['n_bkg_mc']})"),
        (f"Punzi FOM at this cut (a = {punzi_a:g})", f"{a['fom']:.4g}"),
        ("True / fake signal eff. of the BDT cut alone",
         f"{m['signal_eff_bdt_only']:.3f} / {fmt(m['fake_eff_bdt_only'], '.3f')}"),
        ("Crossfeed eff. of the BDT cut alone", fmt(m["cross_eff_bdt_only"], ".3g")),
        ("Background eff. of the BDT cut alone (weighted)", f"{m['background_eff_bdt_only']:.3g}"),
        ("Bkg fraction in the region: before / after the cut",
         f"{m['box_fraction_bkg_before']:.3g} / {m['box_fraction_bkg_after']:.3g}"),
        ("Region enrichment (after / before; 1 = no sculpting)", f"{m['box_enrichment']:.2f}"),
    ]
    if a["n_bkg_mc"] < 10:
        applied.append(("WARNING: < 10 bkg MC candidates in the region at the cut", "B (and best cut) unreliable"))
    yields = [[r["sample"], r["n_mc"], fmt(r["expected_total"], ".4g"), fmt(r["bdt_eff"], ".3g"),
               fmt(r["expected_box_after_cut"], ".3g"), r["n_mc_box_after_cut"]] for r in rows]

    sizes = [len(sizes_rows), len(general), len(point), len(applied), len(yields)]
    height = 0.27 * (sum(sizes) + 5) + 3.0                       # inches: grows with the number of rows
    fig, axes = plt.subplots(5, 1, figsize=(10, height),
                             gridspec_kw={"height_ratios": [n + 1 for n in sizes], "hspace": 0.25,
                                          "top": 1 - 0.8 / height, "bottom": 0.2 / height})   # fixed margins
    fig.suptitle(f"BDT summary: {decay_label(mode)}", fontsize=14, y=0.995)
    draw_table(axes[0], f"Sample sizes: all (passing the preselection of the input ntuples) and in the {box_label} "
               "(skimmed fit); everything below uses only the box", sizes_rows,
               ["Sample", "Candidates", "Events", "Expected", "Cand. in box", "Events in box", "Exp. in box"],
               [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12], cell_loc="right")
    draw_table(axes[1], f"Training and signal region ({box_label})", general, ["Metric", "Value"], [0.6, 0.4])
    draw_table(axes[2], f"Working points: best Punzi cut in each region (applied: {regs[punzi_region]['region']})",
               point, ["Metric"] + [short[k] for k in wp_keys],
               [0.52, 0.16, 0.16, 0.16] if len(wp_keys) == 3 else [0.44, 0.14, 0.14, 0.14, 0.14])
    draw_table(axes[3], f"Applied working point: {regs[punzi_region]['region']}, BDT > {m['best_cut']:.3f}",
               applied, ["Metric", "Value"], [0.6, 0.4])
    draw_table(axes[4], f"Yields per sample in the {box_label} at BDT > {m['best_cut']:.3f}; region = "
               f"{regs[punzi_region]['region']}  (expected = sum of luminosity weights)",
               yields, ["Sample", "MC cand.", "Expected", "BDT eff.", "Exp. in region after cut",
                        "MC in region after cut"], [0.2, 0.14, 0.14, 0.14, 0.19, 0.19], cell_loc="right")
    save(fig, "summary", report)


def plot_signal_fits(fits, R, report):
    labels = list(spectators.values())
    styles = {3: ("-", "tab:green"), 5: ("--", "tab:orange"), 20: (":", "tab:purple")}
    fig, axes = plt.subplots(2, len(fits), figsize=(13, 6.5), sharex="col",
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
    for col, ((v, f), label) in enumerate(zip(fits.items(), labels)):
        ax, ax_p = axes[0, col], axes[1, col]
        width = f["edges"][1] - f["edges"][0]
        x_lo = min(f["range"][0], window(R, v, 1.1 * max(box_sigmas))[0])
        x_hi = max(f["range"][1], window(R, v, 1.1 * max(box_sigmas))[1])
        edges = np.arange(x_lo, x_hi + width, width)          # same bin width as the fit
        counts, _ = np.histogram(f["x"], bins=edges)
        centres = 0.5 * (edges[1:] + edges[:-1])
        ok = counts > 0
        ax.errorbar(centres[ok], counts[ok], yerr=np.sqrt(counts[ok]), fmt="o", markersize=2.5, color="black",
                    label=f"True signal MC ({len(f['x'])}, fitted)")
        fake_counts, _ = np.histogram(f["x_fake"], bins=edges)
        ax.stairs(fake_counts, edges, color=fake_colour, linestyle="--", linewidth=1.3,
                  label=f"Fake signal MC ({len(f['x_fake'])}, not fitted)")
        if len(f["x_cross"]):
            cross_counts, _ = np.histogram(f["x_cross"], bins=edges, weights=f["w_cross"])
            ax.stairs(cross_counts, edges, color=cross_colour, linestyle="-.", linewidth=1.3,
                      label=f"Crossfeed ({len(f['x_cross'])} MC, same BF)")
        ax.axvspan(*f["range"], color="grey", alpha=0.08, lw=0, label="fit range")
        if f["fit_ok"]:
            xx = np.linspace(*f["range"], 1000)
            ax.plot(xx, f["model"](xx, *f["popt"]), color=signal_colour, label="Asymmetric CB + flat (BDT sample)")
            if f["popt"][8] > 0.05:
                ax.plot(xx, np.full_like(xx, f["popt"][8]), color="grey", linestyle="--", linewidth=1,
                        label="flat part")
            in_fit = (centres > f["range"][0]) & (centres < f["range"][1]) & ok
            expected = f["model"](centres, *f["popt"])
            pull = np.where(in_fit, (counts - expected) / np.sqrt(np.maximum(counts, 1)), 0)
            ax_p.stairs(pull, edges, fill=True, color=signal_colour, alpha=0.7)
        ax_p.set_xlim(edges[0], edges[-1])
        ax_p.axhline(0, color="black", linewidth=0.8)
        ax_p.set_ylim(-5, 5)
        ax_p.set_yticks([-3, 0, 3])
        ax_p.set_ylabel("Pull")
        ax_p.set_xlabel(label)
        for k in box_sigmas:
            ls, colour = styles.get(k, ("-.", "grey"))
            for edge in window(R, v, k):
                if x_lo < edge < x_hi:
                    for a in (ax, ax_p):
                        a.axvline(edge, linestyle=ls, color=colour, linewidth=1)
            ax.plot([], [], linestyle=ls, color=colour, label=f"${k}\\delta$ window (skimmed fit)")
        ax.set_yscale("log")
        ax.set_ylim(0.5, max(counts.max(), fake_counts.max(), 1) * 300)
        ax.set_ylabel("Candidates / bin")
        ax.text(0.98, 0.97, f"$\\mu$ = {f['mu']:.5g} $\\pm$ {f['mu_err']:.1g}\n"
                f"$\\delta^L$ = {f['sigma_l']:.3g},  $\\delta^R$ = {f['sigma_r']:.3g}\n"
                f"$\\sigma_{{\\mathrm{{eff}}}}$ = {f['sigma_eff']:.3g}\n"
                f"$\\alpha_L$ = {f['alpha_l']:.2f},  $n_L$ = {f['n_l']:.1f}\n"
                f"$\\alpha_R$ = {f['alpha_r']:.2f},  $n_R$ = {f['n_r']:.1f}\n"
                f"$\\chi^2$/ndf = {f['chi2_ndf']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9)
        handles, labels = ax.get_legend_handles_labels()            # true-signal points first
        order = [len(handles) - 1] + list(range(len(handles) - 1))
        ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", fontsize=8)
        add_text(plot_label, ax=ax)
    save(fig, "signal_fits", report)


def page_regions(rows, R, report):
    cells = [[r["region"], r["n_sig_mc"], f"{r['sig_eff']:.3f}", f"{r['sig_event_eff']:.3f}", r["n_fake_mc"],
              r["n_cross_mc"], r["n_bkg_mc"], f"{r['b_expected']:.4g}", f"{r['best_cut']:.3f}",
              f"{r['sig_eff_after_cut']:.3f}", r["n_sig_events_after_cut"], r["n_fake_mc_after_cut"],
              r["n_cross_mc_after_cut"], f"{r['b_after_cut']:.3g}", r["n_bkg_mc_after_cut"], f"{r['fom']:.4g}"]
             for r in rows.values()]
    fig, ax = plt.subplots(figsize=(17, 0.35 * len(cells) + 1.5))
    draw_table(ax, f"Signal regions ({decay_label(mode)}): ACB fit to the skimmed sample, M: mu = {R['muM']:.5g}, "
               f"δL = {R['dML']:.3g}, δR = {R['dMR']:.3g};  ΔE: mu = {R['muE']:.3g}, δL = {R['dEL']:.3g}, "
               f"δR = {R['dER']:.3g};  ellipses rotated by {np.degrees(R['rho']):.1f} deg\n"
               f"All regions inside the {R['nbox']:g} δ box; efficiencies relative to the true signal in the box.   "
               "No BDT cut: candidates in the region (true eff.: candidates / events).   +BDT: at the region's own "
               "best Punzi cut; true sig events = events with >= 1 true-signal candidate.",
               cells, ["Region", "True sig\nMC", "True eff.\ncand.", "True eff.\nevents", "Fake sig\nMC",
                       "Cross\nMC", "Bkg\nMC", "Bkg\nexpected", "Best\nBDT cut", "True eff.\n+BDT",
                       "True sig\nev. +BDT", "Fake MC\n+BDT", "Cross MC\n+BDT", "Bkg exp.\n+BDT", "Bkg MC\n+BDT",
                       "Punzi\nFOM"],
               [0.16] + [0.056] * 15, cell_loc="center")
    save(fig, "signal_regions", report)


def plot_score_stack(test, m, report, x_range=(0.0, 1.0), name="bdt_score_stack"):
    bkg = test["bkg"]
    w = test["EventWeight"]
    bins = np.linspace(*x_range, n_bins + 1)
    total = w[bkg].sum()

    comps, labels, colours = [], [], []
    groups = sorted(sample_groups(), key=lambda g: w[bkg & np.isin(test["sampleID"], g[2])].sum())
    for label, colour, ids in groups:                     # smallest at the bottom, largest on top
        s = bkg & np.isin(test["sampleID"], ids)
        if not s.any():
            continue
        comps.append(make_h(test["score"][s], w[s], bins))
        labels.append(label)
        colours.append(colour)

    h_sig, h_fake, h_cross, _, _, f_cross = signal_hists(test, test["score"], np.ones(len(w), dtype=bool), bins)
    for h in (h_sig, h_fake, h_cross):                    # total signal (true + fake) area = total background
        h["values"] = h["values"] * total
    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(n_bins)
    variance = np.zeros(n_bins)
    for h, label, colour in zip(comps, labels, colours):
        ax.stairs(bottom + h["values"], bins, baseline=bottom, fill=True, facecolor=colour,
                  edgecolor="black", linewidth=0.3, label=label)
        bottom = bottom + h["values"]
        variance = variance + h["variances"]
    ax.stairs(bottom, bins, color="black", linewidth=1.2, label="Total background")
    err = np.sqrt(variance)
    ax.stairs(bottom + err, bins, baseline=np.clip(bottom - err, 0, None), fill=True, facecolor="none",
              edgecolor="dimgrey", hatch="////", linewidth=0, label="Bkg MC stat. unc.")
    plot_hist(h_sig, ax=ax, histtype="step", color=signal_colour, linewidth=2.0,
              label="True signal (true + fake area = total bkg)")
    plot_hist(h_fake, ax=ax, histtype="step", color=fake_colour, linewidth=1.6, linestyle="--",
              label="Fake signal (same scale as true)")
    plot_cross(h_cross, f_cross, ax, "Crossfeed, same BF")
    ax.set_xlabel("BDT output")
    ax.set_ylabel("Expected candidates / bin")
    ax.set_yscale("log")
    ax.set_xlim(*x_range)
    if x_range[0] < m["best_cut"] < x_range[1]:
        ax.axvline(m["best_cut"], color="black", linestyle="--", linewidth=1)
        ax.text(m["best_cut"], 0.6, f" best cut {m['best_cut']:.3f}", transform=ax.get_xaxis_transform(),
                fontsize=9, rotation=90, va="center", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    positive = [h["values"][h["values"] > 0] for h in comps + [h_sig, h_fake, h_cross]]
    ymin = min(v.min() for v in positive if len(v)) * 0.5
    ymax = max(v.max() for v in positive if len(v))
    ax.set_ylim(ymin, ymax * 10 ** (0.6 * np.log10(ymax / ymin)))   # top 40 % free for the legend
    handles, labs = ax.get_legend_handles_labels()       # order: signal lines, total, unc., groups largest first
    n = len(comps)
    order = list(range(n + 2, len(handles))) + [n, n + 1] + list(range(n - 1, -1, -1))
    ax.legend([handles[i] for i in order], [labs[i] for i in order], ncol=3, fontsize=8, loc="upper center",
              frameon=False)
    add_text(plot_label, ax=ax)
    save(fig, name, report)


def plot_overtraining(samples, m, report):
    bins = np.linspace(0, 1, n_bins + 1)
    fig, (ax, ax_s, ax_f, ax_b) = comparison_figure(figsize=(7, 8.5), height_ratios=[3.5, 1, 1, 1])
    h = {}
    for split in ("train", "test"):
        d = samples[split]
        h[split, "true"], h[split, "fake"], *_ = signal_hists(d, d["score"], d["use"], bins)   # training region
        h[split, "bkg"] = norm_hist(d["score"][d["bkg"] & d["use"]], 1.0, bins)
    # background: unit area; true and fake: shares of the total signal (true + fake = 1)
    for name, colour, label in (("true", signal_colour, "True sig"), ("fake", fake_colour, "Fake sig"),
                                ("bkg", background_colour, "Bkg")):
        plot_hist(h["train", name], ax=ax, histtype="stepfilled", color=colour, alpha=0.25,
                  label=f"{label}, fold-0 train")
        plot_error_hist(h["test", name], ax=ax, color=colour, label=f"{label}, out-of-fold")
    ax.set_yscale("log")
    ax.set_ylabel("Normalised candidates")
    ax.set_xlim(0, 1)
    values = np.concatenate([hh["values"] for hh in h.values()])
    y_lo, y_hi = values[values > 0].min() * 0.3, values.max()     # set by the bin contents, not error bars
    ax.set_ylim(y_lo, y_hi * (y_hi / y_lo) ** 0.45)                # top part free for the legend
    finish(ax, loc="upper center", ncol=3, fontsize=8, title_fontsize=9,
           title=f"Training region.  ROC AUC (true sig. vs bkg)  train {m['auc_region_train']:.4f}   "
                 f"test {m['auc_region_test']:.4f}")

    for a, name, colour, p, label in ((ax_s, "true", signal_colour, m["ks_p_signal"], "True pull"),
                                      (ax_f, "fake", fake_colour, m["ks_p_fake"], "Fake pull"),
                                      (ax_b, "bkg", background_colour, m["ks_p_background"], "Bkg pull")):
        plot_comparison(h["test", name], h["train", name], ax=a, comparison="pull",
                        ylim=(-5, 5), color=colour, xlabel="BDT output" if a is ax_b else None)
        a.set_yticks([-3, 0, 3])
        a.set_ylabel(label, fontsize=11)
        a.text(0.02, 0.8, f"KS p = {p:.3f}", transform=a.transAxes, fontsize=9)
        a.set_xlim(0, 1)
    save(fig, "overtraining", report)


def plot_roc(samples, m, report):
    cuts = score_cuts()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for split, style in (("train", "--"), ("test", "-")):
        d = samples[split]
        sig, fake, bkg = d["true"], d["fake"], d["bkg"]
        eff_s = cumulative_above(d["score"][sig], np.ones(sig.sum()), cuts) / sig.sum()
        eff_f = cumulative_above(d["score"][fake], np.ones(fake.sum()), cuts) / max(fake.sum(), 1)
        eff_b = cumulative_above(d["score"][bkg], d["EventWeight"][bkg], cuts) / d["EventWeight"][bkg].sum()
        eff_b = np.where(eff_b > 0, eff_b, np.nan)
        ax1.plot(cuts, eff_s, style, color=signal_colour, label=f"True signal, {split_label[split]}")
        ax1.plot(cuts, np.where(eff_f > 0, eff_f, np.nan), style, color=fake_colour,
                 label=f"Fake signal, {split_label[split]}")
        ax1.plot(cuts, eff_b, style, color=background_colour, label=f"Bkg (weighted), {split_label[split]}")
        if split == "test" and d["cross"].any():
            w_c = d["EventWeight"][d["cross"]]
            eff_c = cumulative_above(d["score"][d["cross"]], w_c, cuts) / w_c.sum()
            ax1.plot(cuts, np.where(eff_c > 0, eff_c, np.nan), "-.", color=cross_colour,
                     label=f"Crossfeed, {split_label[split]}")
        ax2.plot(eff_s, eff_b, style, color="black" if split == "test" else "grey",
                 label=f"True sig., {split_label[split]}  (AUC = {m['auc_' + split]:.4f})")
        ax2.plot(eff_f, eff_b, style, color=fake_colour, alpha=1.0 if split == "test" else 0.5,
                 label=f"Fake sig., {split_label[split]}  (AUC = {m['auc_fake_' + split]:.4f})")
    ax1.axvline(m["best_cut"], color="black", linestyle=":", linewidth=1)
    ax1.set_xlabel("BDT cut")
    ax1.set_ylabel("Efficiency of BDT > cut")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 1)
    ax2.set_xlabel("Signal efficiency (true or fake)")
    ax2.set_ylabel("Background efficiency (weighted)")
    ax2.set_yscale("log")
    ax2.set_xlim(0, 1)
    ax2.plot(m["signal_eff_bdt_only"], m["background_eff_bdt_only"], "*", color=signal_colour,
             markersize=12, label=f"best cut {m['best_cut']:.3f} (true sig.)")
    finish(ax1, loc="lower left", fontsize=8)
    finish(ax2, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "roc", report)


def plot_training_summary(samples, report):
    """(a) loss vs number of trees, training vs held-out (mean over the recorded folds, band = their spread);
    (b) background rejection vs signal efficiency (true signal vs background, weighted), training vs held-out."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    if os.path.exists(learning_curve_csv):
        rows = read_csv(learning_curve_csv)
        folds = sorted({int(r["fold"]) for r in rows})
        n = np.array(sorted({r["n_trees"] for r in rows}))
        for key, colour, label in (("loss_train", "blue", "Train"), ("loss_val", "red", "Validation")):
            table = np.full((len(folds), len(n)), np.nan)
            for r in rows:
                table[folds.index(int(r["fold"])), np.searchsorted(n, r["n_trees"])] = r[key]
            mean = np.nanmean(table, axis=0)
            ax1.plot(n, mean, color=colour, linewidth=1.3, label=label)
            if len(folds) > 1:
                ax1.fill_between(n, np.nanmin(table, axis=0), np.nanmax(table, axis=0), color=colour, alpha=0.2,
                                 lw=0)
        ax1.set_xlim(0, n.max())
        ax1.legend(title=(f"mean of folds {', '.join(map(str, folds))} (band: min-max)" if len(folds) > 1
                          else f"fold {folds[0]}"))
    else:
        ax1.text(0.5, 0.5, f"{learning_curve_csv} not found", ha="center", transform=ax1.transAxes)
    ax1.set_xlabel("Number of trees")
    ax1.set_ylabel("Cross entropy (weighted)")
    ax1.set_title("(a) Metric evolution")

    cuts = score_cuts()
    for split, colour, name in (("train", "tab:blue", "Train"), ("test", "tab:red", "Validation")):
        d = samples[split]
        use = d["use"]                                     # training region
        sig, bkg, w = d["true"] & use, d["bkg"] & use, d["EventWeight"]
        eff_s = cumulative_above(d["score"][sig], np.ones(sig.sum()), cuts) / max(sig.sum(), 1)
        eff_b = cumulative_above(d["score"][bkg], w[bkg], cuts) / max(w[bkg].sum(), 1e-12)
        ax2.plot(np.append(eff_s, 0), np.append(1 - eff_b, 1), color=colour,
                 label=f"{name} AUC = {auc(d, 'true', use):.6f}")
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_ylim(0, 1.2)
    ax2.set_xlabel("Signal efficiency")
    ax2.set_ylabel("Background rejection")
    ax2.set_title("(b) ROC curve of train and validation samples")
    ax2.legend(loc="lower left", title="train: fold-0 model on its training folds; validation: out-of-fold",
               title_fontsize=8)
    fig.suptitle(plot_label + ":   BDT training results (training region)")
    fig.tight_layout()
    save(fig, "training_summary", report)


def plot_peaking_check(test, m, report):
    """Mean BDT score of the background vs M and vs Delta E in the 20 delta box (weighted; bars = RMS).
    No peaking: flat. chi2 / ndf against the overall mean uses the error of the mean in each bin."""
    bkg, w = test["bkg"], test["EventWeight"]
    fig, axes = plt.subplots(1, len(spectators), figsize=(13, 5))
    for ax, (v, label) in zip(axes, spectators.items()):
        edges = np.linspace(*m["signal_box"][v], peaking_bins + 1)
        idx = np.digitize(test[v][bkg], edges) - 1
        s, ww = test["score"][bkg], w[bkg]
        overall = np.average(s, weights=ww)
        x, mean, rms, err = [], [], [], []
        for i in range(peaking_bins):
            k = idx == i
            if ww[k].sum() <= 0:
                continue
            mu = np.average(s[k], weights=ww[k])
            sd = np.sqrt(np.average((s[k] - mu) ** 2, weights=ww[k]))
            n_eff = ww[k].sum() ** 2 / (ww[k] ** 2).sum()
            x.append(0.5 * (edges[i] + edges[i + 1]))
            mean.append(mu)
            rms.append(sd)
            err.append(sd / np.sqrt(n_eff) if n_eff > 1 else np.nan)
        x, mean, rms, err = map(np.array, (x, mean, rms, err))
        ok = err > 0
        chi2 = np.sum(((mean[ok] - overall) / err[ok]) ** 2)
        ax.errorbar(x, mean, yerr=rms, fmt="o", color="black", markersize=4, elinewidth=1, capsize=0,
                    label="background: mean, bars = RMS")
        ax.errorbar(x, mean, yerr=err, fmt="none", color=signal_colour, elinewidth=2.5, capsize=0,
                    label="error of the mean")
        ax.axhline(overall, color="grey", linestyle="--", linewidth=1,
                   label=f"overall mean {overall:.3f}:  $\\chi^2$/ndf = {chi2:.1f}/{max(ok.sum() - 1, 0)}")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(0, 1.2)
        ax.set_xlabel(label)
        ax.set_ylabel(r"$p_{\mathrm{BDT}}$ (out-of-fold)")
        ax.legend(loc="upper right", fontsize=8)
        add_text(plot_label, ax=ax, fontsize=9)
    fig.suptitle(f"BDT probability peaking check ({m['region']['nbox']:g} δ box, weighted background)")
    fig.tight_layout()
    save(fig, "peaking_check", report)


def plot_punzi(scans, m, report):
    """FOM, efficiencies and background vs cut in the 20 delta box (solid) and the two 90 % ellipses (dashed, dotted)."""
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 10), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1.3, 1.3], "hspace": 0.08})
    R = m["region"]
    styles = {f"box{R['nbox']:g}": ("-", f"{R['nbox']:g}$\\delta$ box"), "ellipse90_skim": ("--", "90% ell. skim"),
              "ellipse90_bdt": (":", "90% ell. BDT")}
    styles.setdefault(punzi_region, ("-.", m["regions"][punzi_region]["region"]))   # working-point region
    for key, (ls, name) in styles.items():
        scan, r = scans[key], m["regions"][key]
        c = scan["cuts"]
        ax1.plot(c, scan["fom"], ls, color="black",
                 label=f"{name}: max {r['fom']:.3g} at BDT > {r['best_cut']:.3f}, "
                       f"B = {r['b_after_cut']:.2g} ({r['n_bkg_mc_after_cut']} MC)")
        ax1.plot(r["best_cut"], r["fom"], "o", color=signal_colour)
        ax2.plot(c, scan["eff"], ls, color=signal_colour, label=f"True signal (in FOM), {name}")
        ax2.plot(c, scan["eff_fake"], ls, color=fake_colour, label=f"Fake signal, {name}")
        if m["n_cross_test"]:
            ax2.plot(c, scan["eff_cross"], ls, color=cross_colour, label=f"Crossfeed, {name}")
        ax3.plot(c, np.where(scan["b_exp"] > 0, scan["b_exp"], np.nan), ls, color=background_colour,
                 label=f"Expected bkg, {name}")
        ax3.plot(c, np.where(scan["n_mc"] > 0, scan["n_mc"], np.nan), ls, color="grey",
                 label=f"Bkg MC candidates, {name}")
    main = scans[punzi_region]
    low = main["cuts"][main["n_mc"] < 10]                 # MC statistics too small for a reliable B
    for a in (ax1, ax2, ax3):
        if len(low):
            a.axvspan(low[0], 1, color="grey", alpha=0.15, lw=0)
        a.axvline(m["best_cut"], color=signal_colour, linestyle=":", linewidth=1.2)
    ax1.set_ylabel(rf"Punzi FOM  $\varepsilon / ({punzi_a:g}/2 + \sqrt{{B}})$")
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.6)
    finish(ax1, loc="upper left", fontsize=8, title_fontsize=8,
           title=f"applied: {m['regions'][punzi_region]['region']}, BDT > {m['best_cut']:.3f}"
                 + (" (fixed)" if fixed_cut is not None else "")
                 + ("; grey: < 10 bkg MC candidates left there" if len(low) else ""))
    ax2.set_ylabel("Signal eff.")
    ax2.set_ylim(0, 1.3)
    ax2.legend(fontsize=7, ncol=3, loc="upper right")
    ax3.axhline(10, color="grey", linewidth=0.8, linestyle=":")
    ax3.set_yscale("log")
    ax3.set_ylim(top=ax3.get_ylim()[1] * 100)
    ax3.set_ylabel("Background")
    ax3.set_xlabel("BDT cut")
    ax3.set_xlim(0, 1)
    ax3.legend(fontsize=7, ncol=2, loc="upper right")
    save(fig, "punzi_fom", report)


def plot_spectators_1d(test, m, report):
    sig, bkg = test["true"], test["bkg"]
    w = test["EventWeight"]
    passed = test["score"] > m["best_cut"]
    for v, label in spectators.items():
        bins = np.linspace(*robust_range(test[v][sig], test[v][bkg]), n_bins + 1)
        lo, hi = m["signal_box"][v]
        outside = 1 - np.mean((test[v] >= bins[0]) & (test[v] <= bins[-1]))

        # signal vs background shape (before any BDT cut)
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_hist(norm_hist(test[v][bkg], w[bkg], bins), ax=ax, histtype="stepfilled",
                  color=background_colour, alpha=0.4, label="Background")
        h_t, h_f, h_c, f_t, f_f, f_c = signal_hists(test, test[v], np.ones(len(w), dtype=bool), bins)
        plot_hist(h_t, ax=ax, histtype="step", color=signal_colour, linewidth=1.8,
                  label=f"True signal ({f_t:.1%} of signal)")
        plot_hist(h_f, ax=ax, histtype="step", color=fake_colour, linewidth=1.5, linestyle="--",
                  label=f"Fake signal ({f_f:.1%} of signal)")
        plot_cross(h_c, f_c, ax, "Crossfeed, same BF")
        ax.axvspan(lo, hi, color="gold", alpha=0.2, label=f"{m['region']['nbox']:g}$\\delta$ box")
        ax.set_xlabel(label)
        ax.set_ylabel("Normalised candidates")
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 20)
        ax.set_xlim(bins[0], bins[-1])
        finish(ax, loc="upper right", fontsize=8, title=f"{outside:.2%} of candidates outside the plot range",
               title_fontsize=8)

        # background shape before vs after the cut (sculpting check), with ratio
        fig_r, (ax_m, ax_c) = comparison_figure(figsize=(6.5, 5.5), height_ratios=[3, 1])
        h_before = norm_hist(test[v][bkg], w[bkg], bins)
        h_after = norm_hist(test[v][bkg & passed], w[bkg & passed], bins)
        plot_hist(h_before, ax=ax_m, histtype="stepfilled", color=background_colour, alpha=0.35,
                  label="Bkg, all")
        plot_error_hist(h_after, ax=ax_m, color="black", label=f"Bkg, BDT > {m['best_cut']:.3f}")
        h_t, h_f, h_c, f_t, f_f, f_c = signal_hists(test, test[v], passed, bins)
        plot_hist(h_t, ax=ax_m, histtype="step", color=signal_colour, linewidth=1.5,
                  label=f"True signal, after cut ({f_t:.1%})")
        plot_hist(h_f, ax=ax_m, histtype="step", color=fake_colour, linewidth=1.3, linestyle="--",
                  label=f"Fake signal, after cut ({f_f:.1%})")
        plot_cross(h_c, f_c, ax_m, "Crossfeed, after cut")
        ax_m.axvspan(lo, hi, color="gold", alpha=0.2)
        ax_m.set_ylabel("Normalised candidates")
        ax_m.set_yscale("log")
        ax_m.set_ylim(top=ax_m.get_ylim()[1] * 20)
        ax_m.set_xlim(bins[0], bins[-1])
        finish(ax_m, loc="upper right", fontsize=8)
        plot_comparison(h_after, h_before, ax=ax_c, comparison="ratio", xlabel=label, ylim=(0, 3))
        ax_c.set_ylabel("after / before", fontsize=11)
        ax_c.set_xlim(bins[0], bins[-1])
        ax_c.axvspan(lo, hi, color="gold", alpha=0.2)
        save(fig, f"spectator_{v}", report)
        save(fig_r, f"spectator_{v}_sculpting", report)


def ellipse_outline(R, n):
    """Points of the n delta ellipse, as in signal_region.C (asymmetric half-axes, rotated by rho)."""
    t = np.linspace(0, 2 * np.pi, 400)
    x = n * np.where(np.cos(t) < 0, R["dML"], R["dMR"]) * np.cos(t)
    y = n * np.where(np.sin(t) < 0, R["dEL"], R["dER"]) * np.sin(t)
    return R["muM"] + x * np.cos(R["rho"]) - y * np.sin(R["rho"]), R["muE"] + x * np.sin(R["rho"]) + y * np.cos(R["rho"])


def region_outline(R, key):
    """(x, y) points of the outline of region `key` (see regions_2d), and whether it is an ellipse."""
    if key.startswith("box"):
        (m1, m2), (e1, e2) = window(R, mass, float(key[3:])), window(R, delta_e, float(key[3:]))
        return ([m1, m2, m2, m1, m1], [e1, e1, e2, e2, e1]), False
    n = {"ellipse90_skim": R["n"], "ellipse90_bdt": R["n_bdt"]}.get(key)
    return ellipse_outline(R, n if n is not None else float(key[len("ellipse"):])), True


def draw_regions(ax, R, labels):
    """The regions of regions_2d; returns the legend handles."""
    handles = []
    for key, (colour, style) in regions_2d.items():
        (x, y), _ = region_outline(R, key)
        handles += ax.plot(x, y, style, color=colour, linewidth=1.6, label=labels.get(key, key))
    return handles


def plot_spectators_2d(test, m, in_wp, report, zoom=False):
    """M vs Delta E for true signal, fake signal, crossfeed and background, before (left) and after (right) the
    BDT cut, with the regions of regions_2d: the whole 20 delta box, or (zoom) the drawn ellipses."""
    R = m["region"]
    labels = {k: r["region"] for k, r in m["regions"].items()}
    outlines = [region_outline(R, k) for k in regions_2d]
    box_width = np.ptp(window(R, mass, R["nbox"]))
    small = ([xy for xy, is_ellipse in outlines if is_ellipse and np.ptp(xy[0]) < box_width]
             or [ellipse_outline(R, max(R["n"], R["n_bdt"]))])
    if zoom:                                            # view: the drawn ellipses (smaller than the box), with a margin
        xs, ys = np.concatenate([xy[0] for xy in small]), np.concatenate([xy[1] for xy in small])
        rx = (xs.min() - 0.3 * np.ptp(xs), xs.max() + 0.3 * np.ptp(xs))
        ry = (ys.min() - 0.3 * np.ptp(ys), ys.max() + 0.3 * np.ptp(ys))
    else:                                               # view: the 20 delta box with a margin
        rx, ry = window(R, mass, 1.15 * R["nbox"]), window(R, delta_e, 1.15 * R["nbox"])
    w, ones = test["EventWeight"], np.ones(len(test["score"]))
    passed = test["score"] > m["best_cut"]
    rows = [("True signal", test["true"], ones), ("Fake signal", test["fake"], ones),
            ("Crossfeed", test["cross"], ones), ("Background", test["bkg"], w)]
    rows = [r for r in rows if r[1].any()]               # e.g. no crossfeed row without crossfeed files
    fig, axes = plt.subplots(len(rows), 2, figsize=(13, 5.3 * len(rows)), squeeze=False)
    for row, (name, cls, weights) in zip(axes, rows):
        for ax, (when, sel) in zip(row, (("before BDT cut", cls), (f"BDT > {m['best_cut']:.3f}", cls & passed))):
            ok = sel & np.isfinite(test[mass]) & np.isfinite(test[delta_e])
            H, xe, ye = np.histogram2d(test[mass][ok], test[delta_e][ok], bins=60, range=[rx, ry], weights=weights[ok])
            H = np.where(H > 0, H, np.nan)
            if np.isfinite(H).any():
                mesh = ax.pcolormesh(xe, ye, H.T, norm=LogNorm(), cmap="viridis")
                fig.colorbar(mesh, ax=ax, label="Expected candidates" if name == "Background" else "Candidates")
            handles = draw_regions(ax, R, labels)
            ax.set_xlim(rx)
            ax.set_ylim(ry)
            ax.set_xlabel(spectators[mass])
            ax.set_ylabel(spectators[delta_e])
            ax.set_title(f"{name}, {when}\n{ok.sum()} MC cand., {(ok & in_wp).sum()} in the working-point region")
    fig.suptitle(plot_label, y=0.995)
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 3), fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, 0.985))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_size_inches()[1]))   # room for the title and legend
    save(fig, "spectators_2d_zoom" if zoom else "spectators_2d", report)


def plot_sculpting_slices(test, m, report):
    """Background spectator shapes in slices of BDT output: the shapes should not change."""
    sig, bkg = test["true"], test["bkg"]
    w = test["EventWeight"]
    qs = np.quantile(test["score"][bkg], [0.0, 0.5, 0.9, 0.99])
    edges = list(qs) + [1.0001]
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(edges) - 1))
    fig, axes = plt.subplots(2, len(spectators), figsize=(13, 9), gridspec_kw={"height_ratios": [2, 1]})
    for col, (v, label) in enumerate(spectators.items()):
        bins = np.linspace(*robust_range(test[v][sig], test[v][bkg]), n_bins + 1)
        ax = axes[0, col]
        for (lo, hi), c, q in zip(zip(edges[:-1], edges[1:]), colours, ["0-50", "50-90", "90-99", "99-100"]):
            sel = bkg & (test["score"] >= lo) & (test["score"] < hi)
            if sel.sum() < 2:
                continue
            plot_hist(norm_hist(test[v][sel], w[sel], bins), ax=ax, histtype="step", color=c, linewidth=1.6,
                      label=f"Bkg, BDT quantile {q} %  ({lo:.3f}-{min(hi, 1):.3f})")
        h_t, h_f, h_c, f_t, f_f, f_c = signal_hists(test, test[v], np.ones(len(w), dtype=bool), bins)
        plot_hist(h_t, ax=ax, histtype="step", color=signal_colour, linestyle="--", linewidth=1.3,
                  label=f"True signal (all, {f_t:.1%})")
        plot_hist(h_f, ax=ax, histtype="step", color=fake_colour, linestyle=":", linewidth=1.5,
                  label=f"Fake signal (all, {f_f:.1%})")
        plot_cross(h_c, f_c, ax, "Crossfeed (all)")
        lo_b, hi_b = m["signal_box"][v]
        ax.axvspan(lo_b, hi_b, color="gold", alpha=0.2)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 40)
        ax.set_xlabel(label)
        ax.set_ylabel("Normalised candidates")
        finish(ax, loc="upper right", fontsize=8)

        # profile: mean BDT output of background vs spectator
        ax = axes[1, col]
        ok = bkg & np.isfinite(test[v])
        idx = np.digitize(test[v][ok], bins) - 1
        inside = (idx >= 0) & (idx < n_bins)
        sw = np.bincount(idx[inside], weights=w[ok][inside], minlength=n_bins)
        sx = np.bincount(idx[inside], weights=(w[ok] * test["score"][ok])[inside], minlength=n_bins)
        centres = 0.5 * (bins[1:] + bins[:-1])
        ax.step(centres, np.where(sw > 0, sx / np.maximum(sw, 1e-12), np.nan), where="mid", color=background_colour)
        ax.axvspan(lo_b, hi_b, color="gold", alpha=0.2)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(label)
        ax.set_ylabel("Mean bkg BDT output")
    fig.tight_layout()
    save(fig, "sculpting_slices", report)


def permutation_importance(test, models):
    """Drop of the out-of-fold ROC AUC (true signal vs background, training region) when one input is shuffled:
    its link to the class is destroyed, its distribution kept. No retraining; each candidate is scored by the model
    that did not see it. Returns {variable: (mean drop, std over the shuffles)} and the reference AUC."""
    rng = np.random.default_rng(1)
    idx = np.flatnonzero(test["use"] & (test["true"] | test["bkg"]))
    if len(idx) > perm_max_candidates:
        idx = np.sort(rng.choice(idx, perm_max_candidates, replace=False))
    d = {v: test[v][idx] for v in variables}
    label, w, fold = test["true"][idx], test["EventWeight"][idx], test["fold"][idx]

    def auc_with(d):
        score = np.empty(len(idx))
        for k, model in enumerate(models):
            sel = fold == k
            score[sel] = predict(model, {v: d[v][sel] for v in variables})
        return float(roc_auc_score(label, score, sample_weight=w))

    reference = auc_with(d)
    drops = {}
    for v in variables:
        drop = [reference - auc_with(dict(d, **{v: rng.permutation(d[v])})) for _ in range(perm_repeats)]
        drops[v] = (float(np.mean(drop)), float(np.std(drop)))
    return drops, reference


def plot_permutation_importance(drops, reference, importance, report):
    """Left: AUC drop when shuffled (held-out, model-independent). Right: the method's own importance."""
    names = sorted(drops, key=lambda v: drops[v][0])                # largest drop on top
    y = np.arange(len(names))
    gain = np.array([importance[n] for n in names])
    gain = 100 * gain / max(gain.sum(), 1e-12)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 0.32 * len(names) + 1.8), sharey=True,
                                   gridspec_kw={"width_ratios": [3, 2], "wspace": 0.05})
    mean = np.array([drops[n][0] for n in names])
    ax1.barh(y, mean, xerr=[drops[n][1] for n in names], color=signal_colour, alpha=0.8, error_kw={"lw": 1})
    ax1.axvline(0, color="black", linewidth=0.8)
    for i, (val, n) in enumerate(zip(mean, names)):          # label right of the error bar
        ax1.text(max(val, 0) + drops[n][1], i, f"  {val:.4f}", va="center", fontsize=7)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlabel(f"Drop of the out-of-fold ROC AUC when shuffled (reference {reference:.4f})")
    ax1.set_xlim(min(0, mean.min()) * 1.2, max(mean.max(), 1e-4) * 1.25)
    add_text(plot_label + "   permutation importance (training region)", ax=ax1, fontsize=9)
    ax2.barh(y, gain, color=background_colour)
    for i, val in enumerate(gain):
        ax2.text(val, i, f" {val:.1f} %", va="center", fontsize=7)
    ax2.set_xlabel(f"{method} importance [% of total]")
    ax2.set_xlim(0, gain.max() * 1.25)
    save(fig, "importance_permutation", report)


def plot_importance(importance, report):
    names = sorted(importance, key=importance.get)
    values = np.array([importance[n] for n in names])
    values = 100 * values / max(values.sum(), 1e-12)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.5))
    ax.barh(range(len(names)), values, color=background_colour)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    for i, val in enumerate(values):
        ax.text(val, i, f" {val:.1f} %", va="center", fontsize=7)
    ax.set_xlabel(f"{method} importance [% of total]")
    ax.set_xlim(0, values.max() * 1.2)
    finish(ax, legend=False)
    save(fig, "importance", report)


def correlation(d, columns, sel):
    X = np.vstack([d[c][sel] for c in columns])
    X = X[:, np.all(np.isfinite(X), axis=0)]
    return np.corrcoef(X)


def plot_correlations(test, variables, report):
    sig, fake, bkg = test["true"], test["fake"], test["bkg"]
    columns = variables + list(spectators) + ["score"]
    classes = [("true signal", sig, signal_colour), ("fake signal", fake, fake_colour),
               ("background", bkg, background_colour)]
    classes = [c for c in classes if c[1].sum() >= 3]          # no fake page if (almost) no fake signal
    for name, sel, colour in classes:
        c = correlation(test, columns, sel)
        n = len(columns)
        fig, ax = plt.subplots(figsize=(0.42 * n + 3, 0.42 * n + 2))
        im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(columns, rotation=90, fontsize=7)
        ax.set_yticklabels(columns, fontsize=7)
        for i in range(n):
            for j in range(n):
                if np.isfinite(c[i, j]):
                    ax.text(j, i, f"{abs(round(100 * c[i, j])) * np.sign(round(100 * c[i, j])):.0f}",
                            ha="center", va="center", fontsize=5,
                            color="white" if abs(c[i, j]) > 0.6 else "black")
        ax.axhline(len(variables) - 0.5, color="black", linewidth=0.8)
        ax.axvline(len(variables) - 0.5, color="black", linewidth=0.8)
        fig.colorbar(im, ax=ax, shrink=0.7, label="Correlation coefficient")
        ax.set_title(f"Linear correlations, {name} (out-of-fold, 20 δ box)  [%]", fontsize=11)
        save(fig, f"correlation_{name.replace(' ', '_')}", report)

    # leak check: correlation of every input with the spectators, background and signal
    fig, axes = plt.subplots(1, len(spectators), figsize=(13, 0.32 * len(variables) + 2), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), spectators):
        y = np.arange(len(variables))
        height = 0.8 / len(classes)
        for i, (name, sel, colour) in enumerate(classes[::-1]):      # background at the bottom of each row
            c = correlation(test, variables + [v], sel)[-1, :-1]
            ax.barh(y - 0.4 + (i + 0.5) * height, c, height=height, color=colour, label=name)
        ax.axvline(0, color="black", linewidth=0.8)
        for x in (-0.2, 0.2):
            ax.axvline(x, color="grey", linewidth=0.6, linestyle=":")
        ax.set_yticks(y)
        ax.set_yticklabels(variables, fontsize=8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel(f"Correlation with {v}")
        finish(ax, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "input_spectator_correlation", report)


def plot_variables(test, variables, importance, m, report):
    sig, bkg = test["true"], test["bkg"]
    w = test["EventWeight"]
    passed = test["score"] > m["best_cut"]
    ranked = sorted(variables, key=lambda v: -importance.get(v, 0.0))
    per_page = 6
    for page in range(0, len(ranked), per_page):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        for ax, v in zip(axes.flat, ranked[page:page + per_page]):
            bins = binning(test[v][sig], test[v][bkg])
            plot_hist(norm_hist(test[v][bkg], w[bkg], bins), ax=ax, histtype="stepfilled",
                      color=background_colour, alpha=0.35, label="Background")
            h_t, h_f, h_c, f_t, f_f, f_c = signal_hists(test, test[v], np.ones(len(w), dtype=bool), bins)
            plot_hist(h_t, ax=ax, histtype="step", color=signal_colour, linewidth=1.6,
                      label=f"True signal ({f_t:.1%})")
            plot_hist(h_f, ax=ax, histtype="step", color=fake_colour, linewidth=1.3, linestyle="--",
                      label=f"Fake signal ({f_f:.1%})")
            plot_cross(h_c, f_c, ax, "Crossfeed")
            if (bkg & passed).sum() >= 200:
                plot_hist(norm_hist(test[v][bkg & passed], w[bkg & passed], bins), ax=ax, histtype="step",
                          color="black", linestyle=":", linewidth=1.2, label="Bkg after BDT cut")
            ax.set_xlim(bins[0], bins[-1])
            ax.set_ylim(top=ax.get_ylim()[1] * 1.6)                   # room for the legend
            ax.set_xlabel(v, fontsize=11)
            ax.set_ylabel("Normalised", fontsize=11)
            sep = separation(test[v][sig], test[v][bkg], w[bkg], bins)      # true signal vs background
            rank = ranked.index(v) + 1
            ax.set_title(f"importance rank {rank},   separation {sep:.3f}")
            ax.legend(fontsize=8, loc="best")
        for ax in list(axes.flat)[len(ranked[page:page + per_page]):]:
            ax.axis("off")
        fig.suptitle(plot_label + "   input variables (candidates in the 20 δ box, normalised)")
        fig.tight_layout()
        save(fig, f"variables_page{page // per_page + 1}", report)


def belle2_label(ax, x=0.03, y=0.96, size=13):
    """'Belle II' in bold italic followed by the plain text, inside the axes (Belle II style)."""
    t = ax.text(x, y, "Belle II", transform=ax.transAxes, fontsize=size, fontweight="bold",
                fontstyle="italic", family="sans-serif", va="top")
    ax.figure.canvas.draw()
    box = t.get_window_extent().transformed(ax.transAxes.inverted())
    ax.text(box.x1 + 0.012, y, belle2_extra, transform=ax.transAxes, fontsize=size, family="sans-serif", va="top")


def belle2_panel(ax, test, v, sel, bins, xlabel, unit, title):
    """True signal (cyan, filled, blue edge), fake signal (dashed), crossfeed (dash-dotted), stacked background.
    Background: unit area. True and fake: true + fake = 1; crossfeed on the same scale (same BF)."""
    w = test["EventWeight"]
    ok = sel & np.isfinite(test[v])
    s, f, c, b = test["true"] & ok, test["fake"] & ok, test["cross"] & ok, test["bkg"] & ok
    h_sig, h_fake, h_cross, f_t, f_f, f_c = signal_hists(test, test[v], sel, bins)
    ax.stairs(h_sig["values"], bins, fill=True, color=signal_fill, zorder=1)
    bottom = np.zeros(len(bins) - 1)
    handles = [Patch(facecolor=signal_fill, edgecolor=signal_edge, linewidth=2.5, label=decay_label(mode) + " true"),
               Line2D([], [], color=fake_colour, linewidth=2.0, linestyle="--", label=decay_label(mode) + " fake")]
    if c.any():
        handles.append(Line2D([], [], color=cross_colour, linewidth=2.0, linestyle="-.", label="crossfeed (same BF)"))
    for label, colour, ids in sample_groups():
        g = b & np.isin(test["sampleID"], ids)
        if not g.any():
            continue
        values = make_h(test[v][g], w[g], bins)["values"] / max(w[b].sum(), 1e-12)      # all groups: area 1
        ax.stairs(bottom + values, bins, baseline=bottom, fill=True, color=colour, alpha=0.85, zorder=2)
        bottom = bottom + values
        handles.append(Patch(facecolor=colour, alpha=0.85, label=label))
    ax.stairs(h_sig["values"], bins, color=signal_edge, linewidth=2.5, zorder=3)
    ax.stairs(h_fake["values"], bins, color=fake_colour, linewidth=2.0, linestyle="--", zorder=4)
    if c.any():
        ax.stairs(h_cross["values"], bins, color=cross_colour, linewidth=2.0, linestyle="-.", zorder=5)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, 1.7 * max(h_sig["values"].max(), h_fake["values"].max(), h_cross["values"].max(),
                             bottom.max(), 1e-12))
    ax.set_xlabel(xlabel, loc="right")
    width = bins[1] - bins[0]
    ax.set_ylabel(f"Normalised / ({width:.2g} {unit})" if unit else "Normalised / bin", loc="top")
    ax.legend(handles=handles, ncol=2, fontsize=9, frameon=False, loc="upper right")
    belle2_label(ax)
    ax.set_title(f"{title}:   true {s.sum()} ({f_t:.1%}),   fake {f.sum()} ({f_f:.1%}),   "
                 f"crossfeed {c.sum()},   bkg {b.sum()} MC cand.", loc="left", fontsize=10)


def plot_before_after(test, variables, m, report, in_region=None):
    """Each of `variables`: before the BDT cut (left) and after it (right). in_region = None: all candidates of
    `test` (pages before_after/); a mask: only the candidates in it, e.g. the working-point region (before_after_wp/)."""
    folder = "before_after" if in_region is None else "before_after_wp"
    where = "" if in_region is None else f", {m['regions'][punzi_region]['region']}"
    sel = np.ones(len(test["score"]), dtype=bool) if in_region is None else in_region
    os.makedirs(f"{plot_dir}/{folder}", exist_ok=True)
    passed = test["score"] > m["best_cut"]
    for v in variables:
        t, b = test[v][test["true"] & sel], test[v][test["bkg"] & sel]
        if not np.isfinite(np.concatenate([t, b])).any():  # nothing in the region: range of all candidates
            t, b = test[v][test["true"]], test[v][test["bkg"]]
        bins = binning(t, b)
        if len(bins) > n_bins + 1:
            bins = np.linspace(bins[0], bins[-1], n_bins + 1)
        xlabel = spectators.get(v, v)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
        belle2_panel(axes[0], test, v, sel, bins, xlabel, units.get(v, ""), "Before BDT cut" + where)
        belle2_panel(axes[1], test, v, sel & passed, bins, xlabel, units.get(v, ""),
                     f"After BDT > {m['best_cut']:.3f}" + where)
        if v in m["signal_box"] and in_region is None:      # M, Delta E: mark the 20 delta box
            for ax in axes:
                for edge in m["signal_box"][v]:
                    ax.axvline(edge, color="black", linestyle="--", linewidth=1.2)
        fig.tight_layout()
        save(fig, f"{folder}/{v}", report)


def read_csv(path):
    import csv
    with open(path) as f:
        return [{k: float(val) for k, val in row.items()} for row in csv.DictReader(f)]


def plot_kfold(test, report):
    """Per-fold AUC and loss (from train_bdt.py), per-fold ROC and out-of-fold score shapes."""
    if not os.path.exists(kfold_csv):
        print(f"{kfold_csv} not found: k-fold page skipped")
        return
    rows = read_csv(kfold_csv)
    folds = np.array([r["fold"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    for key, marker, colour, label in (("auc_train", "s", "grey", "train (4 folds)"),
                                       ("auc_test", "o", "black", "test (held-out fold)")):
        values = np.array([r[key] for r in rows])
        ax.plot(folds, values, marker, color=colour, markersize=8,
                label=f"{label}: {values.mean():.4f} $\\pm$ {values.std(ddof=1):.4f}")
        if key == "auc_test":
            ax.axhspan(values.mean() - values.std(ddof=1), values.mean() + values.std(ddof=1),
                       color="black", alpha=0.1, lw=0)
            ax.axhline(values.mean(), color="black", linewidth=0.8)
    ax.set_xticks(folds)
    ax.set_xlabel("Fold (held out)")
    ax.set_ylabel("ROC AUC (weighted)")
    ax.legend(fontsize=9, title="mean $\\pm$ std", title_fontsize=9)
    add_text(plot_label, ax=ax, fontsize=9)

    ax = axes[0, 1]
    for key, marker, colour, label in (("loss_train", "s", "grey", "train (4 folds)"),
                                       ("loss_test", "o", "black", "test (held-out fold)")):
        values = np.array([r[key] for r in rows])
        ax.plot(folds, values, marker, color=colour, markersize=8, label=f"{label}: {values.mean():.4f}")
    ax.set_xticks(folds)
    ax.set_xlabel("Fold (held out)")
    ax.set_ylabel("Weighted cross-entropy loss")
    ax.legend(fontsize=9)

    cuts = score_cuts()
    colours = plt.cm.viridis(np.linspace(0, 0.9, n_folds))
    ax, ax2 = axes[1, 0], axes[1, 1]
    bins = np.linspace(0, 1, n_bins + 1)
    for k in range(n_folds):
        f = test["fold"] == k
        sig = f & test["true"]
        bkg = f & test["bkg"]
        eff_s = cumulative_above(test["score"][sig], np.ones(sig.sum()), cuts) / sig.sum()
        eff_b = cumulative_above(test["score"][bkg], test["EventWeight"][bkg], cuts) / test["EventWeight"][bkg].sum()
        ax.plot(eff_s, np.where(eff_b > 0, eff_b, np.nan), color=colours[k], label=f"fold {k}")
        plot_hist(norm_hist(test["score"][sig], 1.0, bins), ax=ax2, color=colours[k], linewidth=1.3,
                  label=f"fold {k}")
        plot_hist(norm_hist(test["score"][bkg], test["EventWeight"][bkg], bins), ax=ax2, color=colours[k],
                  linewidth=1.3, linestyle="--")
    ax.set_yscale("log")
    ax.set_xlabel("Signal efficiency")
    ax.set_ylabel("Background efficiency (weighted)")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9, title="held-out fold", title_fontsize=9)
    ax2.set_yscale("log")
    ax2.set_xlabel("BDT output (out-of-fold)")
    ax2.set_ylabel("Normalised candidates")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(top=ax2.get_ylim()[1] * 100)
    ax2.legend(fontsize=8, ncol=2, title="solid: signal, dashed: background", title_fontsize=8, loc="upper center")
    fig.tight_layout()
    save(fig, "kfold", report)


def plot_learning_curve(report):
    """Loss and AUC after every tree, for each fold model (recorded during training by train_bdt.py)."""
    if not os.path.exists(learning_curve_csv):
        print(f"{learning_curve_csv} not found: learning-curve page skipped")
        return
    rows = read_csv(learning_curve_csv)
    n_used = load_params(output_dir)[n_trees_key]          # trees of the fold models
    colours = plt.cm.viridis(np.linspace(0, 0.9, n_folds))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for k in range(n_folds):
        r = [row for row in rows if row["fold"] == k]
        if not r:
            continue
        n = [row["n_trees"] for row in r]
        marker = "o" if len(r) < 30 else None               # few points (FastBDT: retrained per point): markers
        for ax, key, name in ((ax1, "loss", "Weighted cross-entropy loss"), (ax2, "auc", "ROC AUC (weighted)")):
            ax.plot(n, [row[key + "_train"] for row in r], "--", color=colours[k], linewidth=1, marker=marker,
                    markersize=3)
            ax.plot(n, [row[key + "_val"] for row in r], "-", color=colours[k], linewidth=1.5, label=f"fold {k}",
                    marker=marker, markersize=4)
            ax.set_ylabel(name)
    for ax in (ax1, ax2):
        ax.plot([], [], "--", color="grey", label="dashed: training folds")
        ax.plot([], [], "-", color="grey", label="solid: held-out fold")
        ax.axvline(n_used, color=signal_colour, linestyle=":", linewidth=1)
        ax.set_xlabel("Number of trees (boosting iterations)")
        ax.set_xscale("log")
        ax.legend(fontsize=8, ncol=2, title=f"dotted: {n_used} trees used", title_fontsize=8)
        add_text(plot_label, ax=ax, fontsize=9)
    fig.tight_layout()
    save(fig, "learning_curve", report)


# ============================================================
# Main
# ============================================================


def write_csv(path, rows):
    with open(path, "w") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(str(x).replace(",", ";") for x in r.values()) + "\n")


def main():
    os.makedirs(plot_dir, exist_ok=True)
    region = load_region(args.region_file)             # from signal_region.C
    samples_all, variables, importance, models = load_samples(region)
    for d in samples_all.values():
        add_classes(d)                                   # d["true"], d["fake"], d["cross"], d["bkg"]
    test_all = samples_all["test"]                       # every candidate: only for drawing M and Delta E
    box_all = in_box(test_all, region, region["nbox"])
    sizes = sample_sizes(test_all, box_all)
    print("====================================")
    print(f"{'':28s} {'candidates':>11s} {'events':>9s} {'expected':>10s}   in the {region['nbox']:g} delta box: "
          f"{'candidates':>11s} {'events':>9s} {'expected':>10s}")
    for r in sizes:
        print(f"{r['sample']:28s} {r['candidates_all']:11d} {r['events_all']:9d} {r['expected_all']:10.4g}   "
              f"{'':26s} {r['candidates_box']:11d} {r['events_box']:9d} {r['expected_box']:10.4g}")
    print("====================================")
    samples = {s: subset(d, in_box(d, region, region["nbox"])) for s, d in samples_all.items()}   # analysis region
    test = samples["test"]

    fits = fit_spectators(samples_all)                   # all candidates (drawn; the regions come from signal_region.C)
    m, scans, in_wp = compute_metrics(samples, fits, region)
    m["sample_sizes"] = sizes
    in_wp_all = np.zeros(len(box_all), dtype=bool)       # the working-point region as a mask of all candidates
    in_wp_all[box_all] = in_wp
    rows = yields_table(test, in_wp, m["best_cut"])
    with open(f"{plot_dir}/metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    write_csv(f"{plot_dir}/regions.csv", list(m["regions"].values()))
    write_csv(f"{plot_dir}/yields.csv", rows)
    write_csv(f"{plot_dir}/sample_sizes.csv", sizes)
    print("Permutation importance ...")
    drops, auc_reference = permutation_importance(test, models)
    write_csv(f"{plot_dir}/importance.csv",
              [dict(variable=v, importance_pct=100 * importance[v] / max(sum(importance.values()), 1e-12),
                    auc_drop=drops[v][0], auc_drop_std=drops[v][1])
               for v in sorted(variables, key=lambda v: -drops[v][0])])

    with PdfPages(f"{plot_dir}/bdt_report_{mode}.pdf") as report:
        page_summary(m, rows, report)
        plot_signal_fits(fits, m["region"], report)
        page_regions(m["regions"], m["region"], report)
        plot_score_stack(test, m, report)
        plot_score_stack(test, m, report, x_range=(0.9, 1.0), name="bdt_score_stack_high")
        plot_overtraining(samples, m, report)
        plot_roc(samples, m, report)
        plot_training_summary(samples, report)
        plot_punzi(scans, m, report)
        plot_spectators_1d(test_all, m, report)
        plot_spectators_2d(test_all, m, in_wp_all, report)
        plot_spectators_2d(test_all, m, in_wp_all, report, zoom=True)
        plot_sculpting_slices(test_all, m, report)
        plot_peaking_check(test, m, report)
        plot_kfold(test, report)
        plot_learning_curve(report)
        plot_importance(importance, report)
        plot_permutation_importance(drops, auc_reference, importance, report)
        plot_correlations(test, variables, report)
        plot_variables(test, variables, importance, m, report)
        plot_before_after(test_all, list(spectators), m, report)      # M, Delta E: all candidates, box marked
        plot_before_after(test, variables, m, report)                 # inputs: the box only
        if before_after_in_region:                                    # the same, in the working-point region
            plot_before_after(test_all, list(spectators), m, report, in_wp_all)
            plot_before_after(test, variables, m, report, in_wp)

    print("====================================")
    print(f"{'region':42s} {'sig eff':>8s} {'ev. eff':>8s} {'bkg MC':>8s} {'bkg exp':>10s}   "
          f"{'best cut':>8s} {'eff':>6s} {'B':>8s} {'FOM':>8s}")
    for r in m["regions"].values():
        print(f"{r['region']:42s} {r['sig_eff']:8.3f} {r['sig_event_eff']:8.3f} {r['n_bkg_mc']:8d} "
              f"{r['b_expected']:10.4g}   {r['best_cut']:8.3f} {r['sig_eff_after_cut']:6.3f} "
              f"{r['b_after_cut']:8.3g} {r['fom']:8.4g}")
    print("====================================")
    for k in ("n_signal_test", "n_fake_test", "n_cross_test", "auc_train", "auc_test", "auc_region_test", "auc_fake_test", "ks_p_signal",
              "ks_p_fake", "ks_p_background", "best_cut", "signal_eff_bdt_only", "fake_eff_bdt_only", "cross_eff_bdt_only",
              "background_eff_bdt_only", "box_enrichment"):
        print(f"{k:24s} {m[k]}")
    a = m["applied"]
    print(f"Working point: {a['region_label']}, BDT > {a['cut']:.4f} ({a['cut_source']}): eff {a['sig_eff']:.3f} "
          f"({a['n_sig_events']} signal events), B {a['b_expected']:.3g} ({a['n_bkg_mc']} MC), FOM {a['fom']:.4g}")
    print(f"Report ({method}): {plot_dir}/bdt_report_{mode}.pdf")
    print("====================================")


if __name__ == "__main__":
    main()