#!/usr/bin/env python3
# Shared configuration of prepare_bdt_files.py, optimise_bdt.py, train_bdt.py and plot_bdt.py:
# paths, samples, input variables, signal and training region, reading the fold files, and (last section)
# the BDT method itself: its hyperparameters, tuning grid, and how to train, apply, save and load it.
# Only the last section differs between the XGBoost and the FastBDT version.

import argparse
import json
import os

import numpy as np
import ROOT
from sklearn.metrics import log_loss

# ============================================================
# Paths: {mode} is replaced by the mode. Each can also be set on the command line of every script:
#   python3 prepare_bdt_files.py eKK --input-dir /other/eKK_files --output-dir bdt_eKK_test --region my_region.json
# ============================================================

input_dir = "/scratch2/tau_lhh/{mode}_hIDprecuts"     # BDT input ntuples (skim with preselection cuts)
signal_file = "tau_{mode}_skimntuple.root"             # file names inside input_dir
background_file = "{sample}_{mode}.root"
crossfeed_file = "gen_{other}_{mode}.root"             # other = generated mode, e.g. gen_muKK_eKK.root
output_dir = "bdt_{mode}"                              # fold files, models, tables, plots
region_file = "signal_region_{mode}.json"              # written by signal_region.C


def parse_args(description):
    """mode and the optional paths; returns an object with .mode, .input_dir, .output_dir, .region_file."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("mode", choices=modes, help="decay mode, e.g. eKK")
    p.add_argument("--input-dir", default=input_dir, help=f"input ntuples (default {input_dir})")
    p.add_argument("--output-dir", default=output_dir, help=f"output folder (default {output_dir})")
    p.add_argument("--region", default=region_file, help=f"signal-region file of signal_region.C (default {region_file})")
    a = p.parse_args()
    a.input_dir, a.output_dir = a.input_dir.format(mode=a.mode), a.output_dir.format(mode=a.mode)
    a.region_file = a.region.format(mode=a.mode)
    return a


tree_name = "taupair"
n_folds = 5

# all tau -> l h h modes; for mode X, the other modes' signal MC reconstructed as X is crossfeed
modes = ["epipi", "eKpi", "epiK", "eKK", "mupipi", "muKpi", "mupiK", "muKK"]


def crossfeed_modes(mode):
    return [m for m in modes if m != mode]


# background samples (sampleID = position + 1) and their luminosity weights
backgrounds = [
    ("uubar", 1.0), ("ddbar", 1.0), ("ssbar", 1.0), ("ccbar", 1.0), ("taupair", 1.0), ("mumu", 1.0),
    ("ee", 10.0), ("gg", 2.0), ("mixed", 1.0), ("charged", 1.0),
    ("eeee", 5.0), ("eemumu", 5.0), ("eepipi", 1.0), ("eeKK", 0.5), ("eepp", 0.5), ("eetautau", 0.5),
    ("K0K0barISR", 0.5), ("KKISR", 0.5), ("pipiISR", 0.5), ("pipipi0ISR", 0.5),
    ("mumumumu", 0.5), ("mumutautau", 0.5), ("tautautautau", 0.1),
]

# true signal = candidate from the signal file with mcErrors 0 or 2048 (only an added brems photon)
mc_errors_branch = "tau_sig_mcErrors"
true_signal_errors = [0, 2048]
event_keys = ["__experiment__", "__run__", "__event__", "__production__"]   # same values = same event

# ============================================================
# BDT input variables (no M, no Delta E)
# ============================================================

variables = [
    # event level
    "missingEnergyOfEventCMS",
    "missingMomentumOfEvent",
    #"missingMomentumOfEvent_theta",
    "missingMass2OfEvent",
    "thrust",
    # signal side
    "nGammaSig",
    #"tau_sig_cosTheta",
    "tau_sig_chiProb",
    "tau_sig_flightTimeErr",
    "tau_sig_EoverP",
    "tau_sig_angle_h1_h2_CMS",
    "tau_sig_angle_lep_h1_CMS",
    "tau_sig_h1_cosTheta",
    "tau_sig_h2_cosTheta",
    "tau_sig_lep_cosTheta",
    "tau_sig_lep_EoverP",
    "tau_sig_lep_TauRest_p",
    "tau_sig_h1_TauRest_p",
    "tau_sig_h2_TauRest_p",
    "pt_miss_lab",
    "cos_miss_lab",
    "abs_cos_miss_cms",
    "cos_tag_miss_cms",
    #"m_ee_min",
    "totalPhotonsEnergyOfEvent",
    # tag side
    "nGammaTag",
    "E_miss_tag_cms",
]

# ============================================================
# M, Delta E and the signal region (from signal_region.C)
# ============================================================

mass, delta_e = "tau_sig_InvM", "tau_sig_deltaE"   # same branches as VAR_M, VAR_E in signal_region.C
spectators = [mass, delta_e]

# Which classes are restricted to the 20 delta box for training (a candidate is inside if its own M, Delta E are):
#   ("signal", "background")  both inside the box
#   ("signal",)               signal inside the box, all background
#   ("background",)           all signal, background inside the box
#   ()                        all candidates
train_in_box = ("signal", "background")

# branches copied into the fold files: everything the scripts read (smaller files, same branches in every sample)
fold_columns = variables + spectators + [mc_errors_branch] + event_keys


def load_region(path):
    """mu, delta^L, delta^R of M and Delta E, rotation rho, box size nbox and 90 % ellipse size n (signal_region.C)."""
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run signal_region.C on the skimmed signal MC first (it writes "
                         f"signal_region_<mode>.json), or give the file with --region")
    with open(path) as f:
        region = json.load(f)
    missing = [k for k in ("muM", "dML", "dMR", "muE", "dEL", "dER", "rho", "nbox", "n") if k not in region]
    if missing:
        raise SystemExit(f"{path} is not a signal_region.C output (no {', '.join(missing)}): check --region, "
                         f"or rerun signal_region.C")
    region.setdefault("frac", 0.9)                       # older files: no "frac", "mass" or "delta_e"
    for key, name in (("mass", mass), ("delta_e", delta_e)):
        if region.setdefault(key, name) != name:
            raise SystemExit(f"{path} was made with {key} = {region[key]}; bdt_config.py uses {name}: "
                             f"make them the same")
    return region


def window(R, v, k):
    """(low, high) = (mu - k delta^L, mu + k delta^R) of v = mass or delta_e."""
    x = "M" if v == mass else "E"
    return R["mu" + x] - k * R["d" + x + "L"], R["mu" + x] + k * R["d" + x + "R"]


def in_box(d, R, k):
    """Inside the k delta window in both M and Delta E (NaN = outside)."""
    (m1, m2), (e1, e2) = window(R, mass, k), window(R, delta_e, k)
    return (m1 < d[mass]) & (d[mass] < m2) & (e1 < d[delta_e]) & (d[delta_e] < e2)


def ellipse_r(d, R):
    """Elliptical radius as in signal_region.C: rotated by rho, delta^L / delta^R on each side; inside n <=> r < n."""
    dm, de = d[mass] - R["muM"], d[delta_e] - R["muE"]
    x = dm * np.cos(R["rho"]) + de * np.sin(R["rho"])
    y = -dm * np.sin(R["rho"]) + de * np.cos(R["rho"])
    return np.hypot(x / np.where(x < 0, R["dML"], R["dMR"]), y / np.where(y < 0, R["dEL"], R["dER"]))


def training_mask(d, R):
    """Candidates used for training and for the loss / AUC of train and optimise (crossfeed never)."""
    box = in_box(d, R, R["nbox"])
    sig, bkg = d["isSignalBDT"] == 1, d["isSignalBDT"] == 0
    return (sig & box if "signal" in train_in_box else sig) | (bkg & box if "background" in train_in_box else bkg)


# ============================================================
# Read the fold files
# ============================================================


def read_files(files, R, columns=()):
    """All candidates of the files as a dict of numpy arrays; d["use"] = the training-region mask."""
    names = list(dict.fromkeys(variables + spectators + ["isSignalBDT", "EventWeight"] + list(columns)))
    data = ROOT.RDataFrame(tree_name, files).AsNumpy(names)
    d = {k: np.asarray(v, dtype=float) for k, v in data.items()}
    d["use"] = training_mask(d, R)
    return d


def concat(parts):
    """Join several such dicts (e.g. four folds) into one."""
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def inputs(d):
    """Input matrix, one column per variable; +-inf -> NaN (= missing value, handled by both BDT methods)."""
    X = np.column_stack([d[v] for v in variables])
    X[~np.isfinite(X)] = np.nan
    return X


def balanced_weights(d):
    """Training weights: EventWeight of the training-region candidates (d["use"]), rescaled so that signal and
    background have the same total weight there (the luminosity ratios between background samples stay), mean 1;
    0 outside the training region. Without this, the signal weight set by prepare_bdt_files.py (signal = background
    over the WHOLE sample) would outweigh the ~1 % of the background inside the box by ~25-100 : 1."""
    w, u = np.zeros(len(d["EventWeight"])), d["use"]
    for cls in (1, 0):
        s = u & (d["isSignalBDT"] == cls)
        total = d["EventWeight"][s].sum()
        if total > 0:
            w[s] = d["EventWeight"][s] * (0.5 * u.sum() / total)
    return w


def weighted_loss(p, d):
    """Cross-entropy of outputs p on the training-region candidates of d, with the balanced training weights
    (signal and background count equally; lower is better)."""
    u = d["use"]
    return float(log_loss(d["isSignalBDT"][u], np.clip(p[u], 1e-7, 1 - 1e-7), sample_weight=balanced_weights(d)[u],
                          labels=[0, 1]))


def steps(lo, hi, step):
    """Tuning grid lo, lo + step, ..., hi (integers stay integers)."""
    return [lo + i * step if isinstance(step, int) else round(lo + i * step, 6)
            for i in range(int(round((hi - lo) / step)) + 1)]


def load_params(output_dir):
    """Default parameters, updated with <output_dir>/best_params.json (optimise_bdt.py) if it exists."""
    params = dict(default_params)
    path = f"{output_dir}/best_params.json"
    if os.path.exists(path):
        with open(path) as f:
            params.update({k: v for k, v in json.load(f).items() if k in default_params})
    return params

# ============================================================
# The BDT method: FastBDT (Python interface PyFastBDT, no basf2 needed)
# ============================================================

from sklearn.metrics import roc_auc_score                # noqa: E402

if not hasattr(np, "bool"):          # older PyFastBDT uses np.bool, which numpy 1.24-1.26 removed
    np.bool = bool
try:
    from PyFastBDT import FastBDT                        # noqa: E402
except ImportError as error:
    raise SystemExit(f"PyFastBDT not found ({error}): install FastBDT with its Python interface (see README.md)")

method = "FastBDT"
model_ext = "weightfile"                                 # models: <output_dir>/bdt_<mode>_fold<k>.weightfile
n_trees_key = "nTrees"                                   # the parameter that counts the trees

# starting values (basf2 defaults); overridden by <output_dir>/best_params.json if optimise_bdt.py has written one
default_params = dict(
    nTrees=200,             # number of trees (boosting rounds)
    depth=3,                # depth of each tree
    shrinkage=0.1,          # each tree's correction is scaled by this (learning rate)
    subsample=0.5,          # fraction of candidates used for each tree
    nCuts=8,                # each input is binned into 2^nCuts equal-frequency bins
)

# tuning grid of optimise_bdt.py: steps(lowest, highest, step size); parameters not listed keep their default.
# Same ranges and steps as the XGBoost table where FastBDT has the parameter (it has no min_child_weight,
# gamma, alpha or lambda).
grid = dict(
    nTrees=steps(50, 500, 50),
    depth=steps(1, 9, 1),
    shrinkage=steps(0.02, 0.5, 0.02),
    subsample=steps(0.5, 1.0, 0.1),
    # nCuts=steps(4, 10, 1),          # uncomment to tune the binning too
)


def simplicity(p):
    """Sort key of the tuning choice: shallower trees, fewer trees, then smaller shrinkage come first."""
    return p["depth"], p["nTrees"], p["shrinkage"]


curve_folds = [0]                    # learning curve only for fold 0: FastBDT is retrained for every point of it
curve_points = 8                     # number of tree counts on the curve (log spaced up to nTrees)


def classifier(params):
    p = dict(default_params, **params)
    binning = np.full(len(variables), int(p["nCuts"]), dtype=np.uint32)   # uint32: what the C library expects
    return FastBDT.Classifier(binning=binning, nTrees=int(p["nTrees"]), depth=int(p["depth"]),
                              shrinkage=float(p["shrinkage"]), subsample=float(p["subsample"]))


def train(d, params, eval_sets=()):
    """FastBDT on the training-region candidates of d (d["use"]) with balanced class weights.
    eval_sets is ignored (no per-tree record)."""
    w = balanced_weights(d)[d["use"]]
    model = classifier(params)
    model.fit(inputs(d)[d["use"]], d["isSignalBDT"][d["use"]] == 1, w)
    return model


def predict(model, d):
    """BDT output (signal probability) for every candidate of d, crossfeed included."""
    return np.asarray(model.predict(inputs(d)), dtype=float)


def save_model(model, path):
    model.save(path)


def load_model(path):
    model = FastBDT.Classifier()
    model.load(path)
    return model


def importances(model):
    """Importance of each input variable (FastBDT's internal, gain-based ranking), in the order of `variables`."""
    r = model.internFeatureImportance()
    return np.array([r.get(i, 0.0) for i in range(len(variables))], dtype=float)


def learning_curve(model, train_data, test_data, params):
    """Loss and AUC on the training folds and the held-out fold for a few tree counts, each retrained."""
    n_max = int(dict(default_params, **params)["nTrees"])
    points = np.unique(np.geomspace(min(10, n_max), n_max, curve_points).astype(int))
    rows = []
    for n in points:
        m = model if n == n_max else train(train_data, dict(params, nTrees=int(n)))
        row = dict(n_trees=int(n))
        for name, d in (("train", train_data), ("val", test_data)):
            p, u = predict(m, d), d["use"]
            row[f"loss_{name}"] = weighted_loss(p, d)
            row[f"auc_{name}"] = float(roc_auc_score(d["isSignalBDT"][u], p[u], sample_weight=d["EventWeight"][u]))
        rows.append(row)
    return rows