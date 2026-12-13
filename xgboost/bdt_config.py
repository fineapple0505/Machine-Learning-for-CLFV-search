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
# The BDT method: XGBoost
# ============================================================

import xgboost as xgb                                    # noqa: E402

method = "XGBoost"
model_ext = "json"                                       # models: <output_dir>/bdt_<mode>_fold<k>.json
n_trees_key = "n_estimators"                             # the parameter that counts the trees

# starting values; overridden by <output_dir>/best_params.json if optimise_bdt.py has written one
default_params = dict(
    n_estimators=300,       # number of trees (boosting rounds)
    max_depth=3,            # depth of each tree
    learning_rate=0.1,      # each tree's correction is scaled by this
    min_child_weight=1.0,   # a split must leave at least this much (weight x p(1-p)) in each leaf
    gamma=0.0,              # a split must reduce the loss by at least this
    reg_alpha=0.0,          # L1 penalty on the leaf values
    reg_lambda=1.0,         # L2 penalty on the leaf values
    subsample=0.8,          # fraction of candidates used for each tree
)

# tuning grid of optimise_bdt.py: steps(lowest, highest, step size); parameters not listed keep their default
grid = dict(
    n_estimators=steps(50, 500, 50),
    max_depth=steps(1, 9, 1),
    min_child_weight=steps(0, 10, 1),
    learning_rate=steps(0.02, 0.5, 0.02),
    gamma=steps(0, 10, 1),
    reg_alpha=steps(0, 20, 1),
    reg_lambda=steps(0, 20, 1),
    subsample=steps(0.5, 1.0, 0.1),
)


def simplicity(p):
    """Sort key of the tuning choice: shallower trees, fewer trees, then more regularisation come first."""
    return (p["max_depth"], p["n_estimators"], -p["min_child_weight"], -p["gamma"], -p["reg_alpha"],
            -p["reg_lambda"])


curve_folds = list(range(n_folds))     # learning curve for these folds (free for XGBoost: recorded while training)


def train(d, params, eval_sets=()):
    """XGBoost on the training-region candidates of d (d["use"]) with balanced class weights; loss and AUC on
    eval_sets after every tree (same weighting)."""
    w = balanced_weights(d)[d["use"]]
    model = xgb.XGBClassifier(**params, objective="binary:logistic", eval_metric=["auc", "logloss"],
                              tree_method="hist", missing=np.nan)
    model.fit(inputs(d)[d["use"]], d["isSignalBDT"][d["use"]], sample_weight=w,
              eval_set=[(inputs(e)[e["use"]], e["isSignalBDT"][e["use"]]) for e in eval_sets] or None,
              sample_weight_eval_set=[balanced_weights(e)[e["use"]] for e in eval_sets] or None,
              verbose=False)
    return model


def predict(model, d):
    """BDT output (signal probability) for every candidate of d, crossfeed included."""
    return model.predict_proba(inputs(d))[:, 1]


def save_model(model, path):
    model.save_model(path)


def load_model(path):
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model


def importances(model):
    """Importance of each input variable (gain), in the order of `variables`."""
    return np.asarray(model.feature_importances_, dtype=float)


def learning_curve(model, train_data, test_data, params):
    """Loss and AUC after every tree on the training folds and the held-out fold (model trained with
    eval_sets=[train_data, test_data])."""
    h = model.evals_result()
    return [dict(n_trees=i + 1, loss_train=h["validation_0"]["logloss"][i], loss_val=h["validation_1"]["logloss"][i],
                 auc_train=h["validation_0"]["auc"][i], auc_val=h["validation_1"]["auc"][i])
            for i in range(len(h["validation_0"]["logloss"]))]