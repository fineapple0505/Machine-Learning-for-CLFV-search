#!/usr/bin/env python3
# Make the k-fold files bdt_fold0.root ... bdt_fold4.root for one tau -> l h h mode.
# Usage:  python3 prepare_bdt_files.py <mode> [--input-dir DIR] [--output-dir DIR]      e.g.  python3 prepare_bdt_files.py muKpi
#
# Every candidate gets isSignalBDT (1 signal file, 0 background, -1 crossfeed), EventWeight and sampleID,
# and goes to fold __event__ % 5 (all candidates of an event in the same fold).

import os
import shutil
import subprocess

import ROOT

from bdt_config import (background_file, backgrounds, crossfeed_file, crossfeed_modes, fold_columns, mass, modes,
                        n_folds, parse_args, signal_file, tree_name)

args = parse_args("Make the k-fold BDT input files")
mode = args.mode
tmp_dir = f"{args.output_dir}/tmp"
fold_files = [f"{args.output_dir}/bdt_fold{k}.root" for k in range(n_folds)]

shutil.rmtree(tmp_dir, ignore_errors=True)        # no leftovers from an interrupted run
os.makedirs(tmp_dir)

# ============================================================
# Optional cuts: OFF by default (the input ntuples already have their cuts)
# ============================================================

apply_preselection = False    # True: apply the cuts below to every sample
apply_truth_match = False     # True: keep only truth-matched signal candidates

lepton_id = "tau_sig_lep_electronID" if mode.startswith("e") else "tau_sig_lep_muonID"
hadrons = mode[1:] if mode.startswith("e") else mode[2:]       # e.g. "pipi", "Kpi", "piK", "KK"

cuts = [
    "nGoodTracks == 4",                                # 3 x 1 topology
    "totalCharge == 0",
    f"{lepton_id} > 0.9",                              # lepton identification
    f"{mass} > 1.5 && {mass} < 2.0",                   # loose window around m_tau (keeps sidebands)
    "tau_sig_deltaE > -0.5 && tau_sig_deltaE < 0.5",   # loose Delta E window
    "visibleEnergyOfEventCMS < 10.4",                  # remove Bhabha / mu mu like events
    "thrust < 0.97",                                   # remove back-to-back QED events
    "missingMomentumOfEventCMS_theta > 0.3 && missingMomentumOfEventCMS_theta < 2.7",
    "tau_sig_chiProb > 0",                             # vertex fit converged (also drops NaN)
]
if hadrons.startswith("K"):
    cuts.append("tau_sig_h1_kaonID > 0.5")             # h1 is a kaon
if hadrons.endswith("K"):
    cuts.append("tau_sig_h2_kaonID > 0.5")             # h2 is a kaon

# signal truth matching (mcErrors == 0: correct; 2048: correct except an added brems photon)
signal_truth = "tau_sig_mcErrors == 0 || tau_sig_mcErrors == 2048"

background_cuts = cuts if apply_preselection else []
signal_cuts = background_cuts + ([signal_truth] if apply_truth_match else [])
background_cut = " && ".join(f"({c})" for c in background_cuts)   # "" = no cut
signal_cut = " && ".join(f"({c})" for c in signal_cuts)           # "" = no cut

print(f"Input: {args.input_dir}   Output: {args.output_dir}")
print(f"Preselection: {apply_preselection}   Truth matching: {apply_truth_match}")

# ============================================================
# Label, weight and split one sample
# ============================================================


def usable(path):
    """True if the file exists, has the candidate tree with entries and the __event__ branch (else says why)."""
    if not os.path.exists(path):
        print(f"MISSING, skipped: {path}")
        return False
    f = ROOT.TFile.Open(path)
    tree = f.Get(tree_name) if f and not f.IsZombie() else None
    n = tree.GetEntries() if tree else 0
    if f:
        f.Close()
    if n == 0:
        print(f"NO '{tree_name}' TREE OR EMPTY, skipped: {path}")
        return False
    if "__event__" not in set(map(str, ROOT.RDataFrame(tree_name, path).GetColumnNames())):
        print(f"NO __event__ BRANCH (needed for the folds), skipped: {path}")
        return False
    return True


def write_sample(input_file, cut, target, weight, sample_id):
    """Fold files of one sample in tmp_dir; returns the number of candidates. Only fold_columns are kept, so
    every sample has the same branches; one that a sample lacks is added as NaN (e.g. mcErrors)."""
    df = ROOT.RDataFrame(tree_name, input_file)
    present = set(map(str, df.GetColumnNames()))
    if cut:
        df = df.Filter(cut)
    for c in fold_columns:
        if c not in present:
            print(f"   {c} not in {os.path.basename(input_file)}: set to NaN")
            df = df.Define(c, "TMath::QuietNaN()")
    df = df.Define("isSignalBDT", str(float(target)))
    df = df.Define("EventWeight", str(float(weight)))
    df = df.Define("sampleID", str(sample_id))
    columns = list(dict.fromkeys(fold_columns + ["isSignalBDT", "EventWeight", "sampleID"]))

    options = ROOT.RDF.RSnapshotOptions()
    options.fLazy = True
    n_candidates = df.Count()
    snapshots = []                      # keep the handles, otherwise the lazy writes are cancelled
    for k in range(n_folds):
        fold_cut = f"__event__ % {n_folds} == {k}"
        snapshots.append(df.Filter(fold_cut).Snapshot(tree_name, f"{tmp_dir}/fold{k}_{sample_id:03d}.root",
                                                      columns, options))
    return n_candidates.GetValue()      # one event loop: count + all fold snapshots


# ============================================================
# Backgrounds (sampleID 1-23)
# ============================================================

sum_bkg = 0.0
for sample_id, (name, weight) in enumerate(backgrounds, start=1):
    path = f"{args.input_dir}/{background_file.format(sample=name, mode=mode)}"
    if not usable(path):
        continue
    n = write_sample(path, background_cut, 0, weight, sample_id)
    sum_bkg += n * weight
    print(f"{name:15s} {n:9d} candidates   weight {weight}")
if sum_bkg == 0:
    raise SystemExit("no background candidates: check --input-dir and the file names in bdt_config.py")

# ============================================================
# Signal (sampleID 0): total signal weight = total background weight
# ============================================================

path = f"{args.input_dir}/{signal_file.format(mode=mode)}"
if not usable(path):
    raise SystemExit("no signal file: check --input-dir and signal_file in bdt_config.py")
df = ROOT.RDataFrame(tree_name, path)
n_sig = (df.Filter(signal_cut) if signal_cut else df).Count().GetValue()
signal_weight = sum_bkg / max(n_sig, 1)
write_sample(path, signal_cut, 1, signal_weight, 0)
print(f"{'signal':15s} {n_sig:9d} candidates   weight {signal_weight:.4g}")

# ============================================================
# Crossfeed (sampleID 100 + index in `modes`): other modes' signal MC reconstructed as this mode.
# isSignalBDT = -1: never trained on, only plotted. Weight per candidate = signal weight x
# n_generated[this mode] / n_generated[other mode], i.e. the same branching fraction as the signal.
# ============================================================

n_generated = {}              # generated events per mode, e.g. {"eKK": 1e6, "muKK": 5e5}; empty = all equal

for other in crossfeed_modes(mode):
    path = f"{args.input_dir}/{crossfeed_file.format(other=other, mode=mode)}"
    if not os.path.exists(path):
        print(f"no crossfeed file, skipped: {path}")
        continue
    if not usable(path):
        continue
    weight = signal_weight * n_generated.get(mode, 1.0) / n_generated.get(other, 1.0)
    n = write_sample(path, background_cut, -1, weight, 100 + modes.index(other))
    print(f"{'crossfeed ' + other:15s} {n:9d} candidates   weight {weight:.4g}")

# ============================================================
# Merge into one file per fold
# ============================================================

for k in range(n_folds):
    parts = sorted(f"{tmp_dir}/{f}" for f in os.listdir(tmp_dir) if f.startswith(f"fold{k}_"))
    subprocess.run(["hadd", "-f", fold_files[k]] + parts, check=True, stdout=subprocess.DEVNULL)

shutil.rmtree(tmp_dir)

print("====================================")
print("Preparation finished.")
for f in fold_files:
    print(f"Fold file: {f}")
print("====================================")
