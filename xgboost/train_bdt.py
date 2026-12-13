#!/usr/bin/env python3
# k-fold (k = 5) training of the BDT for one tau -> l h h mode (run prepare_bdt_files.py first).
# Usage:  python3 train_bdt.py <mode> [--output-dir DIR] [--region FILE]
#
# Fold k model: trained on the 4 other folds, applied to fold k (never seen in its training).
# Every candidate therefore gets one unbiased ("out-of-fold") BDT score.

import csv

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from bdt_config import (concat, curve_folds, learning_curve, load_params, load_region, method, model_ext, n_folds,
                        parse_args, predict, read_files, save_model, train, train_in_box, weighted_loss)

args = parse_args("k-fold BDT training")
output_dir = args.output_dir
fold_files = [f"{output_dir}/bdt_fold{k}.root" for k in range(n_folds)]
model_files = [f"{output_dir}/bdt_{args.mode}_fold{k}.{model_ext}" for k in range(n_folds)]

params = load_params(output_dir)       # defaults, or <output_dir>/best_params.json if it exists
region = load_region(args.region_file)
print(f"{method} parameters: {params}")
print(f"Classes restricted to the {region['nbox']:g} delta box in training: {', '.join(train_in_box) or 'none'}")

folds = [read_files([f], region) for f in fold_files]


def metrics(d, p):
    """Weighted AUC and loss of outputs p on the training-region candidates of d, and the labels and outputs used."""
    t, w = d["isSignalBDT"][d["use"]], d["EventWeight"][d["use"]]
    return roc_auc_score(t, p[d["use"]], sample_weight=w), weighted_loss(p, d), t, p[d["use"]]


# ============================================================
# k-fold training
# ============================================================

rows, curve = [], []
for k in range(n_folds):
    train_data = concat([folds[j] for j in range(n_folds) if j != k])
    test_data = folds[k]
    model = train(train_data, params, eval_sets=[train_data, test_data])
    save_model(model, model_files[k])

    auc_tr, loss_tr, t_tr, p_tr = metrics(train_data, predict(model, train_data))
    auc_te, loss_te, t_te, p_te = metrics(test_data, predict(model, test_data))
    row = dict(fold=k, n_train=len(t_tr), n_test=len(t_te), auc_train=auc_tr, auc_test=auc_te,
               loss_train=loss_tr, loss_test=loss_te,
               ks_p_signal=ks_2samp(p_tr[t_tr == 1], p_te[t_te == 1]).pvalue,
               ks_p_background=ks_2samp(p_tr[t_tr == 0], p_te[t_te == 0]).pvalue)
    rows.append(row)
    print("====================================")
    print(f"Fold {k}: trained on {n_folds - 1} folds ({row['n_train']} cand.), tested on fold {k} ({row['n_test']} cand.)")
    print(f"  AUC  train {auc_tr:.4f}   test {auc_te:.4f}")
    print(f"  loss train {loss_tr:.4f}   test {loss_te:.4f}")
    print(f"  KS p signal {row['ks_p_signal']:.3f}   background {row['ks_p_background']:.3f}")

    if k in curve_folds:               # learning curve: loss and AUC vs number of trees
        curve += [dict(fold=k, **r) for r in learning_curve(model, train_data, test_data, params)]

for name, table in (("kfold_metrics", rows), ("learning_curve", curve)):
    with open(f"{output_dir}/{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

auc_test = np.array([r["auc_test"] for r in rows])
print("====================================")
print(f"k-fold test AUC: {auc_test.mean():.4f} +- {auc_test.std(ddof=1):.4f}  (mean +- std over {n_folds} folds)")
print(f"Models: {output_dir}/bdt_{args.mode}_fold*.{model_ext}   Tables: kfold_metrics.csv, learning_curve.csv")
print("====================================")
