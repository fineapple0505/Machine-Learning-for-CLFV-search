#!/usr/bin/env python3
# Hyperparameter optimisation of the BDT with Optuna (run after prepare_bdt_files.py, before train_bdt.py).
# Usage:  python3 optimise_bdt.py <mode> [--output-dir DIR] [--region FILE]
#
# The parameters, their ranges and step sizes are `grid` in bdt_config.py.
# Fast, and protected against over-optimisation:
#  - inner cross-validation on folds 1-4; fold 0 is never used, so the fold-0 numbers of train_bdt.py stay unbiased
#  - grids with fixed step sizes
#  - poor trials are stopped after the first inner split; the study stops when the best has not changed for a while
#  - the chosen set is the simplest one whose loss is within one standard error of the best, not the noisy minimum
# Output in <output_dir>: best_params.json (read by train_bdt.py), optuna_trials.csv, optuna_results.png

import csv
import hashlib
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna

from bdt_config import (concat, default_params, grid, load_params, load_region, method, n_folds, parse_args, predict,
                        read_files, simplicity, train, weighted_loss)

# ============================================================
# Settings
# ============================================================

args = parse_args("Tune the BDT hyperparameters")
output_dir = args.output_dir
fold_files = [f"{output_dir}/bdt_fold{k}.root" for k in range(n_folds)]

tune_folds = [1, 2, 3, 4]      # fold 0 stays untouched
max_trials = 150               # at most this many trials per run
patience = 30                  # stop when the best trial has not changed for this many trials


def values(t):
    """Parameter values of a trial (Optuna stores the grid positions)."""
    return {n: grid[n][t.params[n]] for n in grid}


def all_values(t):
    """Every parameter of a trial: the grid values and, for parameters not in the grid, the defaults."""
    return dict(default_params, **values(t))


def nearest(v, x):
    """Position of the grid value closest to x."""
    return int(np.argmin([abs(g - x) for g in v]))


# ============================================================
# One trial: train on 3 tuning folds, score on the 4th, four times
# ============================================================


def objective(trial):
    params = dict(default_params, **{n: v[trial.suggest_int(n, 0, len(v) - 1)] for n, v in grid.items()})
    losses = []
    for step, k in enumerate(tune_folds):
        model = train(concat([folds[j] for j in tune_folds if j != k]), params)
        losses.append(weighted_loss(predict(model, folds[k]), folds[k]))   # weighted loss on fold k
        trial.report(float(np.mean(losses)), step)       # the pruner may stop a poor trial here
        if trial.should_prune():
            raise optuna.TrialPruned()
    trial.set_user_attr("error", float(np.std(losses, ddof=1) / np.sqrt(len(losses))))   # standard error
    return float(np.mean(losses))


def progress(study, trial):
    """One line per trial; stop the study when the best trial has not changed for `patience` trials."""
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial.number if complete else None
    loss = trial.value if trial.value is not None else float("nan")
    print(f"trial {trial.number:3d} {trial.state.name:8s} loss {loss:.5f}   best so far: trial {best}")
    if best is not None and trial.number - best >= patience:
        study.stop()


# ============================================================
# Results: choice, table, plot, best_params.json
# ============================================================


def write_results(study):
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise SystemExit("no complete trial")
    best = min(done, key=lambda t: t.value)
    close = [t for t in done if t.value <= best.value + best.user_attrs["error"]]   # equal within the noise
    chosen = min(close, key=lambda t: simplicity(all_values(t)))

    names = list(grid)
    with open(f"{output_dir}/optuna_trials.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "state", "loss", "error", "minutes"] + names)
        for t in study.trials:
            minutes = t.duration.total_seconds() / 60 if t.duration else None
            v = values(t) if t.state == optuna.trial.TrialState.COMPLETE else {}
            writer.writerow([t.number, t.state.name, t.value, t.user_attrs.get("error"), minutes]
                            + [v.get(n) for n in names])

    x, y = [t.number for t in done], np.array([t.value for t in done])
    n_cols = 3
    n_rows = int(np.ceil((len(names) + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.3 * n_cols, 3.5 * n_rows), sharey=True, squeeze=False)
    axes = axes.flat
    axes[0].plot(x, y, "o", color="grey", label="trial")
    axes[0].plot(x, np.minimum.accumulate(y), "-", color="black", label="best so far")
    axes[0].axhspan(best.value, best.value + best.user_attrs["error"], color="green", alpha=0.2,
                    label="within 1 std. error of best")
    axes[0].plot(chosen.number, chosen.value, "*", color="red", markersize=14, label="chosen")
    axes[0].set_xlabel("Trial")
    axes[0].set_ylabel("Weighted loss (inner folds)")
    axes[0].set_title(method, loc="left", fontsize=10)
    axes[0].legend(fontsize=8)
    for ax, n in zip(axes[1:], names):                   # loss vs each parameter, colour = trial number
        ax.scatter([t.params[n] for t in done], y, c=x, cmap="viridis", s=18)
        ax.axvline(chosen.params[n], color="red", linestyle="--", linewidth=1)
        ticks = range(0, len(grid[n]), max(1, len(grid[n]) // 6))   # at most ~7 labels
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{grid[n][i]:g}" for i in ticks])
        ax.set_xlim(-0.5, len(grid[n]) - 0.5)
        ax.set_xlabel(n)
    for ax in axes[len(names) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{output_dir}/optuna_results.png", dpi=150)

    with open(f"{output_dir}/best_params.json", "w") as f:
        json.dump(all_values(chosen), f, indent=2)

    print("====================================")
    print(f"{len(done)} complete trials, {len(study.trials) - len(done)} pruned or failed")
    for label, t in (("start", study.trials[0]), ("best", best), ("chosen", chosen)):
        if t.state == optuna.trial.TrialState.COMPLETE:
            print(f"{label:7s} trial {t.number:3d}: loss {t.value:.5f} +- {t.user_attrs['error']:.5f}   {values(t)}")
    for n in names:                                      # best value on the edge of its grid: extend the grid
        lowest_possible = 0 if grid[n][0] <= 0 else (1 if isinstance(grid[n][0], int) else 0)
        if best.params[n] == len(grid[n]) - 1 or (best.params[n] == 0 and grid[n][0] > lowest_possible):
            print(f"  {n} = {values(best)[n]:g} is at the edge of its grid {grid[n]}: consider extending it")
    try:
        importance = optuna.importance.get_param_importances(study)
        print("parameter importance: " + ", ".join(f"{k} {v:.2f}" for k, v in importance.items()))
    except Exception as error:
        print(f"(parameter importance not available: {error})")
    print(f"Written: {output_dir}/best_params.json (chosen trial), optuna_trials.csv, optuna_results.png")
    print("====================================")


# ============================================================
# Run
# ============================================================

region = load_region(args.region_file)
folds = {k: read_files([fold_files[k]], region) for k in tune_folds}
for k, d in folds.items():
    print(f"fold {k}: {int((d['use'] & (d['isSignalBDT'] == 1)).sum())} signal, "
          f"{int((d['use'] & (d['isSignalBDT'] == 0)).sum())} background candidates in the training region")

optuna.logging.set_verbosity(optuna.logging.WARNING)
grid_id = hashlib.md5(json.dumps(grid, sort_keys=True).encode()).hexdigest()[:8]   # new grid -> new study
study = optuna.create_study(study_name=f"{method}_{args.mode}_balanced_grid_{grid_id}",   # balanced class weights
                            storage=f"sqlite:///{output_dir}/optuna_{args.mode}.db",
                            load_if_exists=True, direction="minimize", sampler=optuna.samplers.TPESampler(seed=1),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0))
if len(study.trials) == 0:                               # trial 0 = the current parameters (nearest grid point)
    start = load_params(output_dir)
    study.enqueue_trial({n: nearest(v, start[n]) for n, v in grid.items()})
study.optimize(objective, n_trials=max_trials, callbacks=[progress])
write_results(study)
