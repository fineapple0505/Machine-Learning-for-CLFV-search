# τ → ℓhh candidate-level BDT (XGBoost and FastBDT versions)

These scripts train a BDT that separates τ → ℓhh signal from background, candidate by candidate, with 5-fold cross-validation. They make a report with the signal region, a Punzi-optimised working point, overtraining checks and many plots.

There are two versions. They differ only in the BDT method:

| Folder | Method | Python package |
|---|---|---|
| `xgboost/` | XGBoost | `xgboost` |
| `fastbdt/` | FastBDT | `PyFastBDT` (FastBDT's Python interface) |

In the two folders, `prepare_bdt_files.py`, `optimise_bdt.py`, `train_bdt.py`, `plot_bdt.py` and `signal_region.C` are identical. In `bdt_config.py`, only the last section ("The BDT method") differs. No script imports basf2: the scripts need ROOT (with PyROOT) and Python packages. That is why there are two ways to run them: **A** with your own environment and no basf2, **B** inside the basf2 environment.

```
README.md          this file
environment.yml    complete environment for way A (ROOT, FastBDT and all Python packages)
requirements.txt   the Python packages (pip names), with the two non-pip programs listed at the top
run_all.sh         runs every step for one mode
xgboost/           XGBoost version
fastbdt/           FastBDT version
```

## Reproduction for Machine Learning for Physics Research Course

The environment specifications are as described below. There are 5 total steps, out of which 3 can be run to redo the hyperparameter optimisation, BDT training and plotting. The other two, signal region definition and prepration of files for BDT training cannot be done explicitly as the files required for these steps are aignificantly large. Thus, the computed signal region and BDT training files are provided; everything after this is reproducible. This can be done by running the codes separately, or by running the run_reproduce.sh script; which runs the optimisation, training and plotting.

```bash
./run_reproduce.sh <xgboost|fastbdt> <mode>
./run_reproduce.sh xgboost eKK
```

## A. Without basf2 (from scratch)

Everything comes from conda-forge, ROOT and FastBDT included. No compiler is needed. This works on Linux and macOS and was tested end to end on Linux with ROOT 6.40, xgboost 3.4, FastBDT 6.0 and optuna 5.1.

### A1. Install conda (once)

Skip this if `conda`, `mamba` or `micromamba` already works. Otherwise install Miniforge, which brings conda set up for conda-forge:

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b -p $HOME/miniforge3
$HOME/miniforge3/bin/conda init bash        # then open a new terminal
```

### A2. Create the environment (once)

Run this in the folder of this README:

```bash
conda env create -f environment.yml          # about 4 GB on disk, a few minutes
```

`environment.yml` installs:
- python 3.12;
- ROOT (PyROOT, RooFit, `hadd`);
- numpy, scipy, scikit-learn, matplotlib;
- xgboost;
- FastBDT with PyFastBDT;
- optuna;
- plothist.

### A3. Run (every session)

```bash
conda activate tau_lhh_bdt
python3 -c "import ROOT, numpy, scipy, sklearn, matplotlib, xgboost, optuna; from PyFastBDT import FastBDT; print('ok')"

./run_all.sh xgboost eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root /scratch2/tau_lhh/eKK_hIDprecuts
./run_all.sh fastbdt eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root /scratch2/tau_lhh/eKK_hIDprecuts
```

The arguments are: version, mode, the **skimmed** signal file for the signal region, and the folder of the **BDT input ntuples** (skim with preselection). Leave the folder out to use `input_dir` in `bdt_config.py`. `run_all.sh` and the individual steps are described in "Running the steps" below.

**Without conda, with a ROOT you already have:** if `root` and `python3 -c "import ROOT"` work, install the Python packages for that same `python3`:

```bash
python3 -m pip install --user -r requirements.txt
```

For the FastBDT version, also build FastBDT as in B3 below.

## B. With basf2

The basf2 environment brings ROOT, numpy, scipy, scikit-learn, matplotlib and (in recent releases) xgboost. You add only what is missing, for your user, without touching the basf2 installation.

### B1. Set up basf2 (every session)

```bash
source /cvmfs/belle.cern.ch/tools/b2setup <release>        # e.g. the release you analyse with
```

### B2. Add the missing Python packages (once per release)

```bash
python3 -c "import ROOT, numpy, scipy, sklearn, matplotlib; print('basf2 python ok')"
python3 -c "import xgboost; print('xgboost', xgboost.__version__)" || python3 -m pip install --user "xgboost>=1.6"
python3 -m pip install --user optuna plothist
```

Don't install numpy, scipy, scikit-learn or matplotlib with `pip --user` here. They would hide the versions basf2 was built with.

### B3. FastBDT's Python interface (FastBDT version only, once per release)

basf2 contains the FastBDT library, but usually not its stand-alone Python interface. First check whether it's already there:

```bash
python3 -c "from PyFastBDT import FastBDT; FastBDT.PrintVersion()"
```

If that fails, build it with the basf2 compiler and Python (about a minute):

```bash
git clone https://github.com/belle2/FastBDT.git
cd FastBDT && mkdir -p build && cd build
cmake .. -DPYTHON=$(which python3) -DBUILD_TESTING=OFF
cmake --build . -j4
python3 -m pip install --user .          # installs PyFastBDT (with its library) for your user
cd /tmp && python3 -c "from PyFastBDT import FastBDT; FastBDT.PrintVersion()"
```

This needs CMake ≥ 3.13 and a C++14 compiler. Both come with the basf2 setup; if `cmake` is missing, use the system's. PyFastBDT is tied to the Python version, so repeat B2 and B3 when you change to a release with a different Python.

### B4. Run

```bash
source /cvmfs/belle.cern.ch/tools/b2setup <release>
./run_all.sh xgboost eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root /scratch2/tau_lhh/eKK_hIDprecuts
./run_all.sh fastbdt eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root /scratch2/tau_lhh/eKK_hIDprecuts
```

## Running the steps

### All steps at once: `run_all.sh`

```bash
./run_all.sh <xgboost|fastbdt> <mode> <skimmed signal file> [input folder]
TUNE=0 ./run_all.sh ...        # skip the tuning (uses best_params.json if it exists, else the defaults)
```

It runs these steps in the version's folder and stops at the first error:
1. `signal_region.C`, which writes `signal_region_<mode>.json`;
2. `prepare_bdt_files.py`;
3. `optimise_bdt.py`;
4. `train_bdt.py`;
5. `plot_bdt.py`.

The report is `<version>/bdt_<mode>/plots/bdt_report_<mode>.pdf`, and every step's log is in `<version>/bdt_<mode>/`. Tuning is the slowest step: up to 100 trials of four trainings each. With `TUNE=0` the whole chain takes minutes.

### The steps one by one

Run these from the version's folder (`cd xgboost` or `cd fastbdt`). `bdt_config.py` must be in the folder you run from.

```bash
# 0. signal region, once per mode, on the skimmed signal MC (without preselection cuts)
root -l -b -q 'signal_region.C("/scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root")'
#    -> signal_region_eKK.json here; to write it elsewhere, give the 5th argument (output folder):
#       root -l -b -q 'signal_region.C("<skim file>", "", "", "", "<output folder>")'

# 1. fold files from the BDT input ntuples (skim with preselection)
python3 prepare_bdt_files.py eKK

# 1b. optional: tune the hyperparameters
python3 optimise_bdt.py eKK 2>&1 | tee bdt_eKK/optimise_log.txt

# 2. k-fold training (reads bdt_eKK/best_params.json if it exists)
python3 train_bdt.py eKK | tee bdt_eKK/train_log.txt

# 3. report
python3 plot_bdt.py eKK | tee bdt_eKK/plot_log.txt
```

Mode names are those in `modes` in `bdt_config.py`.

## Files

| File | What it does |
|---|---|
| `signal_region.C` | ROOT macro. Fits M and ΔE of the **skimmed** signal MC with asymmetric Crystal Balls (μ, δᴸ, δᴿ), finds the M–ΔE rotation ρ, and makes the ±20δ box and the rotated ellipse holding 90 % of the signal events. Writes `signal_region_<mode>.json` (read by all Python scripts), plus `region_<tag>.pdf` (fits, angle fit, full box, zoom), `region_<tag>.png` (zoom), `region_<tag>_angle.png` (the ⟨M⟩ vs ΔE line fit that gives ρ) and `region_<tag>.txt` |
| `bdt_config.py` | Shared settings: paths, samples, input variables, mass branches, signal and training region, reading of the fold files. Last section: the BDT method, its default hyperparameters and tuning grid |
| `prepare_bdt_files.py` | Reads the BDT input ntuples, labels every candidate (`isSignalBDT` = 1 signal, 0 background, −1 crossfeed), sets `EventWeight` and `sampleID`, and splits by `__event__ % 5` into `bdt_fold0.root` … `bdt_fold4.root` |
| `optimise_bdt.py` | Optional. Tunes the hyperparameters with Optuna on folds 1–4, and writes `best_params.json` |
| `train_bdt.py` | Trains five models, each on four folds, and applies each one to the fold it didn't see. Writes the models and per-fold AUC, loss, KS tests and the learning curve |
| `plot_bdt.py` | Gives every candidate its out-of-fold score and makes the report `plots/bdt_report_<mode>.pdf`, the single plots, `metrics.json`, `regions.csv`, `yields.csv`, `importance.csv` and `sample_sizes.csv` |

## Paths (input directories)

The paths are set at the top of `bdt_config.py`; `{mode}` is replaced by the mode:

```python
input_dir = "/scratch2/tau_lhh/{mode}_hIDprecuts"     # BDT input ntuples (skim with preselection cuts)
signal_file = "tau_{mode}_skimntuple.root"             # file names inside input_dir
background_file = "{sample}_{mode}.root"
crossfeed_file = "gen_{other}_{mode}.root"
output_dir = "bdt_{mode}"
region_file = "signal_region_{mode}.json"
```

Every script also accepts them on the command line, which overrides `bdt_config.py`:

```bash
python3 prepare_bdt_files.py eKK --input-dir /data/tau_lhh/eKK_hIDprecuts --output-dir /data/bdt/eKK_xgb
python3 optimise_bdt.py    eKK --output-dir /data/bdt/eKK_xgb --region /data/regions/signal_region_eKK.json
python3 train_bdt.py       eKK --output-dir /data/bdt/eKK_xgb --region /data/regions/signal_region_eKK.json
python3 plot_bdt.py        eKK --output-dir /data/bdt/eKK_xgb --region /data/regions/signal_region_eKK.json
```

`python3 <script> --help` lists the options. `{mode}` also works on the command line, for example `--input-dir '/data/{mode}_files'`.

Use the same `--output-dir` (and `--region`) for all steps of one training. For a comparison of XGBoost and FastBDT on the same fold files, run `prepare_bdt_files.py` once, then the other steps of each version with its own `--output-dir`. Alternatively, copy the fold files into both folders.

## The signal region

`signal_region.C` writes everything the BDT scripts need into `signal_region_<mode>.json`:

| Key | Meaning |
|---|---|
| `mass`, `delta_e` | The branches it fitted (`VAR_M`, `VAR_E`). The scripts stop if these differ from `mass`, `delta_e` in `bdt_config.py` |
| `muM`, `dML`, `dMR` | μ, δᴸ, δᴿ of M |
| `muE`, `dEL`, `dER` | μ, δᴸ, δᴿ of ΔE |
| `rho` | Rotation of the ellipse [rad] |
| `nbox` | Box half-width in δ (20) |
| `n`, `frac` | Size of the ellipse that holds `frac` (90 %) of the signal events in the box |
| `fitted`, `cut`, `n_in_box`, `n_from` | Which file, cut and options were used |

The `.txt` file has the same numbers for reading by eye. The scripts read only the JSON.

- **Box** (k δ): μ − kδᴸ < x < μ + kδᴿ in both M and ΔE.
- **Ellipse**: rotate by ρ, divide each side by its own δ: r = √((u/δ_M)² + (v/δ_E)²), with δᴸ where u (or v) < 0 and δᴿ where it is > 0. A candidate is inside the n-ellipse if r < n; an event is inside if one of its candidates is.

**Changing the mass branch:** set `VAR_M` in `signal_region.C` and `mass` in `bdt_config.py` to the same branch, and rerun the macro. Do the same with `VAR_E` and `delta_e` for ΔE.

## The training region

`train_in_box` in `bdt_config.py` sets which classes are restricted to the 20δ box in training. A candidate counts as inside if its own M and ΔE are.

| `train_in_box` | Signal trained on | Background trained on |
|---|---|---|
| `("signal", "background")` (default) | in the box | in the box |
| `("signal",)` | in the box | all |
| `("background",)` | all | in the box |
| `()` | all | all |

Crossfeed is never trained on. Changing this option needs no new `prepare_bdt_files.py` run; rerun the tuning (if you tune), the training and the report.

**Class weights in training.** `prepare_bdt_files.py` gives the signal a weight such that signal and background have the same total weight over the **whole** sample. Inside the box there is only a small part of the background (about 1 %), so with those weights the signal would outweigh it there by ~25–100 : 1. Training therefore uses `balanced_weights()` (`bdt_config.py`):
- inside the training region, the weights are rescaled so that signal and background have the same total weight, with a mean weight of 1;
- the luminosity ratios between the background samples stay as they are.

The same weights are used in every loss: the tuning loss, the per-fold loss in `train_bdt.py`, and the learning curves. The AUCs don't depend on this, because they don't change when one class is rescaled as a whole.

## Tuning (`optimise_bdt.py`)

The parameters, ranges and step sizes are `grid` in `bdt_config.py`. `steps(lowest, highest, step)` builds one list of values; delete a line to keep that parameter at its default.

| XGBoost | FastBDT | Range | Step |
|---|---|---|---|
| `n_estimators` | `nTrees` | 50–500 | 50 |
| `max_depth` | `depth` | 1–9 | 1 |
| `learning_rate` | `shrinkage` | 0.02–0.5 | 0.02 |
| `subsample` | `subsample` | 0.5–1.0 | 0.1 |
| `min_child_weight` | – | 0–10 | 1 |
| `gamma` | – | 0–10 | 1 |
| `reg_alpha` (alpha) | – | 0–20 | 1 |
| `reg_lambda` (lambda) | – | 0–20 | 1 |
| – | `nCuts` (2^nCuts bins per input) | fixed at 8; a commented line tunes 4–10 | 1 |

FastBDT has no `min_child_weight`, `gamma`, `alpha` or `lambda`.

How it works and how it avoids over-optimisation:

- **Inner cross-validation:** each trial trains on three of folds 1–4 and scores the weighted cross-entropy on the fourth, four times. Fold 0 is never used, so the fold-0 numbers stay an unbiased check.
- **Pruning:** a trial worse than the median of earlier trials after an inner split is stopped (pruned).
- **Stopping:** at most `max_trials` (150) trials per run. The run stops when the best trial hasn't changed for `patience` (30) trials.
- **Choice:** the **simplest** trial whose loss is within one standard error of the best. Simplest means shallower trees, then fewer trees, then more regularisation (XGBoost) or smaller shrinkage (FastBDT). This is written to `best_params.json`.
- **Output:** `optuna_trials.csv` lists every trial. `optuna_results.png` shows the loss per trial and against each parameter.
- **Resuming:** the study is stored in `optuna_<mode>.db` under a name made from the method and the grid. Running again with the same grid continues it; changing the grid starts a new study, so old trials are never mixed in.
- **Edge warnings:** the script warns when the best value is at the edge of a grid; extend the grid there.

Rerun the tuning when the input variables, `train_in_box`, the signal region or the MC change.

## Report (`plot_bdt.py`)

**The analysis region is the 20δ box.** Every number, efficiency, table, score distribution, correlation and input-variable plot uses only the candidates inside it, and efficiencies are relative to the true signal in the box. Only the M and ΔE plots draw candidates outside the box too, with the box marked: the fits, the 1D and 2D plots, the sculpting slices, and the before/after pages of M and ΔE.

The summary page starts with the sample sizes, also written to `plots/sample_sizes.csv` and printed at the start. For true signal, fake signal, the whole signal file, crossfeed and background, it gives the candidates, the events and (for background) the expected yield, both for everything in the fold files (passing the preselection of the input ntuples) and for the 20δ box. An event counts if it has at least one candidate of that class.

The report pages, in order:

1. Summary tables
2. Signal fits (ACB on the BDT sample, with the skimmed 3/5/20δ windows)
3. Region table: 3, 5, 20δ boxes and ellipses and the two 90 % ellipses (skimmed n, and n recomputed on the BDT sample), with counts of true/fake signal, crossfeed and background, candidate and event efficiencies, each with its own best Punzi cut. After the cut it also gives the number of true-signal **events** (events with at least one true-signal candidate in the region above the cut); `regions.csv` also has that as an efficiency (`sig_event_eff_after_cut`)
4. Score stacks
5. Overtraining (training region)
6. Efficiencies and ROC
7. Punzi scan
8. M and ΔE in 1D and 2D (box and both ellipses drawn; full box and zoom). Which regions are outlined is set by `regions_2d` near the top of `plot_bdt.py` (default: 20δ box, both 90 % ellipses, 3δ and 5δ ellipses)
9. Sculpting
10. k-fold
11. Learning curve
12. Importance: the method's own (gain-based) importance, and a cross-check, **permutation importance**: the drop of the out-of-fold ROC AUC (true signal vs background, training region) when one input is shuffled, ± its spread over `perm_repeats` shuffles. No retraining; computed on at most `perm_max_candidates` candidates. Both are also in `plots/importance.csv`
13. Correlations
14. Input variables
15. Belle II style before/after plots

**Working point:** the best Punzi cut in `punzi_region` (default: the 90 % ellipse of the BDT sample). That cut is used in every after-cut plot.

**True and fake signal:** true signal is a signal-file candidate with `tau_sig_mcErrors` 0 or 2048 (`true_signal_errors`); every other signal-file candidate is fake signal. All efficiencies, AUCs and the Punzi FOM use true signal; fake signal and crossfeed are drawn and listed separately.

## Differences between the two versions

| | XGBoost | FastBDT |
|---|---|---|
| Models | `bdt_<mode>_fold<k>.json` | `bdt_<mode>_fold<k>.weightfile` |
| Missing values (NaN) | Learned default direction per split | Own bin (bin 0) per input |
| Learning curve | Every tree, all five folds, recorded while training (free) | Fold 0 only, 8 tree counts, each retrained (`curve_folds`, `curve_points` in `bdt_config.py`) |
| Importance | Gain | FastBDT's internal ranking (gain-based) |
| Default parameters | 300 trees, depth 3, rate 0.1, subsample 0.8 | 200 trees, depth 3, shrinkage 0.1, subsample 0.5, nCuts 8 (basf2 defaults) |

Both read the same fold files and region file and write the same tables and report.

## Changes in this version

**Paths and options**
- Paths are set at the top of `bdt_config.py`, and can be overridden with `--input-dir`, `--output-dir` and `--region`.
- `signal_region.C` has a 5th argument for its output folder.

**prepare_bdt_files.py**
- Removes leftovers of an interrupted run before starting.
- Skips files without the tree, without entries, or without `__event__`, with a message (the earlier crash with `use of undeclared identifier '__event__'`).
- Stops with a clear message if the signal file or all backgrounds are missing.
- Keeps only the branches the scripts read. This gives smaller files, and the same branches in every sample, which `hadd` needs. A branch that a sample lacks is added as NaN.
- The optional mass-window cut uses `mass` from `bdt_config.py` instead of the fixed `tau_sig_M`.

**bdt_config.py**
- `backgrounds` and their weights are in `bdt_config.py`, so `prepare` and `plot` can't disagree.
- Infinite input values are treated as missing (XGBoost refuses `inf`).
- `load_params` ignores keys of the other method in `best_params.json`.

**optimise_bdt.py**
- The trial-plot layout grows with the number of tuned parameters (before, the 8th parameter, `subsample`, was silently left out).
- Works when a parameter is removed from the grid.
- The start trial uses the nearest grid value (no crash if a value is off-grid).
- No crash if the first trial fails.

**plot_bdt.py**
- The Punzi scan, ROC and k-fold curves use cuts that are finer near 1 (down to 1 − 10⁻⁶), so a best cut above 0.999 can be found.
- No crash if there is no true signal in the box.

**signal_region.C**
- The standard headers are included, so it also compiles with ACLiC (`signal_region.C+`).
- The two fits no longer share a histogram name.
- The cut and the input file are recorded in the JSON.

## Notes

- **Tested:** the whole chain (`run_all.sh`, both versions, `signal_region.C` interpreted and compiled with `+`) on synthetic ntuples in the environment of way A, with ROOT 6.40. Way B could not be tested here (no CVMFS).
- **Signal definition:** the macro's default signal cut is `tau_sig_isSignal == 1 || tau_sig_mcErrors == 2048`, while the BDT scripts use mcErrors 0 or 2048. These are nearly the same; change the macro's 3rd argument if you want them identical.
- **Counts:** they are per candidate. The region table also gives the event-level true-signal efficiency.
