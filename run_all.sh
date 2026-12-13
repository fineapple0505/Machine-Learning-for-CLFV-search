#!/bin/bash
# Run the whole chain for one mode: signal region -> fold files -> tuning -> training -> report.
#
# Usage:  ./run_all.sh <xgboost|fastbdt> <mode> <skimmed signal file> [input folder]
#   e.g.  ./run_all.sh xgboost eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root
#         ./run_all.sh fastbdt eKK /scratch2/tau_lhh/eKK_skim/tau_eKK_skimntuple.root /scratch2/tau_lhh/eKK_hIDprecuts
#   skimmed signal file: for signal_region.C (skim without preselection cuts)
#   input folder:        BDT input ntuples (skim with preselection); default: input_dir in bdt_config.py
#   TUNE=0 ./run_all.sh ...   skips the tuning (uses best_params.json if it exists, else the defaults)
#
# Everything is written into <xgboost|fastbdt>/bdt_<mode>/ (logs too) and <xgboost|fastbdt>/signal_region_<mode>.json.
set -euo pipefail

if [ $# -lt 3 ]; then
    sed -n '2,12p' "$0"
    exit 1
fi
version=$1
mode=$2
skim=$3
input=${4:+--input-dir $4}

cd "$(dirname "$0")/$version"
mkdir -p "bdt_$mode"

echo "=== 0. signal region (signal_region.C) ==="
root -l -b -q "signal_region.C(\"$skim\")" 2>&1 | tee "bdt_$mode/signal_region_log.txt"
test -f "signal_region_$mode.json" || { echo "signal_region_$mode.json was not written"; exit 1; }

echo "=== 1. fold files ==="
python3 prepare_bdt_files.py "$mode" $input 2>&1 | tee "bdt_$mode/prepare_log.txt"

if [ "${TUNE:-1}" != 0 ]; then
    echo "=== 1b. tuning ==="
    python3 optimise_bdt.py "$mode" 2>&1 | tee "bdt_$mode/optimise_log.txt"
fi

echo "=== 2. training ==="
python3 train_bdt.py "$mode" 2>&1 | tee "bdt_$mode/train_log.txt"

echo "=== 3. report ==="
python3 plot_bdt.py "$mode" 2>&1 | tee "bdt_$mode/plot_log.txt"

echo "Done: $version/bdt_$mode/plots/bdt_report_$mode.pdf"
