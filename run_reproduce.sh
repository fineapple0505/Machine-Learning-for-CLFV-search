#!/bin/bash
# Rerun the last part of the chain for one mode: tuning -> training -> report.
# Needs the outputs of the first steps (signal_region.C and prepare_bdt_files.py):
#   <xgboost|fastbdt>/signal_region_<mode>.json  and  <xgboost|fastbdt>/bdt_<mode>/bdt_fold0.root ... bdt_fold4.root
#
# Usage:  ./run_reproduce.sh <xgboost|fastbdt> <mode> [plot_bdt.py options]
#   e.g.  ./run_reproduce.sh xgboost eKK
#         ./run_reproduce.sh fastbdt eKK --working-point ellipse3
#   TUNE=0 ./run_reproduce.sh ...   skips the tuning (uses best_params.json if it exists, else the defaults)
#
# Everything is written into <xgboost|fastbdt>/bdt_<mode>/ (logs too).
set -euo pipefail

if [ $# -lt 2 ]; then
    sed -n '2,11p' "$0"
    exit 1
fi
version=$1
mode=$2
shift 2                                   # the rest goes to plot_bdt.py

cd "$(dirname "$0")/$version"
for f in "signal_region_$mode.json" "bdt_$mode/bdt_fold0.root"; do
    if [ ! -f "$f" ]; then
        echo "missing $version/$f: run signal_region.C and prepare_bdt_files.py first (or run_all.sh)"
        exit 1
    fi
done

if [ "${TUNE:-1}" != 0 ]; then
    echo "=== 1. tuning ==="
    python3 optimise_bdt.py "$mode" 2>&1 | tee "bdt_$mode/optimise_log.txt"
fi

echo "=== 2. training ==="
python3 train_bdt.py "$mode" 2>&1 | tee "bdt_$mode/train_log.txt"

echo "=== 3. report ==="
python3 plot_bdt.py "$mode" "$@" 2>&1 | tee "bdt_$mode/plot_log.txt"

echo "Done: report in $version/bdt_$mode/plots*/bdt_report_$mode.pdf"