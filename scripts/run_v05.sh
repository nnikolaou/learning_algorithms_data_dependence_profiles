#!/bin/sh
# Iteration-0.5 run chain (about 45 min on 2 cores), on top of the 0.4 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
DS5="spambase phoneme twonorm churn longtail"
TUNABLE="NB LDA LR kNN SVM CART RF ET GBT AdaBoost MLP SGD-MLP"
NONDP="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP"     # binary-only SGD/DP MLPs and DP-LR excluded
$PY scripts/run_experiments.py --tier 1 --datasets covtype                     # 16th dataset (time-ordered)
$PY scripts/run_experiments.py --tier 2 --datasets covtype
$PY scripts/run_experiments.py --tier 1 --only drift --datasets elec airlines    # drift with random + recent windows
RS=""; for a in $TUNABLE; do RS="$RS $a@rs0.3 $a@rs3"; done
DDPROF_RESULTS=results_rs $PY scripts/run_experiments.py --tier 1 --only lc --lc-grid 128 1024 --no-noise --lc-reps 3 \
    --algos $RS --datasets $DS5                                                 # budgeted random search
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 1 --algos $NONDP --datasets satimage optdigits waveform_40 segmentation
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --algos $NONDP --datasets satimage optdigits waveform_40 segmentation
