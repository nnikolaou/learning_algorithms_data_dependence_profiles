#!/bin/sh
# Iteration-0.6 run chain (about 1 h on 2 cores), on top of the 0.5 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
TUNABLE="NB LDA LR kNN SVM CART RF ET GBT AdaBoost MLP SGD-MLP"
A=""; for a in $TUNABLE; do A="$A $a $a@tuned $a@rsn8 $a@rs0.3"; done
DDPROF_RESULTS=results_rs $PY scripts/run_experiments.py --tier 1 --only stability replicability rerun \
    --algos $A --datasets spambase churn                                          # dependency of tuned learners
ALL="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP DP-LR(e=1) DP-LR(e=8) SGD-MLP DP-MLP(e=1) DP-MLP(e=8) HT HAT ARF"
$PY scripts/run_experiments.py --tier 1 --only stream --algos $ALL --datasets elec airlines covtype   # prequential
MC="SGD-MLP DP-MLP(e=1) DP-MLP(e=8)"
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 1 --algos $MC --datasets satimage optdigits waveform_40 segmentation
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --algos $MC --datasets satimage optdigits waveform_40 segmentation
