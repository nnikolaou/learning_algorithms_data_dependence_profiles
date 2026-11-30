#!/bin/sh
# Iteration-0.3 run chain (about 1.5 h on 2 cores), on top of the 0.2 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OLD="spambase phoneme magic twonorm ring churn banana wdbc longtail"
NEW="adult kr_vs_kp coil2000 clean2"
NEWALG="SGD-MLP DP-MLP(e=1) DP-MLP(e=8)"
OLDALG="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP DP-LR(e=1) DP-LR(e=8)"
$PY scripts/run_experiments.py --tier 1 --algos $NEWALG --datasets $OLD                 # new learners, all tier-1 measures
$PY scripts/run_experiments.py --tier 1 --only conditions --algos $OLDALG --datasets $OLD   # data conditions
$PY scripts/run_experiments.py --tier 1 --datasets $NEW                                  # new datasets, all learners
$PY scripts/run_experiments.py --tier 2 --algos $NEWALG --datasets $OLD
$PY scripts/run_experiments.py --tier 2 --datasets $NEW
$PY scripts/run_experiments.py --tier 2 --ss-seeds 1 2 3 --draws 64 --datasets spambase phoneme churn longtail
