#!/bin/sh
# Iteration-0.4 run chain (about 30 min on 2 cores), on top of the 0.3 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
NEWDS="elec airlines"
NEWALG="SGD-MLP DP-MLP(e=1) DP-MLP(e=8)"
DS5="spambase phoneme twonorm churn longtail"
$PY scripts/run_experiments.py --tier 1 --datasets $NEWDS                       # all learners, incl. conditions + drift
$PY scripts/run_experiments.py --tier 2 --datasets $NEWDS
$PY scripts/run_experiments.py --tier 1 --algos "SGD-MLP@tuned" "DP-MLP(e=1)@tuned" "DP-MLP(e=8)@tuned" --datasets $DS5 \
    --lc-reps 3 --only lc stability replicability compression margin
$PY scripts/run_experiments.py --tier 2 --algos "SGD-MLP@tuned" "DP-MLP(e=1)@tuned" "DP-MLP(e=8)@tuned" --datasets $DS5 --draws 64
$PY scripts/run_experiments.py --tier 2 --ns 50 100 400 --draws 64 --algos $NEWALG --datasets spambase phoneme magic churn longtail
