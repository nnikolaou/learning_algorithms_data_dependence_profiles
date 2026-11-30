#!/bin/sh
# Iteration-0.8 run chain (about 2 h on 2 cores), on top of the 0.7 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
OLD="spambase phoneme magic twonorm ring churn banana wdbc longtail adult kr_vs_kp coil2000 clean2 elec airlines covtype"
NEW="hypothyroid dis tokyo1 mushroom Hill_Valley_without_noise mnist_oe"
NEWALG="DP-RF(e=1) DP-RF(e=8) RR-LR Noisy-MLP"
MC="satimage optdigits waveform_40 segmentation"
$PY scripts/run_experiments.py --tier 1 --algos $NEWALG --datasets $OLD                  # new learners, all tier-1 measures
$PY scripts/run_experiments.py --tier 2 --algos $NEWALG --datasets $OLD
$PY scripts/run_experiments.py --tier 1 --datasets $NEW                                   # new datasets, all 21 learners
$PY scripts/run_experiments.py --tier 2 --datasets $NEW
$PY scripts/run_experiments.py --tier 1 --only stream --algos $NEWALG --datasets elec airlines covtype
ALLS="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP DP-LR(e=1) DP-LR(e=8) SGD-MLP DP-MLP(e=1) DP-MLP(e=8) $NEWALG HT HAT ARF"
$PY scripts/run_experiments.py --tier 1 --only drift stream --algos $ALLS --datasets sea_a agr_a   # synthetic drift streams
DIAL="CART-d1 CART-d2 CART-d3 CART-d4 CART-d6 CART-d8 CART-d12 CART-dinf DP-LR(e=0.25) DP-LR(e=0.5) DP-LR(e=1) DP-LR(e=2) DP-LR(e=4) DP-LR(e=8) DP-LR(e=16) DP-LR(e=64) DP-LR(e=1e9)"
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 1 --only lc stability replicability --lc-reps 3 --no-noise --algos $DIAL --datasets $OLD $NEW
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 2 --draws 64 --algos $DIAL --datasets $OLD $NEW
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 1 --algos $NEWALG --datasets $MC
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --algos $NEWALG --datasets $MC
DDPROF_RESULTS=results_n1000 DDPROF_N0=1000 DDPROF_STAB_PROBES=20 $PY scripts/run_experiments.py --tier 1 --only stability replicability compression --datasets spambase magic ring
DDPROF_RESULTS=results_n1000 DDPROF_N0=1000 $PY scripts/run_experiments.py --tier 2 --draws 48 --datasets spambase magic ring
