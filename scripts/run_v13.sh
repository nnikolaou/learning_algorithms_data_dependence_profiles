#!/bin/sh
# Iteration-0.13 run chain: unlearning-cost axis for all learners (main study) and for the three dials.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D22="spambase phoneme magic twonorm ring churn banana wdbc longtail adult kr_vs_kp coil2000 clean2 elec airlines covtype hypothyroid dis tokyo1 mushroom Hill_Valley_without_noise mnist_oe"
D21="spambase phoneme magic twonorm ring churn banana wdbc longtail adult kr_vs_kp coil2000 clean2 elec airlines covtype hypothyroid dis tokyo1 mushroom Hill_Valley_without_noise"
ALL="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP DP-LR(e=1) DP-LR(e=8) SGD-MLP DP-MLP(e=1) DP-MLP(e=8) DP-RF(e=1) DP-RF(e=8) RR-LR Noisy-MLP"
$PY scripts/run_experiments.py --tier 1 --only unlearning --algos $ALL --datasets $D22
DIAL="CART-d1 CART-d2 CART-d3 CART-d4 CART-d6 CART-d8 CART-d12 CART-dinf DP-LR(e=0.25) DP-LR(e=0.5) DP-LR(e=1) DP-LR(e=2) DP-LR(e=4) DP-LR(e=8) DP-LR(e=16) DP-LR(e=64) DP-LR(e=1e9) Noisy-MLP(s=0) Noisy-MLP(s=1) Noisy-MLP(s=4) Noisy-MLP(s=16) Noisy-MLP(s=64) Noisy-MLP(s=256)"
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 1 --only unlearning --algos $DIAL --datasets $D21
