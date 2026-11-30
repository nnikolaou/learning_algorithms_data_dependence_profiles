#!/bin/sh
# Iteration-0.10 run chain (about 5 h on 2 cores), on top of the 0.9 results. Each step upserts.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
# 1. noise-to-signal ratios (now also DP-LR output perturbation)
$PY scripts/measure_nsr.py
# 2. drift: seven new streams (weather; gradual SEA/AGRAWAL; four PC1-ordered covariate-shift streams), all learners;
#    prequential comparison with three retraining windows on all twelve streams
ALL="NB LDA LR kNN CNN-kNN SVM CART RF ET GBT AdaBoost MLP DP-LR(e=1) DP-LR(e=8) SGD-MLP DP-MLP(e=1) DP-MLP(e=8) DP-RF(e=1) DP-RF(e=8) RR-LR Noisy-MLP HT HAT ARF"
NEWS="weather sea_g agr_g magic~pc1 adult~pc1 phoneme~pc1 spambase~pc1"
$PY scripts/run_experiments.py --tier 1 --only drift stream --algos $ALL --datasets $NEWS
$PY scripts/run_experiments.py --tier 1 --only stream --algos $ALL --datasets elec airlines covtype sea_a agr_a
# 3. tuning: dependency of tuned learners and tuning gains on six more datasets (results_tune10/)
TUNABLE="NB LDA LR kNN SVM CART RF ET GBT AdaBoost MLP SGD-MLP"
T6="phoneme twonorm magic adult banana kr_vs_kp"
A=""; for a in $TUNABLE; do A="$A $a $a@tuned $a@rsn8 $a@rs0.3"; done
DDPROF_RESULTS=results_tune10 $PY scripts/run_experiments.py --tier 1 --only stability replicability rerun --algos $A --datasets $T6
L=""; for a in $TUNABLE; do L="$L $a@tuned $a@rs0.3 $a@rs3"; done
DDPROF_RESULTS=results_tune10 $PY scripts/run_experiments.py --tier 1 --only lc --lc-grid 128 1024 --no-noise --lc-reps 3 --algos $L --datasets $T6
# 4. information-type dependency of tuned learners (tier 2, K = 32)
T2="LR kNN SVM CART RF GBT MLP LR@tuned kNN@tuned SVM@tuned CART@tuned RF@tuned GBT@tuned MLP@tuned"
DDPROF_RESULTS=results_tune10 $PY scripts/run_experiments.py --tier 2 --draws 32 --algos $T2 --datasets spambase churn phoneme twonorm
# 5. (v0.11) tier 2 of tuned learners on four more datasets (eight in total)
DDPROF_RESULTS=results_tune10 $PY scripts/run_experiments.py --tier 2 --draws 32 --algos $T2 --datasets magic adult banana kr_vs_kp
