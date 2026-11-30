#!/bin/sh
# Iteration-0.2 run chain (about 1.7 h on 2 cores), after `run_experiments.py --tier 1` (default scenario,
# all 14 learners incl. margin bounds). Each step upserts into results/.
# (In the original 0.2 run, AdaBoost / CNN-kNN tier 1 and `--only margin` were run as separate steps on top
#  of the 0.1 results; the outputs are identical.)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
TUNED="NB@tuned LDA@tuned LR@tuned kNN@tuned SVM@tuned CART@tuned RF@tuned ET@tuned GBT@tuned AdaBoost@tuned MLP@tuned"
UNTUNED="CNN-kNN@tuned DP-LR(e=1)@tuned DP-LR(e=8)@tuned"     # identical models, re-run under tuned settings
DS="spambase phoneme twonorm churn longtail"
$PY scripts/run_experiments.py --tier 1 --algos $TUNED $UNTUNED --datasets $DS --lc-reps 3        # tuned scenario
$PY scripts/run_experiments.py --tier 2 --algos $TUNED $UNTUNED --datasets $DS --draws 64
$PY scripts/run_experiments.py --tier 2                                                           # all learners, K=128, LiRA
$PY scripts/run_experiments.py --tier 2 --ns 50 100 400 --draws 64 --datasets spambase phoneme magic churn longtail
