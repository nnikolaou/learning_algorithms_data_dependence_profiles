#!/bin/sh
# Iteration-0.14 run chain (about 2 h on 2 cores): width dial (with and without weight decay) and dropout dial for a
# one-hidden-layer MLP, on eight binary datasets; all proxies incl. unlearning cost; dropout noise-to-signal ratios.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D8="spambase phoneme magic twonorm ring churn banana adult"
NN="MLP-h2 MLP-h8 MLP-h32 MLP-h128 MLP-h512 MLP-h2-wd MLP-h8-wd MLP-h32-wd MLP-h128-wd MLP-h512-wd MLP-p0 MLP-p0.1 MLP-p0.25 MLP-p0.5 MLP-p0.75"
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 2 --draws 32 --algos $NN --datasets $D8
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 1 --only lc stability replicability unlearning --lc-reps 2 --no-noise --algos $NN --datasets $D8
$PY scripts/measure_nsr.py --algos MLP-p0 MLP-p0.1 MLP-p0.25 MLP-p0.5 MLP-p0.75 --datasets $D8 --out nsr_dropout.csv
