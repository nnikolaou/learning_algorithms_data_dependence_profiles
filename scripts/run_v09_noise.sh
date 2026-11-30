#!/bin/sh
# step 2 of run_v09.sh on its own (run concurrently with the n-sweep during development)
cd "$(dirname "$0")/.."
PY=${PY:-python3}
D21="spambase phoneme magic twonorm ring churn banana wdbc longtail adult kr_vs_kp coil2000 clean2 elec airlines covtype hypothyroid dis tokyo1 mushroom Hill_Valley_without_noise"
NDIAL="Noisy-MLP(s=0) Noisy-MLP(s=1) Noisy-MLP(s=4) Noisy-MLP(s=16) Noisy-MLP(s=64) Noisy-MLP(s=256)"
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 1 --only lc stability replicability --lc-reps 3 --no-noise --algos $NDIAL --datasets $D21
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 2 --draws 64 --algos $NDIAL --datasets $D21
