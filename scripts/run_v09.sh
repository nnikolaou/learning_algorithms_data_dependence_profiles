#!/bin/sh
# Iteration-0.9 run chain, on top of the 0.8 results. Each step upserts.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
NSW="magic twonorm ring banana longtail adult coil2000 mushroom phoneme churn clean2 elec airlines covtype"
# 1. sample-size sweep of the tier-2 proxies (pooled anchor effect vs n): n0 in {500, 1000, 2000}, K = 32
DDPROF_RESULTS=results_nsweep $PY scripts/run_experiments.py --tier 2 --ns 500 1000 2000 --draws 32 --datasets $NSW
# 2. noise-scale dial for the non-private noisy MLP (unclipped gradient noise std s), binary datasets except mnist_oe
D21="spambase phoneme magic twonorm ring churn banana wdbc longtail adult kr_vs_kp coil2000 clean2 elec airlines covtype hypothyroid dis tokyo1 mushroom Hill_Valley_without_noise"
NDIAL="Noisy-MLP(s=0) Noisy-MLP(s=1) Noisy-MLP(s=4) Noisy-MLP(s=16) Noisy-MLP(s=64) Noisy-MLP(s=256)"
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 1 --only lc stability replicability --lc-reps 3 --no-noise --algos $NDIAL --datasets $D21
DDPROF_RESULTS=results_dial $PY scripts/run_experiments.py --tier 2 --draws 64 --algos $NDIAL --datasets $D21
# 3. multi-class tier 2 re-run (adds the loss-based e-CMI estimator)
MC="satimage optdigits waveform_40 segmentation"
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --datasets $MC
# 4. (v0.10) n0 = 200 at the sweep's K = 32, so that every point of the sweep uses the same number of draws
DDPROF_RESULTS=results_nsweep $PY scripts/run_experiments.py --tier 2 --ns 200 --draws 32 --datasets $NSW
