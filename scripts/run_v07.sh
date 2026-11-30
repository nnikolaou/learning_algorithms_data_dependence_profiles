#!/bin/sh
# Iteration-0.7 runs (about 5 min): multi-class one-vs-rest DP-LR for the 4-anchor multi-class test.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
MC="satimage optdigits waveform_40 segmentation"
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 1 --algos "DP-LR(e=1)" "DP-LR(e=8)" --datasets $MC
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --algos "DP-LR(e=1)" "DP-LR(e=8)" --datasets $MC
# v0.7: multi-class f-CMI now permutation-corrected -> recompute all multi-class tier-2 results
DDPROF_RESULTS=results_mc $PY scripts/run_experiments.py --tier 2 --datasets $MC
