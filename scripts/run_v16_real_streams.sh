#!/usr/bin/env bash
# v0.16: drift and prequential experiments on real regression streams (files in data_cache/real_streams/).
set -e
cd "$(dirname "$0")/.."
DS=$(python -c "from ddprof import real_streams as R; print(' '.join(R.available()))")
[ -z "$DS" ] && { echo "no real streams found in data_cache/real_streams/"; exit 1; }
ALL=$(python -c "from ddprof import regression as RG; print(' '.join(RG.MAIN_LEARNERS))" 2>/dev/null || grep -oP '^ALL="\K[^"]+' scripts/run_v15.sh)
python scripts/run_regression.py --tier 1 --only drift stream --algos $ALL HTR HATR ARFR --datasets $DS
