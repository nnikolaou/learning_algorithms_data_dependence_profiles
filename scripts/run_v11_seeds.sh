#!/usr/bin/env bash
# v1.1: robustness to the master seed (new train/test splits). Two extra master seeds on a subset of datasets;
# results in results_seed<k>/ (classification) and results_reg_seed<k>/ (regression). Analysis: scripts/seed_robustness.py
cd "$(dirname "$0")/.."
PY=${PY:-python3}
CLS="spambase phoneme magic twonorm churn adult kr_vs_kp longtail"
REG="197_cpu_act 201_pol 218_house_8L 225_puma8NH 227_cpu_small 537_houses 564_fried longtail_reg"
for k in ${SEEDS:-1 2}; do
  export DDPROF_SEED=$((20261103 + k)) DDPROF_RESULTS=results_seed$k DDPROF_RESULTS_REG=results_reg_seed$k
  for ds in ${CLS_SET:-$CLS}; do
    $PY scripts/run_experiments.py --tier 1 --only lc stability replicability compression --datasets $ds
    $PY scripts/run_experiments.py --tier 2 --datasets $ds
  done
  for ds in ${REG_SET:-$REG}; do
    $PY scripts/run_regression.py --tier 1 --only lc stability replicability compression --datasets $ds
    $PY scripts/run_regression.py --tier 2 --draws 64 --datasets $ds
  done
done
