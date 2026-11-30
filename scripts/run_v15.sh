#!/bin/sh
# Iteration-0.15 run chain: the whole study for regression (results_reg*/). About 5-6 h on 2 cores.
cd "$(dirname "$0")/.."
PY=${PY:-python3}
R="$PY scripts/run_regression.py"
ALL="OLS Ridge BayesRidge kNN SVR CART RF ET GBT AdaBoost MLP SGD-MLP DP-SSP(e=1) DP-SSP(e=8) DP-MLP(e=1) DP-MLP(e=8) DP-RF(e=1) DP-RF(e=8) LapLabel-Ridge Noisy-MLP"
D8="197_cpu_act 201_pol 215_2dplanes 218_house_8L 225_puma8NH 227_cpu_small 537_houses 564_fried"
D6="197_cpu_act 215_2dplanes 225_puma8NH 227_cpu_small 537_houses 564_fried"
# 1-2. main study: tier 2 (K = 64) then all tier-1 measures incl. data conditions and unlearning cost
$R --tier 2 --draws 64
$R --tier 1 --only lc stability replicability compression conditions unlearning
# 3. capacity / privacy / noise dials
DIAL="CART-d1 CART-d2 CART-d3 CART-d4 CART-d6 CART-d8 CART-d12 CART-dinf DP-SSP(e=0.25) DP-SSP(e=0.5) DP-SSP(e=1) DP-SSP(e=2) DP-SSP(e=4) DP-SSP(e=8) DP-SSP(e=16) DP-SSP(e=64) DP-SSP(e=1e9) Noisy-MLP(s=0) Noisy-MLP(s=1) Noisy-MLP(s=4) Noisy-MLP(s=16) Noisy-MLP(s=64) Noisy-MLP(s=256)"
DDPROF_RESULTS_REG=results_reg_dial $R --tier 2 --draws 32 --algos $DIAL --datasets $D8
DDPROF_RESULTS_REG=results_reg_dial $R --tier 1 --only lc stability replicability unlearning --lc-reps 2 --no-noise --algos $DIAL --datasets $D8
# 4. neural dials (width with/without weight decay, dropout)
NN="MLP-h2 MLP-h8 MLP-h32 MLP-h128 MLP-h512 MLP-h2-wd MLP-h8-wd MLP-h32-wd MLP-h128-wd MLP-h512-wd MLP-p0 MLP-p0.1 MLP-p0.25 MLP-p0.5 MLP-p0.75"
DDPROF_RESULTS_REG=results_reg_dial $R --tier 2 --draws 32 --algos $NN --datasets $D6
DDPROF_RESULTS_REG=results_reg_dial $R --tier 1 --only lc stability replicability unlearning --lc-reps 2 --no-noise --algos $NN --datasets $D6
# 5. sample-size sweep (same K at every size)
$R --tier 2 --ns 200 500 1000 2000 --draws 32 --algos $ALL --datasets $D8
# 6. tuning
TB="Ridge kNN SVR CART RF GBT AdaBoost MLP"
TA=""; for a in $TB; do TA="$TA $a $a@tuned $a@rsn8"; done
TT=""; for a in $TB; do TT="$TT $a $a@tuned"; done
DDPROF_RESULTS_REG=results_reg_tune $R --tier 1 --only stability replicability --algos $TA --datasets $D6
DDPROF_RESULTS_REG=results_reg_tune $R --tier 1 --only lc --lc-grid 128 1024 --lc-reps 3 --no-noise --algos $TA --datasets $D6
DDPROF_RESULTS_REG=results_reg_tune $R --tier 2 --draws 32 --algos $TT --datasets 197_cpu_act 225_puma8NH 537_houses 564_fried
# 7. drift and streams
$R --tier 1 --only drift stream --algos $ALL HTR HATR ARFR --datasets 537_houses~pc1 564_fried~pc1 225_puma8NH~pc1 197_cpu_act~pc1 friedman_abrupt friedman_gradual
# 8. independent supersamples
$R --tier 2 --ss-seeds 1 2 --draws 64 --algos $ALL --datasets 197_cpu_act 225_puma8NH 537_houses 564_fried
# 9. tier-1 replication at n0 = 1000
DDPROF_RESULTS_REG=results_reg_n1000 DDPROF_N0=1000 DDPROF_STAB_PROBES=20 $R --tier 1 --only stability replicability compression --algos $ALL --datasets 215_2dplanes 564_fried 537_houses
echo V15DONE
# 10. (fix) width-512 regression MLPs with a width-scaled learning rate
DDPROF_RESULTS_REG=results_reg_dial $R --tier 2 --draws 32 --algos MLP-h512 MLP-h512-wd --datasets $D6
DDPROF_RESULTS_REG=results_reg_dial $R --tier 1 --only lc stability replicability unlearning --lc-reps 2 --no-noise --algos MLP-h512 MLP-h512-wd --datasets $D6
