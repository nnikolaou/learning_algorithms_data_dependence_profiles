"""Central configuration for an iteration. Edit here; every script reads from this file."""
import os
from pathlib import Path

QUICK = os.environ.get("DDPROF_QUICK") == "1"   # smoke-test mode: tiny settings

ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = ROOT / "data_cache"
RESULTS = ROOT / os.environ.get("DDPROF_RESULTS", "results")    # v0.5: override for side studies
RAW = RESULTS / "raw"
FIGURES = ROOT / "figures"
TABLES = ROOT / "build" / "generated"

ITERATION = "0.5"
SEED = int(os.environ.get("DDPROF_SEED", "20261103"))   # master seed: fixed data splits; v1.1 varies it
N_JOBS = 2                      # CPU workers (sandbox has 2 cores)

# ---------------- datasets ----------------
TIER1_DATASETS = ["spambase", "phoneme", "magic", "twonorm", "ring", "churn", "banana", "wdbc", "longtail",
                  "adult", "kr_vs_kp", "coil2000", "clean2",          # added in v0.3
                  "elec", "airlines",                                  # added in v0.4 (time-ordered)
                  "covtype",                                           # added in v0.5 (time-ordered, lodgepole vs rest)
                  "hypothyroid", "dis", "tokyo1", "mushroom", "Hill_Valley_without_noise", "mnist_oe"]   # v0.8
# v0.5 multi-class replication (results in results_mc/, learners without the binary-only DP models)
MULTICLASS_DATASETS = ["satimage", "optdigits", "waveform_40", "segmentation"]
# v0.5 budgeted random-search tuning (results in results_rs/)
RS_BUDGETS = [0.3, 3.0]          # CPU seconds per training run, CV included
RS_GRID = [128, 1024]
TIER2_DATASETS = TIER1_DATASETS     # tier 2 is cheap enough at n=200 to run everywhere
TEST_MAX = 1000                  # fixed held-out test set size (or 30% for small datasets)
POOL_MAX = 6000                  # training pool cap (keeps CPU cost bounded)

# ---------------- algorithms ----------------
ALGORITHMS = ["NB", "LDA", "LR", "kNN", "C-1NN", "SVM", "CART", "RF", "ET", "GBT", "AdaBoost", "MLP",
              "DP-LR(e=1)", "DP-LR(e=8)", "SGD-MLP", "DP-MLP(e=1)", "DP-MLP(e=8)",   # SGD/DP-MLP added in v0.3
              "DP-RF(e=1)", "DP-RF(e=8)", "RR-LR", "Noisy-MLP"]                  # v0.8: more private / noise learners
# tuned scenario: learners with a grid get an '@tuned' variant (3-fold CV inside each training sample);
# DP-LR and C-1NN are untuned, so their default results are reused for the tuned profile.
TUNED_ALGORITHMS = [a + "@tuned" for a in ["NB", "LDA", "LR", "kNN", "SVM", "CART", "RF", "ET", "GBT", "AdaBoost", "MLP",
                                            "SGD-MLP"]]
UNTUNED = ["C-1NN", "DP-LR(e=1)", "DP-LR(e=8)", "DP-MLP(e=1)", "DP-MLP(e=8)"]
TUNED_DATASETS = ["spambase", "phoneme", "twonorm", "churn", "longtail"]
TUNED_LC_REPS = 3
TUNED_SS_DRAWS = 64
# v0.3 data-condition scenarios (effective sample loss at two training sizes)
CONDITIONS = ["imbalance", "irrelevant", "missing", "selection"]   # + label noise from the learning curves
COND_SIZES = [128, "n_eval"]       # n_eval = second-largest learning-curve size (as for label noise)
COND_REPS = 3
IMBALANCE_MINORITY = 0.10          # minority-class fraction of the training sample
MISSING_RATE = 0.20                # MCAR fraction of entries (train and test), mean-imputed
SELECTION_STRENGTH = 2.0           # selection-bias: P(select) = sigmoid(-strength * z_PC1)
# v0.4 temporal drift (time-ordered datasets only): train on the past window, test i.i.d. vs future
DRIFT_PAST, DRIFT_FUTURE = 0.6, 0.2   # first 60% = past, last 20% = future (20% gap in between)
DRIFT_SIZES = [128, 1024]
DRIFT_REPS = 3
# v0.3 tier-2 reliability: extra independent supersamples
MULTI_SS_SEEDS = [1, 2, 3]
MULTI_SS_DATASETS = ["spambase", "phoneme", "churn", "longtail"]
MULTI_SS_DRAWS = 64
# f-CMI / bound scaling with n (supersample sizes; n = N0 comes from the main tier-2 run)
SCALING_NS = [50, 100, 400]
SCALING_DATASETS = ["spambase", "phoneme", "magic", "churn", "longtail"]
SCALING_DRAWS = 64

# ---------------- tier 1 ----------------
LC_GRID = [16, 32, 64, 128, 256, 512, 1024, 2048]
LC_REPS = 5
LABEL_NOISE = 0.2               # symmetric label-noise rate for the robustness curve
N0 = int(os.environ.get("DDPROF_N0", 200))                        # training size for stability / replicability / compression / tier-2
STAB_PROBES = int(os.environ.get("DDPROF_STAB_PROBES", 30))                # replace-one probes (split over STAB_BASES base samples)
STAB_BASES = 2
REP_SAMPLES = 10                 # independent samples for replicability
COMP_TARGET = 0.99               # agreement with full model required by the compression search
N_AT = 0.90                      # N@90

# ---------------- tier 2 ----------------
SS_DRAWS = 128                   # supersample selection draws (K)
TIER2_FRESH_SEEDS = True         # v0.2: fresh algorithm randomness per draw (False reproduces v0.1's fixed seed)
AMIP_FRACS = [0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
AMIP_DELTA = 0.03                # absolute test-accuracy drop that counts as "conclusion changed"
AMIP_RANDOM_REPS = 3

if QUICK:
    LC_GRID, LC_REPS, STAB_PROBES, REP_SAMPLES, SS_DRAWS, AMIP_RANDOM_REPS = [16, 64, 256], 2, 4, 3, 8, 1
    N0 = 100
    RESULTS = ROOT / "results_quick"; RAW = RESULTS / "raw"
    FIGURES = ROOT / "figures_quick"; TABLES = ROOT / "generated_quick"
