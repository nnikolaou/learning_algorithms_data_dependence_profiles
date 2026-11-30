"""v0.9: noise-to-signal ratio (E||gradient noise|| / E||summed gradient||) of every SGD-trained MLP learner,
at training size N0 on each binary dataset (3 seeds). Output: results_dial/nsr.csv (N0 = 200) or nsr_n<N0>.csv;
v0.11 also records the predicted sample-size inflation of each noise mechanism."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from ddprof import config as C, data
from ddprof.algorithms import make, PublicScaler

ALGOS = ["SGD-MLP", "DP-MLP(e=1)", "DP-MLP(e=8)", "Noisy-MLP"] + [f"Noisy-MLP(s={s})" for s in (0, 1, 4, 16, 64, 256)] \
    + [f"DP-LR(e={e})" for e in ("0.25", "0.5", "1", "2", "4", "8", "16", "64")] + ["RR-LR"]          # v0.10: output perturbation ||b||/||w||
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--algos", nargs="*"); ap.add_argument("--datasets", nargs="*"); ap.add_argument("--out")
args = ap.parse_args()
if args.algos:
    ALGOS = args.algos
rows = []
for ds in (args.datasets or [d for d in C.TIER1_DATASETS if d != "mnist_oe"]):
    X, y = data.load(ds); Xp, yp, Xt, yt = data.split(X, y); sc = PublicScaler().fit(Xp)
    for seed in range(3):
        idx = data.sample(yp, C.N0, np.random.default_rng(seed))
        for a in ALGOS:
            m = make(a, seed=seed, public_scaler=sc).fit(Xp[idx], yp[idx])
            rows.append(dict(dataset=ds, algo=a, seed=seed, nsr=getattr(m, "noise_to_signal_", np.nan),
                             pred_inflation=getattr(m, "pred_inflation_", np.nan),
                             pred_inflation_risk=getattr(m, "pred_inflation_risk_", np.nan), acc=float((m.predict(Xt) == yt).mean())))
    print(ds, flush=True)
out = C.ROOT / "results_dial"; out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / (args.out or ("nsr.csv" if C.N0 == 200 else f"nsr_n{C.N0}.csv")), index=False)   # v0.11: n0 = 1024 for inflation
