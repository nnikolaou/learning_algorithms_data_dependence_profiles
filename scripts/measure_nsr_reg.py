"""v0.15: noise-to-signal ratios and predicted sample-size inflation of the regression noise mechanisms
(DP-SSP output of sufficient-statistics perturbation, gradient noise, dropout, Laplace label noise), at n0 = 200 and
1024, 3 seeds, on the dial datasets. Output: results_reg_dial/nsr_reg.csv."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ddprof import config as C, regression as RG
from ddprof.algorithms import PublicScaler

ALGOS = ([f"DP-SSP(e={e})" for e in ("0.25", "0.5", "1", "2", "4", "8", "16", "64", "1e9")] + [f"Noisy-MLP(s={s})" for s in (0, 1, 4, 16, 64, 256)]
         + ["SGD-MLP", "DP-MLP(e=1)", "DP-MLP(e=8)", "Noisy-MLP", "LapLabel-Ridge"] + [f"MLP-p{p}" for p in ("0", "0.1", "0.25", "0.5", "0.75")])
DS = ["197_cpu_act", "201_pol", "215_2dplanes", "218_house_8L", "225_puma8NH", "227_cpu_small", "537_houses", "564_fried"]


def job(ds):
    Xp, yp, Xt, yt = RG.load(ds); sc = PublicScaler().fit(Xp); rows = []
    for n0 in (200, 1024):
        for seed in range(3):
            idx = RG.sample(len(yp), n0, np.random.default_rng([seed, n0]))
            for a in ALGOS:
                m, _, _ = RG.fit(a, Xp[idx], yp[idx], seed, sc)
                rows.append(dict(dataset=ds, algo=a, n0=n0, seed=seed, nsr=getattr(m, "noise_to_signal_", np.nan),
                                 pred_inflation=getattr(m, "pred_inflation_", np.nan), r2=RG.r2(yt, RG.pred(m, Xt))))
    return rows


rows = [r for rr in Parallel(n_jobs=C.N_JOBS)(delayed(job)(d) for d in DS) for r in rr]
out = C.ROOT / "results_reg_dial"; out.mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(out / "nsr_reg.csv", index=False)
print("done", len(rows))
