"""v0.15: regression counterpart of the singleton check. Targets are N(0, 1) and independent of the features, so every
example is a 'singleton'. A learner that leaves out example j cannot do better on it than predicting its mean, so the
expected (capped) squared error out of sample is at least E[min(y^2, 4)] ~= 0.95; an interpolating learner has zero
error in sample, so its memorisation is at least that. Output: results/lower_bound_check_reg.csv, tab_lower_bound_reg.tex."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ddprof import config as C, regression as RG
from ddprof.algorithms import PublicScaler

ALGOS = ["CART", "ET", "RF", "kNN", "MLP", "GBT", "Ridge", "CART-d3", "SVR", "DP-SSP(e=1)", "DP-SSP(e=8)", "DP-RF(e=1)", "LapLabel-Ridge"]


def run(a, seed=0):
    rng = np.random.default_rng(seed); X = rng.normal(size=(3000, 10)); y = rng.normal(size=3000)
    Xp, yp, Xt, yt = X[:2000], y[:2000], X[2000:], y[2000:]; sc = PublicScaler().fit(Xp)
    res = RG.run_supersample(a, Xp, yp, Xt, yt, sc, n=200, K=64, seed=seed)
    s, _, mem = RG.summarise(res)
    L = np.minimum((res["preds"] - res["ys"][None, :]) ** 2, RG.CAP)
    U = res["U"]; K, n = U.shape; member = np.zeros(L.shape, bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    return dict(algo=a, train_loss=float(L[member].mean()), out_loss=float(L[~member].mean()), mem=s["mem_mean"], ecmi=s["ecmi_mean"])


floor = float(np.mean(np.minimum(np.random.default_rng(1).normal(size=10 ** 6) ** 2, RG.CAP)))
D = pd.DataFrame(Parallel(n_jobs=C.N_JOBS)(delayed(run)(a) for a in ALGOS)); D["floor"] = floor
D.to_csv(C.RESULTS / "lower_bound_check_reg.csv", index=False)
with open(C.TABLES / "tab_lower_bound_reg.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nLearner & in-sample loss & out-of-sample loss & MEM & e-CMI\\\\\\midrule\n")
    for _, r in D.iterrows():
        f.write(f"{r.algo} & {r.train_loss:.3f} & {r.out_loss:.3f} & {r.mem:.3f} & {r.ecmi:.3f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
interp = D[D.train_loss < 0.05]
json.dump({"RgLBFloor": f"{floor:.2f}", "RgLBOutMin": f"{D.out_loss.min():.2f}",
           "RgLBInterpMemMin": f"{interp.mem.min():.2f}" if len(interp) else "nan", "RgLBNInterp": f"{len(interp)}"},
          open(C.RESULTS / "lower_bound_reg_macros.json", "w"))
print(D.round(3).to_string())
