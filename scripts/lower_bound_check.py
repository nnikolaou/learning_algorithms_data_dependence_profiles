"""v0.11: numerical check of Proposition 3 (dependency on 'singleton' examples). Every point has a label drawn
uniformly from K classes independently of its features, so every supersample pair is a singleton pair. For each
learner we compare measured memorisation and loss-based CMI (e-CMI) with the exact values implied by its training
accuracy a: mem = a - 1/K and e-CMI = psi_K(a); interpolation (a = 1) gives 1 - 1/K and (1 - 1/K) ln 2, and
eps-DP caps a at e^eps / K. Output: results/lower_bound_check.csv and generated/tab_lower_bound.tex."""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ddprof import config as C, tier2
from ddprof.algorithms import PublicScaler

ALGOS = ["CART-dinf", "ET", "RF", "kNN", "MLP", "GBT", "LR", "CART-d3", "DP-LR(e=1)", "DP-LR(e=8)", "DP-RF(e=1)", "DP-RF(e=8)", "RR-LR"]


def psi(a, K):
    """Exact per-pair e-CMI (nats) for a singleton pair whose points are fitted with probability a when in S."""
    q = 1 - 1 / K
    b = lambda p: np.array([1 - p, p])                       # Bernoulli(p) over loss in {0, 1}
    P0 = np.outer(b(1 - a), b(q)).ravel(); P1 = np.outer(b(q), b(1 - a)).ravel(); M = (P0 + P1) / 2
    kl = lambda P: float(np.sum(P[P > 0] * np.log(P[P > 0] / M[P > 0])))
    return 0.5 * kl(P0) + 0.5 * kl(P1)


def run(algo, K, seed=0, n=200, draws=64):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(3000, 10)); y = rng.integers(0, K, 3000)
    Xp, yp, Xt, yt = X[:2000], y[:2000], X[2000:], y[2000:]
    sc = PublicScaler().fit(Xp)
    res = tier2.run_supersample(algo, Xp, yp, Xt, yt, sc, n=n, K=draws, seed=seed)
    f = tier2.fcmi(res); m, _, _ = tier2.memorisation(res)
    a = float(np.mean(res["train_acc"]))
    return dict(algo=algo, classes=K, a=a, mem=m["mem_mean"], mem_pred=a - 1 / K, ecmi=f["ecmi_mean"], ecmi_pred=psi(a, K),
                fcmi=f["fcmi_mean"], test_acc=float(np.mean(res["test_acc"])))


if __name__ == "__main__":
    rows = Parallel(n_jobs=C.N_JOBS)(delayed(run)(a, K) for K in (2, 5) for a in ALGOS)
    D = pd.DataFrame(rows); D.to_csv(C.RESULTS / "lower_bound_check.csv", index=False)
    with open(C.TABLES / "tab_lower_bound.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrr}\\toprule\nLearner & classes & train acc.\\ $a$ & MEM & $a-1/K$ & e-CMI & $\\psi_K(a)$ & f-CMI\\\\\\midrule\n")
        for _, r in D.iterrows():
            f.write(f"{r.algo} & {r.classes} & {r.a:.3f} & {r.mem:.3f} & {r.mem_pred:.3f} & {r.ecmi:.3f} & {r.ecmi_pred:.3f} & {r.fcmi:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    mac = {"LBMemErr": f"{float((D.mem - D.mem_pred).abs().max()):.3f}",
           "LBEcmiErr": f"{float((D.ecmi - D.ecmi_pred).abs().max()):.3f}",
           "LBInterpTwo": f"{0.5 * np.log(2):.3f}", "LBInterpFive": f"{0.8 * np.log(2):.3f}"}
    json.dump(mac, open(C.RESULTS / "lower_bound_macros.json", "w"))
    print(D.round(3).to_string()); print(mac)
