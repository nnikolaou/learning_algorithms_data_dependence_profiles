"""Iteration-0.13 analyses: the unlearning-cost axis (UNL). For every learner and dataset, how far a model that
ignores a deletion request is from one retrained without the deleted point (test-prediction disagreement), for
uniformly chosen and for the most memorised training points; how many deletions are free; and how often the deleted
point is actually forgotten. Relates UNL to the other proxies, to sample efficiency (two routes) and to the dials.
Writes figures, tables and build/generated/macros_v13.tex."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from ddprof import config as C, profiles as P
from ddprof.algorithms import FAMILY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}
_DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety")
    name = "".join(_DIG.get(ch, ch) for ch in name if ch.isalnum())
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def unl_table(results):
    u = P._read(results / "tier1" / "unlearning_*.csv")
    if not len(u):
        return pd.DataFrame()
    g = u.groupby(["dataset", "algo", "kind"]).agg(disagree=("disagree", "mean"), free=("free", "mean"),
                                                   self_change=("self_change", "mean"), mem=("mem", "mean")).reset_index()
    w = g.pivot_table(index=["dataset", "algo"], columns="kind", values=["disagree", "free", "self_change", "mem"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["UNL"] = w.disagree_memorised                # headline: cost of deleting the most memorised points
    return w


R = P.load_all(); H = P.headline_table(R); Hd = H[H.scenario == "default"].copy()
algos = list(Hd.algo.unique())
DP = [a for a in algos if a.startswith("DP")]
NOISE = [a for a in algos if FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOISE]
W = unl_table(C.RESULTS)
if len(W):
    W.to_csv(C.RESULTS / "unlearning_summary.csv", index=False)
    M = Hd.merge(W[["dataset", "algo", "UNL", "disagree_random", "free_random", "free_memorised", "self_change_memorised",
                    "self_change_random", "mem_memorised"]], on=["dataset", "algo"])
    mac("UnlNDatasets", M.dataset.nunique(), "{}"); mac("UnlNLearners", M.algo.nunique(), "{}")
    # within-dataset ranks
    RK = M.copy()
    for c in ["SE", "STAB", "REP", "COMP", "CMI", "MIA", "MEM", "FRAG", "UNL"]:
        RK[c] = RK.groupby("dataset")[c].rank()
    for c in ["STAB", "REP", "COMP", "CMI", "MIA", "MEM", "FRAG"]:
        mac(f"UnlRho{c}", spearmanr(RK.UNL, RK[c])[0])

    def boot(df, a, b, B=400):
        rng = np.random.default_rng(0); dss = df.dataset.unique(); G = {d: df[df.dataset == d] for d in dss}
        bs = []
        for _ in range(B):
            X = pd.concat([G[d] for d in rng.choice(dss, len(dss))]); bs.append(spearmanr(X[a], X[b])[0])
        return spearmanr(df[a], df[b])[0], *np.nanpercentile(bs, [2.5, 97.5])
    rows = []
    for lab, keep in [("Ord", ORD), ("OrdDP", ORD + DP), ("All", algos)]:
        sub = M[M.algo.isin(keep)].copy()
        for c in ["SE", "UNL"]:
            sub[c] = sub.groupby("dataset")[c].rank()
        r, lo, hi = boot(sub, "SE", "UNL")
        rows.append(dict(set=lab, rho=r, lo=lo, hi=hi))
        mac(f"UnlSE{lab}", r); mac(f"UnlSE{lab}Lo", lo); mac(f"UnlSE{lab}Hi", hi)
    # compression and free deletions; memorisation and forgetting
    mac("UnlFreeComp", spearmanr(RK.COMP, M.groupby("dataset").free_random.rank(ascending=False))[0])
    sc = M.self_change_memorised; mac("UnlForgetMem", 100 * float(sc.median()), "{:.0f}")
    mac("UnlForgetRand", 100 * float(M.self_change_random.median()), "{:.0f}")
    mac("UnlMemOverRand", float((M.UNL / M.disagree_random.clip(lower=1e-3)).median()), "{:.1f}")
    # learners whose randomness is consumed example by example: deleting a point re-draws it for many examples
    PEX = ["DP-MLP(e=1)", "DP-MLP(e=8)", "Noisy-MLP", "RR-LR"]
    sd = M.groupby("algo")[["UNL", "seed_only_disagree"]].median()
    mac("UnlSeedRatio", float((sd.loc[PEX, "UNL"] / sd.loc[PEX, "seed_only_disagree"]).median()), "{:.2f}")
    mac("UnlDPLRSeedDis", 100 * float(sd.loc["DP-LR(e=1)", "seed_only_disagree"]), "{:.0f}")
    mac("UnlDPMLPone", 100 * float(sd.loc["DP-MLP(e=1)", "UNL"]), "{:.0f}"); mac("UnlRRLR", 100 * float(sd.loc["RR-LR", "UNL"]), "{:.0f}")
    mac("UnlCARTRand", 100 * float(M[M.algo == "CART"].disagree_random.median()), "{:.2f}")
    # per-learner table
    V = RK.groupby("algo")[["UNL"]].mean().rename(columns={"UNL": "rank"})
    T1 = M.groupby("algo")[["UNL", "disagree_random", "free_random", "self_change_memorised", "plateau"]].median().join(V)
    T1 = T1.sort_values("rank")
    T1.to_csv(C.RESULTS / "unlearning_by_learner.csv")
    with open(T / "tab_unlearning.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\\toprule\nLearner & UNL, memorised (\\%) & UNL, random (\\%) & free deletions (\\%) & forgotten (\\%) & mean rank\\\\\\midrule\n")
        for a, r in T1.iterrows():
            f.write(f"{a} & {100 * r.UNL:.2f} & {100 * r.disagree_random:.2f} & {100 * r.free_random:.0f} & {100 * r.self_change_memorised:.0f} & {r['rank']:.1f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    best = T1.index[0]; worst = T1.index[-1]
    mac("UnlBest", best); mac("UnlWorst", worst)
    for a, k in [("CART", "CART"), ("LR", "LR"), ("DP-LR(e=1)", "DPLR"), ("RF", "RF"), ("kNN", "kNN"), ("SVM", "SVM"), ("C-1NN", "CNN"), ("MLP", "MLP"), ("NB", "NB")]:
        if a in T1.index:
            mac(f"Unl{k}", 100 * T1.loc[a, "UNL"], "{:.2f}"); mac(f"Unl{k}Free", 100 * T1.loc[a, "free_random"], "{:.0f}")
    sp = M[M.dataset == "spambase"].set_index("algo")
    for a, k in [("CART", "CART"), ("LR", "LR"), ("DP-LR(e=1)", "DPLR")]:
        if a in sp.index:
            mac(f"ExUnl{k}", 100 * sp.loc[a, "UNL"], "{:.1f}"); mac(f"ExForget{k}", 100 * sp.loc[a, "self_change_memorised"], "{:.0f}")
    # figure: mean UNL rank vs mean SE rank per learner, coloured by group
    mr = RK.groupby("algo")[["SE", "UNL"]].mean()
    mr.assign(group=[("dp" if a in DP else "noise" if a in NOISE else "ordinary") for a in mr.index]).to_csv(C.RESULTS / "unl_rank_means.csv")
# dials
RD = P.load_all(results=C.ROOT / "results_dial")
WD = unl_table(C.ROOT / "results_dial")
if len(W) and len(WD):
    D = pd.read_csv(C.RESULTS / "dials.csv") if (C.RESULTS / "dials.csv").exists() else pd.DataFrame()
    ND = pd.read_csv(C.RESULTS / "noise_dial.csv") if (C.RESULTS / "noise_dial.csv").exists() else pd.DataFrame()
    def pos(a):
        if a.startswith("CART-d"):
            return "depth", (30.0 if a[6:] == "inf" else float(a[6:]))
        if a.startswith("DP-LR(e="):
            return "eps", float(a.split("e=")[1].rstrip(")"))
        if a.startswith("Noisy-MLP(s="):
            return "noise", float(a.split("s=")[1].rstrip(")"))
        return None, np.nan
    WD["dial"], WD["val"] = zip(*WD.algo.map(pos))
    WD = WD.dropna(subset=["dial"])
    N90 = pd.concat([D[["dataset", "algo", "N90"]] if len(D) else pd.DataFrame(), ND[["dataset", "algo", "N90"]] if len(ND) else pd.DataFrame()])
    WD = WD.merge(N90, on=["dataset", "algo"], how="left")
    dial_aggs = []
    for dial, sign, k in [("depth", -1, "Depth"), ("eps", -1, "Eps"), ("noise", 1, "Noise")]:     # towards less dependency
        g = WD[WD.dial == dial]
        rs = [spearmanr(sign * h.val, h.UNL)[0] for _, h in g.groupby("dataset") if h.UNL.nunique() > 1]
        mac(f"UnlDial{k}", float(np.nanmedian(rs)))
        rs = [spearmanr(sign * h.val, h.N90)[0] for _, h in g.groupby("dataset") if h.N90.nunique() > 1]
        mac(f"UnlDial{k}Nninety", float(np.nanmedian(rs)))
        agg = g.groupby("val")[["UNL", "N90"]].median().reset_index().sort_values("val")
        dial_aggs.append(agg.assign(dial=dial))
    pd.concat(dial_aggs).to_csv(C.RESULTS / "unl_dials_agg.csv", index=False)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_unlearning import plot as _plot_unl
    _plot_unl(pd.read_csv(C.RESULTS / "unl_rank_means.csv", index_col=0), pd.concat(dial_aggs), F / "fig_unlearning.pdf")

with open(C.ROOT / "build" / "generated" / "macros_v13.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v13.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
