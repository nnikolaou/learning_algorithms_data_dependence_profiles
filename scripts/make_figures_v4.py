"""Iteration-0.4 analyses: power-law learning-curve exponents, dataset-bootstrap confidence intervals
for the headline correlations, accuracy-loss robustness ranks (incl. temporal drift).
Writes figures, tables and build/generated/macros_v4.tex."""
import os, sys, json, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import spearmanr, kendalltau
from ddprof import config as C, profiles as P
from ddprof.algorithms import FAMILY

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
FAM_COL = {"generative": "#4C78A8", "linear": "#72B7B2", "instance": "#F58518", "kernel": "#E45756",
           "tree": "#9D755D", "bagging": "#54A24B", "boosting": "#B279A2", "neural": "#EECA3B",
           "private": "#7F7F7F", "noise": "#17BECF", "baseline": "#000000"}
F, T = C.FIGURES, C.TABLES
MAC = {}


def mac(name, val, fmt="{:.2f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
Rk = P.ranks(Hd)
V = P.rank_vectors(Rk)
algos = list(V.index)
lc = R["lc"]; lc = lc[(lc.scenario == "default") & (lc.noise == 0)]

# ================================================================== 1. power-law learning curves
def pl(n, a, alpha, c):
    return a * n ** (-alpha) + c


rows = []
for (ds, al), g in lc.groupby(["dataset", "algo"]):
    m = g.groupby("n").acc.mean()
    ns, err = m.index.to_numpy(float), 1 - m.to_numpy()
    nonmono = int(np.sum(np.diff(err) > 0.01))                     # error increases > 1 point
    try:
        p, _ = curve_fit(pl, ns, err, p0=(1.0, 0.5, max(err.min() - 0.01, 0)), bounds=([0, 0, 0], [50, 2, 1]), maxfev=20000)
        rmse = float(np.sqrt(np.mean((pl(ns, *p) - err) ** 2)))
        rows.append(dict(dataset=ds, algo=al, a=p[0], alpha=p[1], c=p[2], rmse=rmse, nonmono=nonmono, ok=True))
    except Exception:
        rows.append(dict(dataset=ds, algo=al, a=np.nan, alpha=np.nan, c=np.nan, rmse=np.nan, nonmono=nonmono, ok=False))
PLF = pd.DataFrame(rows); PLF.to_csv(C.RESULTS / "powerlaw_fits.csv", index=False)
PLF["alpha_rank"] = PLF.groupby("dataset").alpha.rank(ascending=False)       # 1 = fastest decay
J = PLF.merge(Rk, on=["dataset", "algo"])
corr_alpha = {c: spearmanr(J.alpha_rank, J[c], nan_policy="omit")[0] for c in ["SE", "SEb", "STAB", "REP", "COMP", "CMI", "MIA", "MEM", "ACC"]}
pd.Series(corr_alpha).to_csv(C.RESULTS / "alpha_correlations.csv")
for c, v in corr_alpha.items():
    mac(f"AlphaRho{c}", v)
mac("AlphaFitOK", 100 * PLF.ok.mean(), "{:.0f}"); mac("AlphaRMSEMed", 100 * PLF.rmse.median(), "{:.1f}")
mac("AlphaNonMono", 100 * (PLF.nonmono > 0).mean(), "{:.0f}")
mac("AlphaBoundary", 100 * ((PLF.alpha > 1.95) | (PLF.alpha < 0.02)).mean(), "{:.0f}")
A = PLF.groupby("algo").agg(alpha=("alpha", "median"), c=("c", "median"), rmse=("rmse", "median"),
                            nonmono=("nonmono", lambda x: (x > 0).mean())).loc[algos]
A.to_csv(C.RESULTS / "powerlaw_by_algo.csv")
mac("AlphaMaxAlgo", A.alpha.idxmax()); mac("AlphaMax", A.alpha.max()); mac("AlphaMinAlgo", A.alpha.idxmin()); mac("AlphaMin", A.alpha.min())
for al in ["NB", "LR", "LDA", "SVM", "RF", "ET", "GBT", "MLP", "kNN", "CART"]:
    if al in A.index:
        mac(f"Alpha{al}", A.loc[al, "alpha"])
with open(T / "tab_powerlaw.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nLearner & $\\alpha$ & $c$ (asympt.\\ error) & RMSE & non-monotone\\\\\\midrule\n")
    for al, r in A.sort_values("alpha", ascending=False).iterrows():
        f.write(f"{tex(al)} & {r.alpha:.2f} & {r.c:.3f} & {100*r.rmse:.1f} & {100*r.nonmono:.0f}\\%\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
for al in algos:
    g = PLF[PLF.algo == al]
    axs[0].scatter(np.full(len(g), algos.index(al)) + np.random.default_rng(0).uniform(-0.2, 0.2, len(g)), g.alpha, s=7,
                   color=FAM_COL[FAMILY[al]], alpha=0.8)
axs[0].set_xticks(range(len(algos))); axs[0].set_xticklabels(algos, rotation=70, ha="right", fontsize=6)
axs[0].set_ylabel(r"power-law exponent $\alpha$"); axs[0].set_title(r"Error $\approx a\,n^{-\alpha}+c$ (one point per dataset)")
cs = list(corr_alpha)
axs[1].barh(range(len(cs)), [corr_alpha[c] for c in cs], color="#4C78A8"); axs[1].set_yticks(range(len(cs))); axs[1].set_yticklabels(cs)
axs[1].axvline(0, color="k", lw=0.5); axs[1].set_xlabel(r"Spearman $\rho$ with rank of $\alpha$ (1 = fastest)")
axs[1].set_title("What fast-decaying learners share")
fig.tight_layout(); fig.savefig(F / "fig_powerlaw.pdf"); plt.close(fig)

# ================================================================== 2. dataset bootstrap for headline correlations
PAIRS = [("STAB", "REP"), ("STAB", "CMI"), ("CMI", "MEM"), ("CMI", "MIA"), ("REP", "MIA"), ("COMP", "CMI"),
         ("SE", "COMP"), ("SE", "STAB"), ("SE", "CMI"), ("SE", "MIA"), ("SEb", "ACC"), ("SEb", "MIA"), ("MIA", "ACC"),
         ("LBLN", "MEM"), ("FRAG", "MEM")]
rng = np.random.default_rng(0)
dss = Rk.dataset.unique()
obs = {p: spearmanr(Rk[p[0]], Rk[p[1]], nan_policy="omit")[0] for p in PAIRS}
boot = {p: [] for p in PAIRS}
groups = {d: Rk[Rk.dataset == d] for d in dss}
for _ in range(1000):
    B = pd.concat([groups[d] for d in rng.choice(dss, len(dss))])
    for p in PAIRS:
        boot[p].append(spearmanr(B[p[0]], B[p[1]], nan_policy="omit")[0])
BT = []
for p in PAIRS:
    b = np.array(boot[p]); lo, hi = np.nanpercentile(b, [2.5, 97.5])
    BT.append(dict(pair=f"{p[0]}--{p[1]}", rho=obs[p], lo=lo, hi=hi, same_sign=float(np.mean(np.sign(b) == np.sign(obs[p])))))
BT = pd.DataFrame(BT); BT.to_csv(C.RESULTS / "bootstrap_correlations.csv", index=False)
with open(T / "tab_bootstrap.tex", "w") as f:
    f.write("\\begin{tabular}{lrrr}\\toprule\nPair & $\\rho$ & 95\\% CI (datasets resampled) & same sign\\\\\\midrule\n")
    for _, r in BT.iterrows():
        f.write(f"{r.pair} & {r.rho:+.2f} & [{r.lo:+.2f}, {r.hi:+.2f}] & {100*r.same_sign:.0f}\\%\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
for _, r in BT.iterrows():
    k = r.pair.replace("--", "")
    mac(f"BS{k}", r.rho); mac(f"BS{k}Lo", r.lo); mac(f"BS{k}Hi", r.hi); mac(f"BS{k}Sign", 100 * r.same_sign, "{:.0f}")
excl0 = BT[(BT.lo > 0) | (BT.hi < 0)]
mac("BSNexcl", len(excl0), "{}"); mac("BSNpairs", len(BT), "{}")

# ================================================================== 3. accuracy-loss robustness incl. temporal drift
E = pd.read_csv(C.RESULTS / "condition_esl.csv")
E["drop"] = E.acc_clean - E.acc
Dd = E.groupby(["dataset", "algo", "cond"])["drop"].mean().reset_index()
dr = P._read(C.RESULTS / "tier1" / "drift_*.csv")
if len(dr):
    dr = dr[dr.dataset.isin(["elec", "airlines", "covtype"])]   # the three real streams of v0.4-0.9; all twelve streams are analysed in make_figures_v10.py
dr = dr[~dr.algo.str.contains("@")] if len(dr) else dr
if len(dr) and "mode" in dr:                     # v0.5 adds a 'recent window' mode; v0.4 analyses use random past samples
    dr = dr[dr["mode"].fillna("random") == "random"]
if len(dr):
    dr["drop"] = dr.acc_iid - dr.acc_future
    DR = dr.groupby(["dataset", "algo"])["drop"].mean().reset_index().assign(cond="drift")
    Dd = pd.concat([Dd, DR], ignore_index=True)
Dd.to_csv(C.RESULTS / "condition_drops_all.csv", index=False)
Dw = Dd.pivot_table(index=["dataset", "algo"], columns="cond", values="drop").reset_index()
cond_all = [c for c in ["label_noise", "imbalance", "irrelevant", "missing", "selection", "drift"] if c in Dw]
RD = Dw[["dataset", "algo"]].copy()
for c in cond_all:
    RD[c] = Dw.groupby("dataset")[c].rank(method="average")
VD = RD.groupby("algo")[cond_all].mean().loc[[a for a in algos if a in RD.algo.unique()]]
VD.to_csv(C.RESULTS / "condition_rank_vectors_drop.csv")
VC = pd.read_csv(C.RESULTS / "condition_rank_vectors.csv", index_col=0)
taus = {c: kendalltau(VC.loc[VD.index, c], VD[c])[0] for c in cond_all if c in VC}
for c, v in taus.items():
    mac(f"TauESLDrop{c.replace('_', '')}", v)
mac("TauESLDropMin", min(taus.values())); mac("TauESLDropMax", max(taus.values()))
if "drift" in VD:
    dd = dr.groupby(["algo", "n"])["drop"].median().unstack()
    dd.to_csv(C.RESULTS / "drift_drop_by_algo.csv")
    acc_f = dr.groupby("algo").acc_future.median(); acc_i = dr.groupby("algo").acc_iid.median()
    T_ = pd.DataFrame({"drop128": dd[128], "drop1024": dd[1024], "acc_iid": acc_i, "acc_future": acc_f}).loc[VD.index]
    T_ = T_.sort_values("drop1024")
    with open(T / "tab_drift.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrr}\\toprule\nLearner & drop ($n{=}128$) & drop ($n{=}1024$) & acc.\\ i.i.d. & acc.\\ future\\\\\\midrule\n")
        for al, r in T_.iterrows():
            f.write(f"{tex(al)} & {100*r.drop128:+.1f} & {100*r.drop1024:+.1f} & {r.acc_iid:.3f} & {r.acc_future:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    mac("DriftMed", 100 * float(dr["drop"].median()), "{:.1f}")
    for ds_, g in dr.groupby("dataset"):
        mac(f"DriftMed{ds_}", 100 * float(g["drop"].median()), "{:.1f}")
    mac("DriftBest", T_.index[0]); mac("DriftWorst", T_.index[-1])
    mac("DriftBestDrop", 100 * T_.drop1024.iloc[0], "{:+.1f}"); mac("DriftWorstDrop", 100 * T_.drop1024.iloc[-1], "{:+.1f}")
    grow = (dd[1024] > dd[128]).mean(); mac("DriftGrowsWithN", 100 * float(grow), "{:.0f}")
    # drift vs other conditions and dependency axes (cells of the two drift datasets)
    Jd = RD.dropna(subset=["drift"]).merge(Rk, on=["dataset", "algo"])
    for c in ["selection", "label_noise", "MEM", "CMI", "STAB", "ACC", "COMP"]:
        if c in Jd:
            mac(f"DriftRho{c.replace('_', '')}", spearmanr(Jd.drift, Jd[c], nan_policy="omit")[0])
    mac("DriftNcells", len(Jd), "{}")
# composite robustness on accuracy-loss scale vs dependency (all conditions except drift for coverage)
c5 = [c for c in cond_all if c != "drift"]
J3 = RD[["dataset", "algo"]].assign(CR=RD[c5].mean(axis=1)).merge(Rk, on=["dataset", "algo"])
for c in ["STAB", "CMI", "MEM", "MIA", "SE", "ACC"]:
    mac(f"DropCompRho{c}", spearmanr(J3.CR, J3[c], nan_policy="omit")[0])
VD["mean5"] = VD[c5].mean(axis=1)
mac("DropBest", VD.mean5.idxmin()); mac("DropWorst", VD.mean5.idxmax())
mac("DropBestNonPriv", VD[~VD.index.str.startswith("DP")].mean5.idxmin())

fig, ax = plt.subplots(figsize=(5.6, 4.0))
Z = VD.sort_values("mean5")[cond_all + ["mean5"]]
im = ax.imshow(Z.to_numpy(), cmap="RdYlBu_r", vmin=1, vmax=len(Z), aspect="auto")
labs = {"label_noise": "Label noise", "imbalance": "Imbalance", "irrelevant": "Irrelevant", "missing": "Missing",
        "selection": "Selection", "drift": "Drift\n(2 ds)", "mean5": "Mean\n(excl. drift)"}
ax.set_xticks(range(Z.shape[1])); ax.set_xticklabels([labs[c] for c in Z.columns], fontsize=6.5)
ax.set_yticks(range(len(Z))); ax.set_yticklabels(Z.index, fontsize=6.5)
for i in range(Z.shape[0]):
    for j in range(Z.shape[1]):
        v = Z.iat[i, j]
        if v == v:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.6)
plt.colorbar(im, ax=ax, fraction=0.04, label="mean rank of accuracy loss (1 = most robust)")
ax.set_title("Robustness on the accuracy-loss scale (incl. real temporal drift)")
fig.tight_layout(); fig.savefig(F / "fig_robust_drop.pdf"); plt.close(fig)

with open(T / "macros_v4.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v4.json", "w"), indent=1)
print(len(MAC), "v4 macros"); print(json.dumps(MAC, indent=0))
