"""Iteration-0.3 analyses: data-condition robustness profiles, tier-2 reliability across supersamples,
private neural learners. Writes figures, tables and build/generated/macros_v3.tex."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import kendalltau, spearmanr
from ddprof import config as C, profiles as P
from ddprof.algorithms import FAMILY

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
lc = R["lc"]; lc = lc[lc.scenario == "default"]
cond = P._read(C.RESULTS / "tier1" / "conditions_*.csv")
cond = cond[~cond.algo.str.contains("@")]

# ================================================================== 1. condition robustness (ESL)
COND_LAB = {"label_noise": "Label noise", "imbalance": "Imbalance", "irrelevant": "Irrelevant feat.",
            "missing": "Missing values", "selection": "Selection bias"}


def esl_rows():
    rows = []
    for (ds, al), g in lc.groupby(["dataset", "algo"]):
        clean = g[g.noise == 0].groupby("n").acc.mean()
        ns, a = clean.index.to_numpy(float), clean.to_numpy()
        noisy = g[g.noise > 0].groupby("n").acc.mean()
        cg = cond[(cond.dataset == ds) & (cond.algo == al)].groupby(["cond", "n"]).acc.mean()
        sizes = sorted(set(cg.index.get_level_values(1))) if len(cg) else []
        entries = [("label_noise", n, noisy.loc[n]) for n in sizes if n in noisy.index]
        entries += [(c, n, v) for (c, n), v in cg.items()]
        for c, n, acc in entries:
            n_clean = P._loginterp_n(ns, a, acc)
            n_clean = ns[-1] if np.isnan(n_clean) else n_clean
            rows.append(dict(dataset=ds, algo=al, cond=c, n=n, acc=acc, acc_clean=clean.loc[n] if n in clean.index else np.nan,
                             esl=float(np.clip(1 - n_clean / n, 0, 1))))
    return pd.DataFrame(rows)


E = esl_rows()
E.to_csv(C.RESULTS / "condition_esl.csv", index=False)
Em = E.groupby(["dataset", "algo", "cond"]).agg(esl=("esl", "mean"), drop=("acc", "mean"), clean=("acc_clean", "mean")).reset_index()
Em["drop"] = Em.clean - Em["drop"]
W = Em.pivot_table(index=["dataset", "algo"], columns="cond", values="esl").reset_index()
conds = [c for c in COND_LAB if c in W]
RkC = W[["dataset", "algo"]].copy()
for c in conds:
    RkC[c] = W.groupby("dataset")[c].rank(method="average")
VC = RkC.groupby("algo")[conds].mean()
VC["mean"] = VC[conds].mean(axis=1)
VC = VC.loc[[a for a in algos if a in VC.index]].sort_values("mean")
VC.to_csv(C.RESULTS / "condition_rank_vectors.csv")
Mc = len(VC)

fig, axs = plt.subplots(2, 1, figsize=(6.4, 7.4), gridspec_kw=dict(height_ratios=[1.6, 1]))
ax = axs[0]
Z = VC[conds + ["mean"]]
im = ax.imshow(Z.to_numpy(), cmap="RdYlBu_r", vmin=1, vmax=Mc, aspect="auto")
ax.set_xticks(range(Z.shape[1])); ax.set_xticklabels([COND_LAB[c] for c in conds] + ["Mean"], rotation=35, ha="right")
ax.set_yticks(range(Mc)); ax.set_yticklabels(Z.index, fontsize=6.5)
for i in range(Mc):
    for j in range(Z.shape[1]):
        ax.text(j, i, f"{Z.iat[i, j]:.1f}", ha="center", va="center", fontsize=5.6)
ax.set_title("Robustness to data conditions\n(mean rank of effective sample loss; 1 = most robust)")
# agreement: condition ranks vs dependency ranks (cell level)
J = RkC.merge(Rk, on=["dataset", "algo"])
dep = ["SE", "STAB", "REP", "COMP", "CMI", "MIA", "MEM", "FRAG", "ACC"]
Cc = pd.DataFrame(index=conds, columns=conds + dep, dtype=float)
for a in conds:
    for b in conds + dep:
        sub = J[[a, b]].dropna() if a != b else None
        Cc.loc[a, b] = 1.0 if a == b else spearmanr(sub[a], sub[b])[0]
Cc.to_csv(C.RESULTS / "condition_correlations.csv")
ax = axs[1]
im2 = ax.imshow(Cc.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_yticks(range(len(conds))); ax.set_yticklabels([COND_LAB[c] for c in conds])
ax.set_xticks(range(Cc.shape[1])); ax.set_xticklabels([COND_LAB.get(c, c) for c in Cc.columns], rotation=40, ha="right", fontsize=6.5)
for i in range(Cc.shape[0]):
    for j in range(Cc.shape[1]):
        ax.text(j, i, f"{Cc.iat[i, j]:.2f}", ha="center", va="center", fontsize=6)
ax.axvline(len(conds) - 0.5, color="k", lw=0.8)
ax.set_title("Spearman ρ of within-dataset ranks:\nconditions vs. conditions and dependency axes")
fig.tight_layout(); fig.savefig(F / "fig_conditions.pdf"); plt.close(fig)

with open(T / "tab_condition_ranks.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * (len(conds) + 1) + "}\\toprule\nAlgorithm & " + " & ".join(COND_LAB[c] for c in conds) + " & Mean\\\\\\midrule\n")
    for al, r in VC.iterrows():
        cells = [("\\textbf{%.1f}" % r[c]) if np.isclose(r[c], VC[c].min()) else ("%.1f" % r[c]) for c in conds + ["mean"]]
        f.write(tex(al) + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
D = Em.groupby(["algo", "cond"])["drop"].median().unstack().loc[VC.index]
D.to_csv(C.RESULTS / "condition_acc_drop.csv")
with open(T / "tab_condition_drops.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * len(conds) + "}\\toprule\nAlgorithm & " + " & ".join(COND_LAB[c] for c in conds) + "\\\\\\midrule\n")
    for al, r in D.iterrows():
        f.write(tex(al) + " & " + " & ".join(f"{100 * r[c]:+.1f}" for c in conds) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

pairs = [(a, b) for a, b in itertools.combinations(conds, 2)]
cc = [Cc.loc[a, b] for a, b in pairs]
mac("CondRhoMin", min(cc)); mac("CondRhoMax", max(cc)); mac("CondRhoMed", float(np.median(cc)))
mac("CondRhoMinPair", f"{COND_LAB[pairs[int(np.argmin(cc))][0]]}--{COND_LAB[pairs[int(np.argmin(cc))][1]]}")
mac("CondRhoMaxPair", f"{COND_LAB[pairs[int(np.argmax(cc))][0]]}--{COND_LAB[pairs[int(np.argmax(cc))][1]]}")
mac("CondBest", VC.index[0]); mac("CondSecond", VC.index[1]); mac("CondWorst", VC.index[-1])
mac("CondBestNonPriv", [a for a in VC.index if not a.startswith("DP")][0])
for c in conds:
    mac(f"CondBest{c.replace('_', '')}", VC[c].idxmin())
    mac(f"CondRhoMEM{c.replace('_', '')}", Cc.loc[c, "MEM"]); mac(f"CondRhoSTAB{c.replace('_', '')}", Cc.loc[c, "STAB"])
    mac(f"CondRhoACC{c.replace('_', '')}", Cc.loc[c, "ACC"])
    mac(f"CondDrop{c.replace('_', '')}", 100 * float(Em[Em.cond == c]["drop"].median()), "{:.1f}")
meanrank = RkC[conds].mean(axis=1); J2 = RkC[["dataset", "algo"]].assign(CR=meanrank).merge(Rk, on=["dataset", "algo"])
for d in ["STAB", "REP", "CMI", "MEM", "MIA", "SE", "ACC"]:
    mac(f"CompRho{d}", spearmanr(J2.CR, J2[d], nan_policy="omit")[0])
mac("NCellsCond", len(W), "{}")

# ================================================================== 2. reliability across supersamples
MS = P._read(C.RESULTS / "tier2_multi" / "summary_*.csv")
if len(MS):
    main = R["ss"]; main = main[(main.scenario == "default") & main.dataset.isin(MS.dataset.unique())].assign(ss_seed=0)
    ALL = pd.concat([MS, main[MS.columns.intersection(main.columns)]], ignore_index=True)
    ALL = ALL[~ALL.algo.str.contains("@")]
    meas = {"fcmi_mean": "f-CMI", "lira_adv": "LiRA adv.", "mem_mean": "Memorisation", "gen_gap": "Gen. gap", "fcmi_bound": "f-CMI bound"}
    rel = []
    for m, lab in meas.items():
        taus, icc = [], []
        for ds, g in ALL.groupby("dataset"):
            Pv = g.pivot_table(index="algo", columns="ss_seed", values=m)
            for a, b in itertools.combinations(Pv.columns, 2):
                pr = Pv[[a, b]].dropna()       # learners added after the extra supersamples were drawn are absent there
                taus.append(kendalltau(pr[a], pr[b])[0])
            within = Pv.var(axis=1, ddof=1).mean(); between = Pv.mean(axis=1).var(ddof=1)
            icc.append(between / (between + within))
        rel.append(dict(measure=lab, tau_median=np.median(taus), tau_min=np.min(taus), icc_median=np.median(icc)))
    REL = pd.DataFrame(rel); REL.to_csv(C.RESULTS / "tier2_reliability.csv", index=False)
    with open(T / "tab_reliability.tex", "w") as f:
        f.write("\\begin{tabular}{lrrr}\\toprule\nMeasure & median $\\tau$ & min $\\tau$ & median ICC\\\\\\midrule\n")
        for _, r in REL.iterrows():
            f.write(f"{r.measure} & {r.tau_median:.2f} & {r.tau_min:.2f} & {r.icc_median:.2f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    for _, r in REL.iterrows():
        k = r.measure.replace(" ", "").replace(".", "").replace("-", "")
        mac(f"Rel{k}Tau", r.tau_median); mac(f"Rel{k}ICC", r.icc_median); mac(f"Rel{k}TauMin", r.tau_min)
    mac("RelNSS", ALL.ss_seed.nunique(), "{}"); mac("RelNDS", ALL.dataset.nunique(), "{}")
    # does the f-CMI bound stay valid / non-vacuous across supersamples?
    mac("RelBoundNonvac", 100 * float((ALL.fcmi_bound < 0.5).mean()), "{:.0f}")
    mac("RelBoundCovers", 100 * float((ALL.fcmi_bound >= ALL.gen_gap).mean()), "{:.0f}")

# ================================================================== 3. private neural learners
neur = ["MLP", "SGD-MLP", "DP-MLP(e=8)", "DP-MLP(e=1)", "LR", "DP-LR(e=8)", "DP-LR(e=1)"]
neur = [a for a in neur if a in V.index]
if "DP-MLP(e=1)" in V.index:
    T2 = Hd.dropna(subset=["lira_eps_lb"])
    pv = T2.groupby("algo").agg(eps_lb_max=("lira_eps_lb", "max"), lira_auc=("lira_auc", "median"), acc=("plateau", "median"),
                                acc_small=("acc_small", "median"), fcmi=("fcmi_mean", "median"), mem=("mem_mean", "median"),
                                n90=("N90", "median")).loc[neur]
    pv.to_csv(C.RESULTS / "private_neural.csv")
    with open(T / "tab_private.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrr}\\toprule\nLearner & nominal $\\varepsilon$ & max $\\hat\\varepsilon_{lb}$ & LiRA AUC & f-CMI & mem & N@90 & acc.\\\\\\midrule\n")
        for al, r in pv.iterrows():
            e = al.split("e=")[1].rstrip(")") if "e=" in al else "$\\infty$"
            f.write(f"{tex(al)} & {e} & {r.eps_lb_max:.2f} & {r.lira_auc:.3f} & {r.fcmi:.3f} & {r.mem:.3f} & {r.n90:.0f} & {r.acc:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    mac("DPMLPoneEps", pv.loc["DP-MLP(e=1)", "eps_lb_max"]); mac("DPMLPeightEps", pv.loc["DP-MLP(e=8)", "eps_lb_max"])
    mac("SGDMLPEps", pv.loc["SGD-MLP", "eps_lb_max"]); mac("MLPEps", pv.loc["MLP", "eps_lb_max"])
    for a, k in [("DP-MLP(e=1)", "DPMLPone"), ("DP-MLP(e=8)", "DPMLPeight"), ("SGD-MLP", "SGDMLP"), ("MLP", "MLP"),
                 ("DP-LR(e=1)", "DPLRone"), ("DP-LR(e=8)", "DPLReight"), ("LR", "LR")]:
        mac(f"{k}Acc", 100 * pv.loc[a, "acc"], "{:.1f}"); mac(f"{k}Auc", pv.loc[a, "lira_auc"], "{:.3f}")
        mac(f"{k}Overall", V.loc[a, "overall"], "{:.1f}"); mac(f"{k}SE", V.loc[a, "SE"], "{:.1f}")
    # radar overlay of the neural family
    cols = [c for c in P.MEASURES if c in V]
    M = len(V); S = (M - V[cols]) / (M - 1)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=(3.6, 3.6))
    sty = {"MLP": ("#EECA3B", "-"), "SGD-MLP": ("#B8860B", "--"), "DP-MLP(e=8)": ("#7F7F7F", "-."), "DP-MLP(e=1)": ("#333333", ":")}
    for al, (c_, ls) in sty.items():
        v = S.loc[al].to_numpy(); ax.plot(ang + ang[:1], np.r_[v, v[0]], color=c_, ls=ls, lw=1.5, label=al)
    ax.set_ylim(0, 1); ax.set_yticklabels([]); ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=6.5)
    ax.legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    ax.set_title("Neural learners: effect of clipping and privacy noise", fontsize=8)
    fig.savefig(F / "fig_private_neural.pdf"); plt.close(fig)

with open(T / "macros_v3.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v3.json", "w"), indent=1)
print(len(MAC), "v3 macros"); print(json.dumps(MAC, indent=0))
