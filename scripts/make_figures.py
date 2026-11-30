"""Build profiles, figures, LaTeX tables and result macros for the manuscript."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from ddprof import config as C, profiles as P, data
from ddprof.algorithms import FAMILY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
FAM_COL = {"generative": "#4C78A8", "linear": "#72B7B2", "instance": "#F58518", "kernel": "#E45756",
           "tree": "#9D755D", "bagging": "#54A24B", "boosting": "#B279A2", "neural": "#EECA3B",
           "private": "#7F7F7F", "noise": "#17BECF", "baseline": "#000000"}
F, T = C.FIGURES, C.TABLES
F.mkdir(parents=True, exist_ok=True); T.mkdir(parents=True, exist_ok=True)
MAC = {}


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def mac(name, val, fmt="{:.2f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


R = P.load_all()
H_all = P.headline_table(R)
H_all.to_csv(C.RESULTS / "headline_table_all.csv", index=False)
H = H_all[H_all.scenario == "default"].copy()          # this script: default scenario on all datasets
H.to_csv(C.RESULTS / "headline_table.csv", index=False)
Rk = P.ranks(H)
Rk.to_csv(C.RESULTS / "ranks.csv", index=False)
V = P.rank_vectors(Rk); V.to_csv(C.RESULTS / "rank_vectors.csv")
# bootstrap over datasets for the overall rank (95% percentile CI)
_rng = np.random.default_rng(0); _ds = Rk.dataset.unique(); _boot = []
for _ in range(2000):
    pick = _rng.choice(_ds, len(_ds))
    _boot.append(P.rank_vectors(pd.concat([Rk[Rk.dataset == d] for d in pick]))["overall"])
_boot = pd.concat(_boot, axis=1)
V["overall_lo"], V["overall_hi"] = _boot.quantile(0.025, axis=1), _boot.quantile(0.975, axis=1)
V.to_csv(C.RESULTS / "rank_vectors.csv")
S = P.radar_scores(V)
cols = list(S.columns)
algos = list(V.index)
M = len(algos)

# ------------------------------------------------------------------ Fig 1: radar small multiples
ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
nc = 4; nr = int(np.ceil(M / nc))
fig, axs = plt.subplots(nr, nc, subplot_kw=dict(polar=True), figsize=(7.2, 1.95 * nr))
med = S.median(axis=0).to_numpy()
for ax, al in zip(axs.ravel(), algos):
    v = S.loc[al].to_numpy()
    col = FAM_COL[FAMILY[al]]
    ax.fill(ang + ang[:1], np.r_[med, med[0]], color="#BBBBBB", alpha=0.25, lw=0)
    ax.plot(ang + ang[:1], np.r_[v, v[0]], color=col, lw=1.4)
    ax.fill(ang + ang[:1], np.r_[v, v[0]], color=col, alpha=0.30)
    ax.set_ylim(0, 1); ax.set_yticks([0.5, 1]); ax.set_yticklabels([])
    ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=5.6)
    ax.tick_params(pad=-2)
    ax.set_title(f"{al}  (overall rank {V.loc[al, 'overall']:.1f})", fontsize=7, pad=7)
for ax in axs.ravel()[M:]:
    ax.axis("off")
fig.suptitle("Data-dependency profiles (outer = less data-dependent; grey = median learner)", fontsize=8.5, y=1.0)
fig.tight_layout(); fig.savefig(F / "fig_radar.pdf"); fig.savefig(F / "fig_radar.png", dpi=200); plt.close(fig)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_radar_main import plot as _plot_radar_main
_plot_radar_main(V, F / "fig_radar_main.pdf")   # compact six-learner version for the main paper

# ------------------------------------------------------------------ Fig 2: rank-vector heatmap
fig, ax = plt.subplots(figsize=(6.4, 3.6))
Z = V[cols + ["overall", "ACC"]]
im = ax.imshow(Z.to_numpy(), cmap="RdYlBu_r", vmin=1, vmax=M, aspect="auto")
ax.set_xticks(range(Z.shape[1])); ax.set_xticklabels(cols + ["Overall", "Accuracy\n(plateau)"], fontsize=6.5)
ax.set_yticks(range(M)); ax.set_yticklabels(algos)
for i in range(M):
    for j in range(Z.shape[1]):
        ax.text(j, i, f"{Z.iat[i, j]:.1f}", ha="center", va="center", fontsize=6)
ax.axvline(len(cols) - 0.5, color="k", lw=0.8)
ax.axvline(4.5, color="k", lw=0.4, ls=":")
plt.colorbar(im, ax=ax, fraction=0.03, label="mean within-dataset rank (1 = least dependent / most accurate)")
ax.set_title("Rank vectors (tier-1 measures: left of dotted line; tier-2: right)")
fig.tight_layout(); fig.savefig(F / "fig_rank_heatmap.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: learning curves
lc = R["lc"]; dss = sorted(lc.dataset.unique())
nc = 3; nr = int(np.ceil(len(dss) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(7.2, 2.0 * nr), sharex=False)
for ax, ds in zip(axs.ravel(), dss):
    g = lc[(lc.dataset == ds) & (lc.noise == 0)].groupby(["algo", "n"]).acc.mean().reset_index()
    for al in algos:
        gg = g[g.algo == al]
        ax.plot(gg.n, gg.acc, color=FAM_COL[FAMILY[al]], lw=1, marker="o", ms=1.8,
                ls="--" if al in ("ET", "DP-LR(e=8)", "LDA") else "-", label=al)
    ax.axhline(R["maj"][R["maj"].dataset == ds].acc.mean(), color="k", lw=0.6, ls=":")
    ax.set_xscale("log", base=2); ax.set_title(ds); ax.set_xlabel("n"); ax.set_ylabel("test accuracy")
for ax in axs.ravel()[len(dss):]:
    ax.axis("off")
h, l = axs.ravel()[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(F / "fig_learning_curves.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig 4: RQ1 proxy agreement
def corr_matrix(Rk, cols):
    Cm = pd.DataFrame(np.nan, index=cols, columns=cols); Nm = Cm.copy()
    for a in cols:
        for b in cols:
            if a == b:
                Cm.loc[a, b] = 1.0; continue
            sub = Rk[[a, b]].dropna()
            if len(sub) > 5:
                Cm.loc[a, b] = spearmanr(sub[a], sub[b])[0]; Nm.loc[a, b] = len(sub)
    return Cm, Nm


Cm, Nm = corr_matrix(Rk, cols + ["SEb", "ACC"])
Cm.to_csv(C.RESULTS / "proxy_spearman.csv")
fig, ax = plt.subplots(figsize=(4.4, 3.8))
im = ax.imshow(Cm.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1)
lab = cols + ["SE (vs best)", "Accuracy"]
ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, ha="right")
ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
for i in range(len(lab)):
    for j in range(len(lab)):
        v = Cm.iat[i, j]
        if v == v:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8, color="w" if abs(v) > 0.6 else "k")
plt.colorbar(im, ax=ax, fraction=0.046, label="Spearman ρ of within-dataset ranks")
ax.set_title("RQ1: agreement between data-dependency proxies")
fig.tight_layout(); fig.savefig(F / "fig_rq1_corr.pdf"); plt.close(fig)

# eigen-structure (how many latent dimensions?)
sub = Rk[cols].dropna()
ev = np.sort(np.linalg.eigvalsh(np.corrcoef(sub.to_numpy().T)))[::-1] if len(sub) > len(cols) else np.array([np.nan])
mac("EigOne", ev[0]); mac("EigTwo", ev[1] if len(ev) > 1 else np.nan)
mac("EigVarOne", 100 * ev[0] / ev.sum(), "{:.0f}"); mac("EigVarTwo", 100 * ev[:2].sum() / ev.sum(), "{:.0f}")
mac("NCellsAll", len(sub), "{}")

# ------------------------------------------------------------------ Fig 5: RQ2 theory relations
T2 = H.dropna(subset=["fcmi_mean"]).copy()
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
ax = axs[0]
T2["klogn"] = T2.k * np.log(C.N0) / C.N0
for al in algos:
    g = T2[T2.algo == al]
    ax.scatter(g.klogn, g.fcmi_mean, s=12, color=FAM_COL[FAMILY[al]], label=al, edgecolor="k", lw=0.2)
ax.set_xlabel("compression  k* ln n / n"); ax.set_ylabel("f-CMI per example (nats)")
rho_c = spearmanr(T2.klogn, T2.fcmi_mean)[0]; mac("RhoCompCMI", rho_c)
ax.set_title(f"Compression vs. f-CMI (ρ={rho_c:.2f})")
ax = axs[1]
for al in algos:
    g = T2[T2.algo == al]
    ax.scatter(g.lira_auc, g.lira_eps_lb, s=12, color=FAM_COL[FAMILY[al]], edgecolor="k", lw=0.2)
for e in (1, 8):
    ax.axhline(e, color="#7F7F7F", lw=0.6, ls=":"); ax.text(ax.get_xlim()[0] if False else 0.5, e, f" nominal ε={e}", fontsize=5.5, va="bottom")
ax.set_xlabel("LiRA membership-inference AUC"); ax.set_ylabel("audited ε lower bound (LiRA)")
ax.set_title("Privacy audit")
ax = axs[2]
for al in algos:
    g = T2[T2.algo == al]
    ax.scatter(g.disagree_shared, g.lira_adv, s=12, color=FAM_COL[FAMILY[al]], edgecolor="k", lw=0.2)
rho_r = spearmanr(T2.disagree_shared, T2.lira_adv)[0]; mac("RhoRepMIA", rho_r)
ax.set_xlabel("replicability: disagreement (shared seed)"); ax.set_ylabel("LiRA advantage (AUC − 0.5)")
ax.set_title(f"Replicability vs. privacy (ρ={rho_r:.2f})")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.12))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(F / "fig_rq2_theory.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig 6: RQ4 bound tightness
B = T2.groupby("algo")[["gen_gap", "fcmi_bound", "comp_bound", "hK_test_err", "full_test_err"]].mean().loc[[a for a in algos if a in T2.algo.unique()]]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4))
x = np.arange(len(B)); w = 0.38
axs[0].bar(x - w / 2, B.gen_gap, w, label="observed gap (train − test acc.)", color="#4C78A8")
axs[0].bar(x + w / 2, B.fcmi_bound, w, label="f-CMI bound", color="#F58518")
axs[0].set_xticks(x); axs[0].set_xticklabels(B.index, rotation=60, ha="right"); axs[0].legend(fontsize=6, frameon=False)
axs[0].set_title(f"f-CMI bound vs. observed gap (n={C.N0})")
axs[1].bar(x - w / 2, B.hK_test_err, w, label="test error of h_K", color="#4C78A8")
axs[1].bar(x + w / 2, B.comp_bound, w, label="compression bound (δ=0.05)", color="#54A24B")
axs[1].axhline(0.5, color="k", lw=0.5, ls=":")
axs[1].set_xticks(x); axs[1].set_xticklabels(B.index, rotation=60, ha="right"); axs[1].legend(fontsize=6, frameon=False)
axs[1].set_title("Compression bound vs. test error")
fig.tight_layout(); fig.savefig(F / "fig_rq4_bounds.pdf"); plt.close(fig)
B.to_csv(C.RESULTS / "bounds.csv")

# ------------------------------------------------------------------ Fig 6b: drop curves (family 7)
am = R["amip"].groupby(["algo", "frac"])[["drop_influential", "drop_random"]].mean().reset_index()
fig, ax = plt.subplots(figsize=(3.6, 2.5))
for al in algos:
    g = am[am.algo == al]
    ax.plot(g.frac * 100, g.drop_influential, color=FAM_COL[FAMILY[al]], lw=1, marker="o", ms=2,
            ls="--" if al in ("ET", "DP-LR(e=8)", "LDA") else "-", label=al)
ax.plot(am.groupby("frac").drop_random.mean().index * 100, am.groupby("frac").drop_random.mean(), color="k", lw=1.6, ls=":", label="random drop (all)")
ax.axhline(C.AMIP_DELTA, color="grey", lw=0.5)
ax.set_xscale("log"); ax.set_xlabel("% of training points dropped (most influential first)"); ax.set_ylabel("test-accuracy loss")
ax.legend(fontsize=5.2, ncol=2, frameon=False); ax.set_title("Finite-sample robustness (mean over datasets)")
fig.tight_layout(); fig.savefig(F / "fig_drop_curves.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Fig 7: accuracy vs dependency + compute
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
ax = axs[0]
for al in algos:
    ax.scatter(V.loc[al, "ACC"], V.loc[al, "overall"], s=28, color=FAM_COL[FAMILY[al]], edgecolor="k", lw=0.3)
    ax.annotate(al, (V.loc[al, "ACC"], V.loc[al, "overall"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("mean accuracy rank (plateau; 1 = most accurate)"); ax.set_ylabel("mean dependency rank (1 = least)")
ax.set_title("Accuracy vs. data dependency")
ft = H.groupby("algo").fit_time_max_n.median().loc[algos]
axs[1].barh(range(M), ft.to_numpy(), color=[FAM_COL[FAMILY[a]] for a in algos])
axs[1].set_yticks(range(M)); axs[1].set_yticklabels(algos); axs[1].set_xscale("log")
axs[1].set_xlabel("median fit time at largest n (s, 1 core)"); axs[1].set_title("Training cost")
fig.tight_layout(); fig.savefig(F / "fig_acc_cost.pdf"); plt.close(fig)

# ------------------------------------------------------------------ tables
dsd = data.describe(sorted(H.dataset.unique()))
nmax = H.groupby("dataset").n_max.first()
dsd["n_max"] = dsd.dataset.map(nmax).astype(int)
dsd["tier2"] = dsd.dataset.isin(C.TIER2_DATASETS).map({True: "yes", False: ""})
with open(T / "tab_datasets.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrl}\\toprule\nDataset & $N$ & $d$ & minority & pool & test & $n_{\\max}$ & tier 2\\\\\\midrule\n")
    for _, r in dsd.iterrows():
        f.write(f"{tex_escape(r.dataset)} & {r.N} & {r.d} & {r.minority:.2f} & {r.pool} & {r.test} & {r.n_max} & {r.tier2}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

with open(T / "tab_rank_vectors.tex", "w") as f:
    hdr = " & ".join(cols)
    f.write("\\begin{tabular}{l" + "r" * (len(cols) + 3) + "}\\toprule\nAlgorithm & " + hdr + " & Overall & 95\\% CI & Acc.\\\\\\midrule\n")
    for al in algos:
        vals = [V.loc[al, c] for c in cols + ["overall", "ACC"]]
        best = [np.isclose(V.loc[al, c], V[c].min()) for c in cols + ["overall", "ACC"]]
        cells = [("\\textbf{%.1f}" % v) if b else ("%.1f" % v) for v, b in zip(vals, best)]
        cells.insert(len(cols) + 1, "[%.1f, %.1f]" % (V.loc[al, "overall_lo"], V.loc[al, "overall_hi"]))
        f.write(f"{tex_escape(al)} & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

med = H.groupby("algo")[["N90", "flip", "disagree_shared", "seed_only_disagree", "ratio", "ESL", "fcmi_mean", "lira_auc", "lira_eps_lb", "mem_mean", "drop_auc", "N90_best", "plateau"]].median().loc[algos]
with open(T / "tab_raw_medians.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrrrrrrr}\\toprule\nAlgorithm & N@90 & N@90$^{\\ast}$ & flip & disagr. & seed-only & $k^*/n$ & ESL & f-CMI & LiRA AUC & $\\hat\\varepsilon_{lb}$ & mem & drop & acc.\\\\\\midrule\n")
    for al, r in med.iterrows():
        f.write(f"{tex_escape(al)} & {r.N90:.0f} & {r.N90_best:.0f} & {r.flip:.3f} & {r.disagree_shared:.3f} & {r.seed_only_disagree:.3f} & {r.ratio:.2f} & {r.ESL:.2f} & "
                f"{r.fcmi_mean:.3f} & {r.lira_auc:.3f} & {r.lira_eps_lb:.2f} & {r.mem_mean:.3f} & {r.drop_auc:.3f} & {r.plateau:.3f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
med.to_csv(C.RESULTS / "raw_medians.csv")

# ------------------------------------------------------------------ macros
mac("NDatasets", H.dataset.nunique(), "{}")
mac("CNNnative", 100 * float(H[H.algo == "C-1NN"].native_ratio.median()), "{:.0f}")
mac("CNNcompRank", V.loc["C-1NN", "COMP"], "{:.1f}"); mac("AdaStabRank", V.loc["AdaBoost", "STAB"], "{:.1f}")
mac("AdaOverall", V.loc["AdaBoost", "overall"], "{:.1f}"); mac("CNNOverall", V.loc["C-1NN", "overall"], "{:.1f}"); mac("NAlgos", M, "{}")
mac("NTwoDatasets", T2.dataset.nunique(), "{}"); mac("Nzero", C.N0, "{}"); mac("SSDraws", C.SS_DRAWS, "{}")
order = list(V.index)
mac("BestOverall", order[0]); mac("SecondOverall", order[1]); mac("WorstOverall", order[-1])
nonpriv = [a for a in order if not a.startswith("DP")]
mac("BestNonPrivate", nonpriv[0]); mac("SecondNonPrivate", nonpriv[1])
mac("RhoStabRep", Cm.loc["STAB", "REP"]); mac("RhoSEAcc", Cm.loc["SE", "ACC"])
mac("RhoSEbAcc", Cm.loc["SEb", "ACC"]); mac("RhoSEbSTAB", Cm.loc["SEb", "STAB"]); mac("RhoSEbCMI", Cm.loc["SEb", "CMI"])
mac("RhoSESEb", Cm.loc["SE", "SEb"]); mac("RhoFRAGMEM", Cm.loc["FRAG", "MEM"])
mac("RhoLBLNSTAB", Cm.loc["LBLN", "STAB"]); mac("RhoMIAAcc", Cm.loc["MIA", "ACC"]); mac("RhoCMIAcc", Cm.loc["CMI", "ACC"])
mac("RhoCOMPSTAB", Cm.loc["COMP", "STAB"])
mac("MedTightness", float((T2.fcmi_bound / T2.gen_gap.clip(lower=1e-3))[T2.gen_gap > 0.01].median()), "{:.1f}")
mac("CompBoundMedian", float(T2.comp_bound.median()))
mac("FracCompNonvacuousAll", 100 * (H.comp_bound < 0.5).mean(), "{:.0f}")
drop_inf16 = am[am.frac == 0.16].drop_influential.mean(); drop_rnd16 = am[am.frac == 0.16].drop_random.mean()
mac("DropInfSixteen", 100 * drop_inf16, "{:.1f}"); mac("DropRndSixteen", 100 * drop_rnd16, "{:.1f}")
n90 = H.groupby("algo").N90.median(); mac("NBNninety", n90["NB"], "{:.0f}"); mac("LRNninety", n90["LR"], "{:.0f}")
mac("LDANninety", n90["LDA"], "{:.0f}")
okc = (T2.fcmi_sum <= T2.k * np.log(2 * C.N0)).mean(); mac("FracCMIleqComp", 100 * okc, "{:.0f}")
sd = H.groupby("algo").seed_only_disagree.median()
mac("SeedDisDPone", sd["DP-LR(e=1)"]); mac("RepDisDPone", H.groupby("algo").disagree_shared.median()["DP-LR(e=1)"])
if "CMI" in Cm:
    mac("RhoCMIMEM", Cm.loc["CMI", "MEM"]); mac("RhoCMIMIA", Cm.loc["CMI", "MIA"]); mac("RhoSTABCMI", Cm.loc["STAB", "CMI"])
    mac("RhoCOMPCMI", Cm.loc["COMP", "CMI"]); mac("RhoLBLNMEM", Cm.loc["LBLN", "MEM"])
    mac("RhoSECMI", Cm.loc["SE", "CMI"]); mac("RhoSESTAB", Cm.loc["SE", "STAB"])
dp = T2[T2.algo.str.startswith("DP")].groupby("algo").lira_eps_lb.max()
mac("EpsLbDPone", dp.get("DP-LR(e=1)", np.nan)); mac("EpsLbDPeight", dp.get("DP-LR(e=8)", np.nan))
mac("EpsLbMaxNonDP", T2[~T2.algo.str.startswith("DP")].lira_eps_lb.max())
mac("EpsLbMaxAlgo", T2.loc[T2.lira_eps_lb.idxmax(), "algo"])
dpt = T2[T2.algo.str.startswith("DP")].groupby("algo").eps_lb.max()
mac("ThrEpsLbDPone", dpt.get("DP-LR(e=1)", np.nan)); mac("ThrEpsLbMaxNonDP", T2[~T2.algo.str.startswith("DP")].eps_lb.max())
mac("LiraOverThrAUC", float((T2.lira_auc - T2.mia_auc).median()), "{:.3f}")
mac("LiraBeatsThr", 100 * float((T2.lira_auc > T2.mia_auc).mean()), "{:.0f}")
mac("RhoLiraThr", spearmanr(T2.lira_adv, T2.mia_adv)[0])
mac("ETLiraTPR", 100 * float(T2[T2.algo == "ET"].lira_tpr_at_1fpr.median()), "{:.0f}")
mac("FracCMINonvacuous", 100 * (T2.fcmi_bound < 0.5).mean(), "{:.0f}")
mac("FracCompNonvacuous", 100 * (T2.comp_bound < 0.5).mean(), "{:.0f}")
mac("RFminusCARTstab", (V.loc["CART", "STAB"] - V.loc["RF", "STAB"]))
mac("GBTstabRank", V.loc["GBT", "STAB"], "{:.1f}"); mac("GBTnoiseRank", V.loc["GBT", "LBLN"], "{:.1f}")
mac("RFnoiseRank", V.loc["RF", "LBLN"], "{:.1f}")
lt = H[H.dataset == "longtail"].set_index("algo")
if len(lt) and "mem_mean" in lt and lt.mem_mean.notna().any():
    mac("LTtopMemAlgo", lt.mem_mean.idxmax()); mac("LTtopMem", lt.mem_mean.max())
    r_lt = spearmanr(lt.plateau, lt.mem_mean); mac("LTRhoAccMem", r_lt[0]); mac("LTPAccMem", r_lt[1], "{:.3f}")
    nd = H[~H.algo.str.startswith("DP")]
    rr = [spearmanr(g.plateau, g.mem_mean)[0] for _, g in nd.groupby("dataset")]
    mac("MedRhoAccMemNonDP", float(np.median(rr)))
cl = ["STAB", "REP", "CMI", "MIA", "MEM"]
_v = [Cm.loc[a, b] for i, a in enumerate(cl) for b in cl[i + 1:]]
mac("ClusterRhoMin", min(_v)); mac("ClusterRhoMax", max(_v))
cl4 = ["STAB", "REP", "CMI", "MEM"]
_v4 = [Cm.loc[a, b] for i, a in enumerate(cl4) for b in cl4[i + 1:]]
mac("ClusterFourMin", min(_v4)); mac("ClusterFourMax", max(_v4)); mac("RhoSEbMIA", Cm.loc["SEb", "MIA"])
mac("RhoSECOMP", Cm.loc["SE", "COMP"]); mac("RhoSEbCOMP", Cm.loc["SEb", "COMP"]); mac("RhoSEMIA", Cm.loc["SE", "MIA"])
mac("FragMaxAbs", max(abs(Cm.loc["FRAG", c]) for c in cols if c != "FRAG"))
for _a in V.index:
    _k = _a.replace("(e=1)", "one").replace("(e=8)", "eight").replace("-", "").replace("1", "one")
    for _c in cols + ["ACC", "overall"]:
        mac(f"V{_k}{_c}", V.loc[_a, _c], "{:.1f}")
mac("AccCMIval", -Cm.loc["CMI", "ACC"]); mac("AccMIAval", -Cm.loc["MIA", "ACC"])
mac("FragMedMinFrac", 100 * T2.amip_min_frac.median(), "{:.0f}")
mac("FragNcellsLeFour", int((T2.amip_min_frac <= 0.04).sum()), "{}"); mac("NCellsTwo", len(T2), "{}")
mac("OrderRhoBound", spearmanr(B.gen_gap, B.fcmi_bound)[0])
mac("SEClusterMaxAbs", max(abs(Cm.loc["SE", c]) for c in cl))
with open(T / "macros.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex_escape(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros.json", "w"), indent=1)
print("figures + tables written;", len(MAC), "macros")
print(V.round(2).to_string())
