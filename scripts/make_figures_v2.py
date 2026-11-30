"""Iteration-0.2 analyses: default vs tuned profiles, compute-matched comparison (RQ5),
f-CMI and bounds as a function of n (RQ4). Writes figures, tables and generated/macros_v2.tex."""
import os, sys, json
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
DASH = {"ET", "DP-LR(e=8)", "LDA", "C-1NN", "AdaBoost", "DP-RF(e=8)", "Noisy-MLP", "DP-MLP(e=8)"}
F, T = C.FIGURES, C.TABLES
MAC = {}


def mac(name, val, fmt="{:.2f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


R = P.load_all()
mac("TunedDraws", C.TUNED_SS_DRAWS, "{}")
H = P.headline_table(R)
DS5 = C.TUNED_DATASETS
cols = [c for c in P.MEASURES if c in H]

# ================================================================== 1. default vs tuned profiles
Ht = H[(H.scenario == "tuned") & H.dataset.isin(DS5)].copy()
# compare like with like: the default profile is ranked over the same learner set as the tuned one
Hd = H[(H.scenario == "default") & H.dataset.isin(DS5) & H.base.isin(Ht.base.unique())].copy()
have_tuned = len(Ht) > 0
if have_tuned:
    Vd = P.rank_vectors(P.ranks(Hd), by="base")
    Vt = P.rank_vectors(P.ranks(Ht), by="base")
    common = [a for a in Vd.index if a in Vt.index]
    Vd, Vt = Vd.loc[common], Vt.loc[common]
    order = list(Vd.sort_values("overall").index)
    Vd, Vt = Vd.loc[order], Vt.loc[order]
    Vd.to_csv(C.RESULTS / "rank_vectors_default_5ds.csv"); Vt.to_csv(C.RESULTS / "rank_vectors_tuned_5ds.csv")
    M = len(common)
    Sd, St = (M - Vd[cols]) / (M - 1), (M - Vt[cols]) / (M - 1)

    # radar overlay
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    nc = 4; nr = int(np.ceil(M / nc))
    fig, axs = plt.subplots(nr, nc, subplot_kw=dict(polar=True), figsize=(7.2, 1.95 * nr))
    for ax, al in zip(axs.ravel(), order):
        col = FAM_COL[FAMILY[al]]
        for S_, ls, a_ in ((Sd, "-", 0.25), (St, "--", 0.0)):
            v = S_.loc[al].to_numpy()
            ax.plot(ang + ang[:1], np.r_[v, v[0]], color=col if ls == "-" else "k", lw=1.2, ls=ls)
            if a_:
                ax.fill(ang + ang[:1], np.r_[v, v[0]], color=col, alpha=a_)
        ax.set_ylim(0, 1); ax.set_yticks([0.5, 1]); ax.set_yticklabels([])
        ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=5.6); ax.tick_params(pad=-2)
        ax.set_title(f"{al}: {Vd.loc[al, 'overall']:.1f} → {Vt.loc[al, 'overall']:.1f}", fontsize=7, pad=7)
    for ax in axs.ravel()[M:]:
        ax.axis("off")
    fig.suptitle("Default (coloured, filled) vs. tuned (black, dashed) profiles on the 5 tuned datasets; title: overall rank",
                 fontsize=8, y=1.0)
    fig.tight_layout(); fig.savefig(F / "fig_radar_tuned.pdf"); plt.close(fig)

    # rank change heatmap
    D = (Vt[cols + ["ACC", "overall"]] - Vd[cols + ["ACC", "overall"]])
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    im = ax.imshow(D.to_numpy(), cmap="PuOr", vmin=-5, vmax=5, aspect="auto")
    ax.set_xticks(range(D.shape[1])); ax.set_xticklabels(cols + ["Acc.", "Overall"], fontsize=6.5)
    ax.set_yticks(range(M)); ax.set_yticklabels(order)
    for i in range(M):
        for j in range(D.shape[1]):
            ax.text(j, i, f"{D.iat[i, j]:+.1f}", ha="center", va="center", fontsize=5.8)
    plt.colorbar(im, ax=ax, fraction=0.03, label="tuned − default mean rank (negative = relatively less dependent / more accurate)")
    ax.set_title("Effect of tuning on rank vectors (5 datasets)")
    fig.tight_layout(); fig.savefig(F / "fig_tuning_delta.pdf"); plt.close(fig)

    taus = {c: kendalltau(Vd[c], Vt[c])[0] for c in cols + ["ACC", "overall"]}
    pd.Series(taus).to_csv(C.RESULTS / "kendall_default_vs_tuned.csv")
    for c, v in taus.items():
        mac(f"Tau{c}", v)
    mac("TauMin", min(taus[c] for c in cols)); mac("TauMinAxis", min(cols, key=lambda c: taus[c]))
    mac("TauMax", max(taus[c] for c in cols)); mac("TauMaxAxis", max(cols, key=lambda c: taus[c]))
    mac("BestTuned", Vt.sort_values("overall").index[0]); mac("WorstTuned", Vt.sort_values("overall").index[-1])
    nonpriv_t = [a for a in Vt.sort_values("overall").index if not a.startswith("DP")]
    mac("BestTunedNonPrivate", nonpriv_t[0]); mac("SecondTunedNonPrivate", nonpriv_t[1])
    biggest = D["overall"].abs().idxmax(); mac("BiggestMover", biggest); mac("BiggestMove", D.loc[biggest, "overall"], "{:+.1f}")

    # raw effects of tuning (paired by dataset and base learner)
    pair = Hd.merge(Ht, on=["dataset", "base"], suffixes=("_d", "_t"))
    eff = pd.DataFrame({
        "acc": pair.plateau_t - pair.plateau_d, "acc_small": pair.acc_small_t - pair.acc_small_d,
        "flip": pair.flip_t - pair.flip_d, "disagree": pair.disagree_shared_t - pair.disagree_shared_d,
        "fcmi": pair.fcmi_mean_t - pair.fcmi_mean_d, "mem": pair.mem_mean_t - pair.mem_mean_d,
        "lira": pair.lira_auc_t - pair.lira_auc_d, "N90": np.log2(pair.N90_t / pair.N90_d),
        "base": pair.base, "dataset": pair.dataset})
    E = eff[eff.base.isin([a.split("@")[0] for a in C.TUNED_ALGORITHMS])].groupby("base").median(numeric_only=True)
    E.to_csv(C.RESULTS / "tuning_effects.csv")
    tuned_bases = [a.split("@")[0] for a in C.TUNED_ALGORITHMS]
    e_all = eff[eff.base.isin(tuned_bases)]
    mac("TuneAccGain", 100 * e_all.acc.median(), "{:.1f}"); mac("TuneAccSmallGain", 100 * e_all.acc_small.median(), "{:.1f}")
    mac("TuneFlipUp", 100 * (e_all.flip > 0).mean(), "{:.0f}"); mac("TuneCMIUp", 100 * (e_all.fcmi > 0).mean(), "{:.0f}")
    mac("TuneMemUp", 100 * (e_all.mem > 0).mean(), "{:.0f}"); mac("TuneDisUp", 100 * (e_all.disagree > 0).mean(), "{:.0f}")
    mac("TuneNinetyUp", 100 * (e_all.N90 > 0).mean(), "{:.0f}")
    mac("NTunePairs", len(e_all), "{}")
    with open(T / "tab_tuning_effects.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrrr}\\toprule\nLearner & $\\Delta$acc. (pl.) & $\\Delta$acc. ($n{=}16$) & $\\log_2$ N@90 ratio & $\\Delta$flip & "
                "$\\Delta$disagr. & $\\Delta$f-CMI & $\\Delta$mem & $\\Delta$LiRA AUC\\\\\\midrule\n")
        for b, r in E.iterrows():
            f.write(f"{tex(b)} & {100*r.acc:+.1f} & {100*r.acc_small:+.1f} & {r.N90:+.2f} & {r.flip:+.3f} & {r.disagree:+.3f} & "
                    f"{r.fcmi:+.3f} & {r.mem:+.3f} & {r.lira:+.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

    with open(T / "tab_rank_vectors_tuned.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * (len(cols) + 2) + "}\\toprule\nAlgorithm & " + " & ".join(cols) + " & Overall & Acc.\\\\\\midrule\n")
        for al in Vt.sort_values("overall").index:
            vals = [Vt.loc[al, c] for c in cols + ["overall", "ACC"]]
            best = [np.isclose(Vt.loc[al, c], Vt[c].min()) for c in cols + ["overall", "ACC"]]
            cells = [("\\textbf{%.1f}" % v) if b else ("%.1f" % v) for v, b in zip(vals, best)]
            name = tex(al) + ("$^\\dagger$" if al in C.UNTUNED else "")
            f.write(name + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 2. RQ5: compute-matched comparison
BUDGETS = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])


def budget_ranks(lc, maj):
    """For each CPU budget b (seconds per training run, tuning included), take for every
    (dataset, algorithm, replicate) the largest n whose fit fits in the budget; accuracy there (majority
    baseline if no n fits). Returns mean within-dataset accuracy rank per algorithm and budget."""
    lc = lc[lc.noise == 0]
    out = []
    for b in BUDGETS:
        ok = lc[lc.fit_time <= b]
        best_n = ok.groupby(["dataset", "algo", "rep"]).n.max().rename("nb").reset_index()
        acc = best_n.merge(lc, left_on=["dataset", "algo", "rep", "nb"], right_on=["dataset", "algo", "rep", "n"])
        A = acc.groupby(["dataset", "algo"]).acc.mean().unstack()
        allalg = lc.algo.unique()
        A = A.reindex(columns=allalg)
        for ds in A.index:
            A.loc[ds] = A.loc[ds].fillna(maj[maj.dataset == ds].acc.mean())
        rk = A.rank(axis=1, ascending=False).mean()
        nb = acc.groupby("algo").nb.median().reindex(allalg)
        out.append(pd.DataFrame({"budget": b, "algo": rk.index, "acc_rank": rk.values, "median_n": nb.values,
                                 "mean_acc": A.mean().values}))
    return pd.concat(out)


lc, maj = R["lc"], R["maj"]
BR_d_nds = lc[lc.scenario == "default"].dataset.nunique()
BR_d = budget_ranks(lc[lc.scenario == "default"], maj); BR_d.to_csv(C.RESULTS / "budget_ranks_default.csv", index=False)
panels = [(f"default ({BR_d_nds} datasets)", BR_d)]
if have_tuned:
    lct = lc[(lc.scenario == "tuned") & lc.dataset.isin(DS5)].copy()
    # untuned learners enter the tuned comparison with their '@tuned' (identical-model) runs
    BR_t = budget_ranks(lct, maj); BR_t.to_csv(C.RESULTS / "budget_ranks_tuned.csv", index=False)
    panels.append(("tuned (5 datasets; tuning cost included)", BR_t))
fig, axs = plt.subplots(1, len(panels), figsize=(7.2, 3.3))
axs = np.atleast_1d(axs)
for ax, (ttl, BR) in zip(axs, panels):
    Mx = BR.pivot(index="algo", columns="budget", values="acc_rank")
    Mx.index = [i.split("@")[0] for i in Mx.index]
    Mx = Mx.sort_values(Mx.columns[-1])
    im = ax.imshow(Mx.to_numpy(), cmap="RdYlBu_r", vmin=1, vmax=len(Mx), aspect="auto")
    ax.set_xticks(range(Mx.shape[1])); ax.set_xticklabels([f"{b:g}" for b in Mx.columns], fontsize=6)
    ax.set_yticks(range(len(Mx))); ax.set_yticklabels(Mx.index, fontsize=6.5)
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            ax.text(j, i, f"{Mx.iat[i, j]:.0f}", ha="center", va="center", fontsize=5.5)
    ax.set_xlabel("CPU budget per training run (s, 1 core)"); ax.set_title(ttl)
plt.colorbar(im, ax=axs, fraction=0.025, label="mean accuracy rank (1 = best)")
fig.savefig(F / "fig_rq5_budget.pdf"); plt.close(fig)


def at_budget(BR, b):
    g = BR[np.isclose(BR.budget, BUDGETS[np.argmin(abs(BUDGETS - b))])].sort_values("acc_rank")
    return g


for tag, BR in [("D", BR_d)] + ([("T", BR_t)] if have_tuned else []):
    lo, hi = at_budget(BR, 0.01), at_budget(BR, 30)
    mac(f"BudLo{tag}Best", lo.algo.iloc[0].split("@")[0]); mac(f"BudLo{tag}Second", lo.algo.iloc[1].split("@")[0])
    mac(f"BudHi{tag}Best", hi.algo.iloc[0].split("@")[0]); mac(f"BudHi{tag}Second", hi.algo.iloc[1].split("@")[0])
    mac(f"BudMid{tag}Best", at_budget(BR, 0.1).algo.iloc[0].split("@")[0])
    rr = spearmanr(lo.set_index("algo").acc_rank, hi.set_index("algo").acc_rank.reindex(lo.algo))[0]
    mac(f"BudRho{tag}", rr)
mac("BudLo", "0.01"); mac("BudHi", "30")
ft = lc[(lc.noise == 0)].groupby(["scenario"]).fit_time.sum()
mac("CPUDefaultLC", ft.get("default", np.nan) / 60, "{:.0f}"); mac("CPUTunedLC", ft.get("tuned", np.nan) / 60, "{:.0f}")
if have_tuned:
    tb = [a.split("@")[0] for a in C.TUNED_ALGORITHMS]
    m_ = lc[(lc.noise == 0) & lc.base.isin(tb) & lc.dataset.isin(DS5)].groupby(["dataset", "base", "n", "scenario"]).fit_time.median().unstack()
    ratio = (m_["tuned"] / m_["default"]).dropna()
    mac("TuneCostRatio", float(ratio.median()), "{:.0f}")

# ================================================================== 3. RQ4: f-CMI and bounds vs n
SC = R["scaling"]
if len(SC):
    ss200 = R["ss"][(R["ss"].scenario == "default") & R["ss"].dataset.isin(C.SCALING_DATASETS)].copy()
    SC = pd.concat([SC[SC.scenario == "default"], ss200.assign(n=ss200.n)], ignore_index=True)
    SC.to_csv(C.RESULTS / "scaling_all.csv", index=False)
    agg = SC.groupby(["base", "n"])[["fcmi_mean", "fcmi_bound", "gen_gap", "mem_mean", "lira_auc"]].median().reset_index()
    algos_sc = [a for a in C.ALGORITHMS if a in agg.base.unique()]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    slopes = {}
    for al in algos_sc:
        g = agg[agg.base == al].sort_values("n")
        c = FAM_COL[FAMILY[al]]; ls = "--" if al in DASH else "-"
        axs[0].plot(g.n, g.fcmi_mean * g.n, color=c, ls=ls, marker="o", ms=2, lw=1, label=al)
        axs[1].plot(g.n, g.fcmi_bound, color=c, ls=ls, marker="o", ms=2, lw=1)
        axs[2].plot(g.n, g.fcmi_bound / g.gen_gap.clip(lower=1e-3), color=c, ls=ls, marker="o", ms=2, lw=1)
        pos = g[g.fcmi_mean > 0]
        if len(pos) >= 3:
            slopes[al] = np.polyfit(np.log(pos.n), np.log(pos.fcmi_mean * pos.n), 1)[0]
    for ax in axs:
        ax.set_xscale("log", base=2); ax.set_xlabel("n")
    axs[0].set_yscale("log"); axs[0].set_ylabel("total f-CMI (nats)"); axs[0].set_title("Information grows with n …")
    axs[1].set_ylabel("f-CMI bound on gen. gap"); axs[1].set_title("… but the bound shrinks")
    axs[2].set_yscale("log"); axs[2].set_ylabel("bound / observed gap"); axs[2].set_title("Tightness ratio")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(F / "fig_rq4_scaling.pdf"); plt.close(fig)
    pd.Series(slopes).to_csv(C.RESULTS / "fcmi_slopes.csv")
    if slopes:
        sl = pd.Series(slopes)
        mac("SlopeMin", sl.min()); mac("SlopeMinAlgo", sl.idxmin()); mac("SlopeMax", sl.max()); mac("SlopeMaxAlgo", sl.idxmax())
        mac("SlopeMed", sl.median())
    big = agg[agg.n == agg.n.max()]
    mac("NMaxScaling", int(agg.n.max()), "{}")
    mac("FracCMINonvacNmax", 100 * float((SC[SC.n == SC.n.max()].fcmi_bound < 0.5).mean()), "{:.0f}")
    mac("FracCMINonvacNmin", 100 * float((SC[SC.n == SC.n.min()].fcmi_bound < 0.5).mean()), "{:.0f}")
    mac("NMinScaling", int(SC.n.min()), "{}")
    tight = (SC.fcmi_bound / SC.gen_gap.clip(lower=1e-3))[SC.gen_gap > 0.01].groupby(SC.n).median()
    mac("TightNmin", tight.iloc[0], "{:.1f}"); mac("TightNmax", tight.iloc[-1], "{:.1f}")


# bound families at n0 and at the largest n
mg = R["margin"]
mgd = mg[(mg.scenario == "default")]
ss = R["ss"][R["ss"].scenario == "default"]
cp = R["comp"][R["comp"].scenario == "default"]
rows = []
for al in C.ALGORITHMS:
    r = dict(algo=al)
    r["gap"] = ss[ss.algo == al].gen_gap.median(); r["fcmi_bound"] = ss[ss.algo == al].fcmi_bound.median()
    r["comp_bound"] = cp[cp.algo == al].comp_bound.median(); r["test_err"] = cp[cp.algo == al].full_test_err.median()
    m0 = mgd[(mgd.algo == al) & (mgd.n == C.N0)]; m1 = mgd[(mgd.algo == al) & (mgd.n > C.N0)]
    r["margin_n0"] = m0.margin_raw.median() if len(m0) else np.nan
    r["margin_nmax"] = m1.margin_raw.median() if len(m1) else np.nan
    r["test_err_nmax"] = m1.test_err.median() if len(m1) else np.nan
    rows.append(r)
BF = pd.DataFrame(rows).set_index("algo"); BF.to_csv(C.RESULTS / "bound_families.csv")
with open(T / "tab_bounds.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrr}\\toprule\n & \\multicolumn{5}{c}{$n=%d$} & \\multicolumn{2}{c}{$n=n_{\\max}$}\\\\\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\n"
            "Learner & gap & f-CMI bd. & test err. & compr. bd. & margin bd. & test err. & margin bd.\\\\\\midrule\n" % C.N0)
    fm = lambda v, d=3: "--" if v != v else f"{v:.{d}f}"
    for al, r in BF.iterrows():
        f.write(f"{tex(al)} & {fm(r.gap)} & {fm(r.fcmi_bound)} & {fm(r.test_err)} & {fm(r.comp_bound)} & {fm(r.margin_n0, 2)} & "
                f"{fm(r.test_err_nmax)} & {fm(r.margin_nmax, 2)}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
mm = BF.dropna(subset=["margin_nmax"])
mac("MarginNmaxMin", mm.margin_nmax.min()); mac("MarginNmaxMinAlgo", mm.margin_nmax.idxmin())
mac("MarginNzeroMin", BF.margin_n0.min())

with open(T / "macros_v2.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v2.json", "w"), indent=1)
print(len(MAC), "v2 macros"); print(json.dumps(MAC, indent=0))
