"""Iteration-0.5 analyses: budgeted random-search tuning (results_rs/), recent-window training under
drift, multi-class replication of the profiles (results_mc/). Writes figures, tables, macros_v5.tex."""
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
F, T = C.FIGURES, C.TABLES
MAC = {}


def mac(name, val, fmt="{:.2f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


NW = {128: "Small", 1024: "Large"}
SW = {"default": "Default", "tuned": "Grid", "rs0.3": "RSlo", "rs3": "RShi"}


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
DS5 = C.TUNED_DATASETS

# ================================================================== 1. budgeted random search
rs = P._read(C.ROOT / "results_rs" / "tier1" / "lc_*.csv")
if len(rs):
    lc = R["lc"]
    base = lc[(lc.noise == 0) & lc.dataset.isin(DS5) & lc.n.isin(C.RS_GRID) & lc.scenario.isin(["default", "tuned"])]
    rs["base"] = rs.algo.str.split("@").str[0]; rs["scenario"] = rs.algo.str.split("@").str[1]
    ALL = pd.concat([base[["dataset", "algo", "base", "scenario", "n", "rep", "acc", "fit_time"]],
                     rs[["dataset", "algo", "base", "scenario", "n", "rep", "acc", "fit_time", "n_cfg"]]], ignore_index=True)
    ALL = ALL[ALL.base.isin(rs.base.unique())]
    M = ALL.groupby(["dataset", "base", "scenario", "n"]).agg(acc=("acc", "mean"), t=("fit_time", "mean"),
                                                             ncfg=("n_cfg", "median")).reset_index()
    W = M.pivot_table(index=["dataset", "base", "n"], columns="scenario", values="acc").reset_index()
    scen = ["default", "tuned", "rs0.3", "rs3"]
    for s_ in scen[1:]:
        W[f"g_{s_}"] = W[s_] - W["default"]
    G = W.groupby(["base", "n"])[[f"g_{s_}" for s_ in scen[1:]]].median().reset_index()
    G.to_csv(C.RESULTS / "rs_gains.csv", index=False)
    Tt = M.pivot_table(index=["dataset", "base", "n"], columns="scenario", values="t").reset_index()
    NC = M[M.scenario.str.startswith("rs")].groupby(["base", "scenario"]).ncfg.median().unstack()
    # figure: median gain over default by learner, two n
    order = sorted(G.base.unique(), key=lambda b: -G[(G.base == b) & (G.n == 1024)]["g_rs3"].iloc[0])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, n in zip(axs, C.RS_GRID):
        g = G[G.n == n].set_index("base").loc[order]
        x = np.arange(len(order)); w = 0.27
        for j, (s_, col) in enumerate([("tuned", "#4C78A8"), ("rs0.3", "#F58518"), ("rs3", "#54A24B")]):
            ax.bar(x + (j - 1) * w, 100 * g[f"g_{s_}"], w, color=col, label={"tuned": "grid (4 configs)", "rs0.3": "random search, 0.3 s", "rs3": "random search, 3 s"}[s_])
        ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x); ax.set_xticklabels(order, rotation=60, ha="right")
        ax.set_title(f"n = {n}")
    axs[0].set_ylabel("median accuracy gain over default (points)"); axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(F / "fig_rs_gains.pdf"); plt.close(fig)
    # table
    rows = []
    for b in order:
        r = dict(base=b)
        for n in C.RS_GRID:
            g = G[(G.base == b) & (G.n == n)].iloc[0]
            for s_ in scen[1:]:
                r[f"{s_}_{n}"] = 100 * g[f"g_{s_}"]
        r["ncfg03"] = NC.loc[b, "rs0.3"] if "rs0.3" in NC else np.nan
        r["ncfg3"] = NC.loc[b, "rs3"] if "rs3" in NC else np.nan
        rows.append(r)
    TB = pd.DataFrame(rows).set_index("base"); TB.to_csv(C.RESULTS / "rs_table.csv")
    with open(T / "tab_rs.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrrrr}\\toprule\n & \\multicolumn{3}{c}{$n=128$} & \\multicolumn{3}{c}{$n=1024$} & \\multicolumn{2}{c}{configs tried}\\\\"
                "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\nLearner & grid & RS 0.3\\,s & RS 3\\,s & grid & RS 0.3\\,s & RS 3\\,s & 0.3\\,s & 3\\,s\\\\\\midrule\n")
        for b, r in TB.iterrows():
            f.write(f"{tex(b)} & {r['tuned_128']:+.1f} & {r['rs0.3_128']:+.1f} & {r['rs3_128']:+.1f} & {r['tuned_1024']:+.1f} & "
                    f"{r['rs0.3_1024']:+.1f} & {r['rs3_1024']:+.1f} & {r.ncfg03:.0f} & {r.ncfg3:.0f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    for n in C.RS_GRID:
        w_ = W[W.n == n]
        mac(f"RSGainHi{NW[n]}", 100 * float(w_["g_rs3"].median()), "{:+.1f}")
        mac(f"RSGainLo{NW[n]}", 100 * float(w_["g_rs0.3"].median()), "{:+.1f}")
        mac(f"GridGain{NW[n]}", 100 * float(w_["g_tuned"].median()), "{:+.1f}")
        mac(f"RSBeatsGrid{NW[n]}", 100 * float((w_["rs3"] > w_["tuned"]).mean()), "{:.0f}")
        mac(f"RSWorseDefault{NW[n]}", 100 * float((w_["rs3"] < w_["default"] - 1e-9).mean()), "{:.0f}")
        # accuracy ranking of learners under each scenario and its agreement with default
        for s_ in ["tuned", "rs0.3", "rs3"]:
            taus = []
            for ds, g in w_.groupby("dataset"):
                taus.append(kendalltau(g["default"], g[s_])[0])
            mac(f"TauAcc{SW[s_]}{NW[n]}", float(np.median(taus)))
        best = {s_: w_.groupby("base")[s_].mean().idxmax() for s_ in scen}
        for s_, b in best.items():
            mac(f"Best{SW[s_]}{NW[n]}", b)
    big = TB.sort_values("rs3_1024", ascending=False)
    mac("RSTopGainAlgo", big.index[0]); mac("RSTopGain", big.rs3_1024.iloc[0], "{:+.1f}")
    over = (Tt["rs3"] / 3.0).median(); mac("RSOvershoot", float(over), "{:.1f}")
    mac("RSCfgMinAlgo", NC["rs3"].idxmin()); mac("RSCfgMin", NC["rs3"].min(), "{:.0f}")
    mac("RSCfgMaxAlgo", NC["rs3"].idxmax()); mac("RSCfgMax", NC["rs3"].max(), "{:.0f}")
    mac("RSNoneLearners", int((NC["rs0.3"] <= 1).sum()), "{}")

# ================================================================== 2. drift: random vs recent past
dr = P._read(C.RESULTS / "tier1" / "drift_*.csv")
if len(dr):
    dr = dr[dr.dataset.isin(["elec", "airlines", "covtype"])]   # the three real streams of v0.4-0.9; all twelve streams are analysed in make_figures_v10.py
dr = dr[~dr.algo.str.contains("@")]
if "mode" in dr:
    D = dr.groupby(["dataset", "algo", "mode", "n"]).acc_future.mean().unstack("mode").reset_index()
    D["gain"] = D["recent"] - D["random"]
    D.to_csv(C.RESULTS / "drift_recent_vs_random.csv", index=False)
    for ds, g in D.groupby("dataset"):
        mac(f"Recent{ds.replace('_', '')}", 100 * float(g.gain.median()), "{:+.1f}")
        mac(f"RecentHelps{ds.replace('_', '')}", 100 * float((g.gain > 0).mean()), "{:.0f}")
    Dr = dr[dr["mode"] == "random"].assign(drop=lambda x: x.acc_iid - x.acc_future)
    for ds, g in Dr.groupby("dataset"):
        mac(f"DriftLoss{ds.replace('_', '')}", 100 * float(g["drop"].median()), "{:.1f}")
    mac("NDriftDatasets", Dr.dataset.nunique(), "{}")
    tab = D.groupby(["dataset", "n"]).agg(gain=("gain", "median"), helps=("gain", lambda x: (x > 0).mean())).reset_index()
    with open(T / "tab_recent.tex", "w") as f:
        f.write("\\begin{tabular}{lrrr}\\toprule\nDataset & $n$ & median gain (points) & learners helped\\\\\\midrule\n")
        for _, r in tab.iterrows():
            f.write(f"{tex(r.dataset)} & {r.n} & {100*r.gain:+.1f} & {100*r.helps:.0f}\\%\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 3. multi-class replication
RM = P.load_all(results=C.ROOT / "results_mc")
if len(RM["lc"]):
    Hm = P.headline_table(RM)
    Hm = Hm[(Hm.scenario == "default") & ~Hm.algo.str.startswith("DP") & (Hm.algo.map(FAMILY) != "noise")]   # ordinary learners
    learners = sorted(Hm.algo.unique())
    Rm = P.ranks(Hm)
    Vm = P.rank_vectors(Rm)
    Hb = Hd[Hd.algo.isin(learners)].copy()                      # binary datasets, same learner set
    Rb = P.ranks(Hb); Vb = P.rank_vectors(Rb)
    cols = [c for c in P.MEASURES if c in Vm and c in Vb]
    order = list(Vb.sort_values("overall").index)
    Vm, Vb = Vm.loc[order], Vb.loc[order]
    Vm.to_csv(C.RESULTS / "rank_vectors_multiclass.csv"); Vb.to_csv(C.RESULTS / "rank_vectors_binary_same_learners.csv")
    taus = {c: kendalltau(Vb[c], Vm[c])[0] for c in cols + ["ACC", "overall"]}
    for c, v in taus.items():
        mac(f"MCTau{c}", v)
    mac("MCTauMin", min(taus[c] for c in cols)); mac("MCTauMinAxis", min(cols, key=lambda c: taus[c]))
    mac("MCTauMax", max(taus[c] for c in cols)); mac("MCTauMaxAxis", max(cols, key=lambda c: taus[c]))
    mac("MCNLearners", len(order), "{}"); mac("MCNDatasets", Hm.dataset.nunique(), "{}")
    mac("MCBest", Vm.sort_values("overall").index[0]); mac("MCWorst", Vm.sort_values("overall").index[-1])
    mac("MCBestBin", Vb.sort_values("overall").index[0]); mac("MCWorstBin", Vb.sort_values("overall").index[-1])
    PAIRS = [("STAB", "REP"), ("STAB", "CMI"), ("CMI", "MEM"), ("CMI", "MIA"), ("SE", "COMP"), ("SE", "STAB"), ("SE", "CMI"),
             ("SE", "REP"), ("SE", "MEM"),
             ("SEb", "ACC"), ("LBLN", "MEM"), ("COMP", "CMI")]
    rows = []
    for a, b in PAIRS:
        rm_ = spearmanr(Rm[a], Rm[b], nan_policy="omit")[0]; rb_ = spearmanr(Rb[a], Rb[b], nan_policy="omit")[0]
        rows.append(dict(pair=f"{a}--{b}", binary=rb_, multiclass=rm_))
        mac(f"MC{a}{b}", rm_); mac(f"BIN{a}{b}", rb_)
    PR = pd.DataFrame(rows); PR.to_csv(C.RESULTS / "multiclass_correlations.csv", index=False)
    mac("MCSignAgree", int((np.sign(PR.binary) == np.sign(PR.multiclass)).sum()), "{}"); mac("MCNPairs", len(PR), "{}")
    with open(T / "tab_multiclass.tex", "w") as f:
        f.write("\\begin{tabular}{lrr}\\toprule\nPair & binary (%d datasets) & multi-class (%d datasets)\\\\\\midrule\n"
                % (Hb.dataset.nunique(), Hm.dataset.nunique()))
        for _, r in PR.iterrows():
            f.write(f"{r.pair} & {r.binary:+.2f} & {r.multiclass:+.2f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    ss = Hm.dropna(subset=["fcmi_bound"])
    mac("MCFracCMINonvac", 100 * float((ss.fcmi_bound < 0.5).mean()), "{:.0f}")
    mac("MCMedTight", float((ss.fcmi_bound / ss.gen_gap.clip(lower=1e-3))[ss.gen_gap > 0.01].median()), "{:.1f}")
    # overlay radar
    M = len(order)
    Sb, Sm = (M - Vb[cols]) / (M - 1), (M - Vm[cols]) / (M - 1)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    nc = 4; nr = int(np.ceil(M / nc))
    fig, axs = plt.subplots(nr, nc, subplot_kw=dict(polar=True), figsize=(7.2, 1.95 * nr))
    for ax, al in zip(axs.ravel(), order):
        col = FAM_COL[FAMILY[al]]
        for S_, ls, a_ in ((Sb, "-", 0.25), (Sm, "--", 0.0)):
            v = S_.loc[al].to_numpy()
            ax.plot(ang + ang[:1], np.r_[v, v[0]], color=col if ls == "-" else "k", lw=1.2, ls=ls)
            if a_:
                ax.fill(ang + ang[:1], np.r_[v, v[0]], color=col, alpha=a_)
        ax.set_ylim(0, 1); ax.set_yticks([0.5, 1]); ax.set_yticklabels([])
        ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=5.6); ax.tick_params(pad=-2)
        ax.set_title(f"{al}: {Vb.loc[al, 'overall']:.1f} → {Vm.loc[al, 'overall']:.1f}", fontsize=7, pad=7)
    for ax in axs.ravel()[M:]:
        ax.axis("off")
    fig.suptitle("Binary (coloured, filled; %d datasets) vs. multi-class (black, dashed; %d datasets) profiles; same %d learners"
                 % (Hb.dataset.nunique(), Hm.dataset.nunique(), M), fontsize=8, y=1.0)
    fig.tight_layout(); fig.savefig(F / "fig_radar_multiclass.pdf"); plt.close(fig)

# ================================================================== 4. sensitivity to the DP anchors
PAIRS4 = [("STAB", "REP"), ("STAB", "CMI"), ("CMI", "MEM"), ("CMI", "MIA"), ("REP", "MIA"), ("COMP", "CMI"),
          ("SE", "COMP"), ("SE", "STAB"), ("SE", "REP"), ("SE", "CMI"), ("SE", "MEM"), ("SE", "MIA"),
          ("SEb", "ACC"), ("SEb", "CMI"), ("SEb", "MIA"), ("ACC", "CMI"), ("LBLN", "MEM")]
rng = np.random.default_rng(1)
rows = []
ORDL = [a for a in Hd.algo.unique() if not a.startswith("DP") and FAMILY.get(a) != "noise"]   # ordinary learners
for lab, keep in [("all", list(Hd.algo.unique())), ("nonDP", ORDL)]:
    Rk_ = P.ranks(Hd[Hd.algo.isin(keep)])
    dss = Rk_.dataset.unique(); groups = {d: Rk_[Rk_.dataset == d] for d in dss}
    boots = {p_: [] for p_ in PAIRS4}
    for _ in range(1000):
        B = pd.concat([groups[d] for d in rng.choice(dss, len(dss))])
        for p_ in PAIRS4:
            boots[p_].append(spearmanr(B[p_[0]], B[p_[1]], nan_policy="omit")[0])
    for p_ in PAIRS4:
        r_ = spearmanr(Rk_[p_[0]], Rk_[p_[1]], nan_policy="omit")[0]
        lo, hi = np.nanpercentile(boots[p_], [2.5, 97.5])
        rows.append(dict(set=lab, pair=f"{p_[0]}--{p_[1]}", rho=r_, lo=lo, hi=hi))
        k = f"{p_[0]}{p_[1]}"
        mac(f"Anc{lab}{k}", r_); mac(f"Anc{lab}{k}Lo", lo); mac(f"Anc{lab}{k}Hi", hi)
keepnd = ORDL
plf = pd.read_csv(C.RESULTS / "powerlaw_fits.csv"); plf = plf[plf.algo.isin(keepnd)].copy()
plf["ar"] = plf.groupby("dataset").alpha.rank(ascending=False)
Jn = plf.merge(P.ranks(Hd[Hd.algo.isin(keepnd)]), on=["dataset", "algo"])
for c in ["SE", "STAB", "REP", "CMI", "MEM"]:
    mac(f"AncAlpha{c}", spearmanr(Jn.ar, Jn[c], nan_policy="omit")[0])
AN = pd.DataFrame(rows); AN.to_csv(C.RESULTS / "anchor_sensitivity.csv", index=False)
Wn = AN.pivot(index="pair", columns="set", values=["rho", "lo", "hi"])
with open(T / "tab_anchor.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\n & \\multicolumn{2}{c}{all %d learners} & \\multicolumn{2}{c}{%d ordinary learners}\\\\" % (Hd.algo.nunique(), len(ORDL)) +
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nPair & $\\rho$ & 95\\% CI & $\\rho$ & 95\\% CI\\\\\\midrule\n")
    for p_ in [f"{a}--{b}" for a, b in PAIRS4]:
        r = Wn.loc[p_]
        f.write(f"{p_} & {r[('rho','all')]:+.2f} & [{r[('lo','all')]:+.2f}, {r[('hi','all')]:+.2f}] & "
                f"{r[('rho','nonDP')]:+.2f} & [{r[('lo','nonDP')]:+.2f}, {r[('hi','nonDP')]:+.2f}]\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")

with open(T / "macros_v5.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v5.json", "w"), indent=1)
print(len(MAC), "v5 macros"); print(json.dumps(MAC, indent=0))
