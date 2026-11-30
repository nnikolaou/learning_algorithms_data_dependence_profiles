"""Iteration-0.6 analyses: data dependency of search-tuned learners (results_rs/), prequential comparison of
frozen / retrained batch learners and streaming learners under drift, DP anchors on multi-class data.
Writes figures, tables and build/generated/macros_v6.tex."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from ddprof import config as C, profiles as P

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}


def mac(name, val, fmt="{:.2f}"):
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


VAR = {"default": "default", "tuned": "grid", "rsn8": "RS 8 configs", "rs0.3": "RS 0.3 s"}
VW = {"default": "Def", "tuned": "Grid", "rsn8": "RSn", "rs0.3": "RSt"}

# ================================================================== 1. dependency of search-tuned learners
RR = C.ROOT / "results_rs" / "tier1"
st, rp, rr = P._read(RR / "stability_*.csv"), P._read(RR / "replicability_*.csv"), P._read(RR / "rerun_*.csv")
if len(st) and len(rr):
    S = st.groupby(["dataset", "algo"]).flip.mean().rename("flip").reset_index()
    S = S.merge(rp, on=["dataset", "algo"]).merge(rr, on=["dataset", "algo"])
    S["base"] = S.algo.str.split("@").str[0]; S["var"] = S.algo.str.split("@").str[1].fillna("default")
    S["disagree"] = 1 - S.agree_shared; S["seedonly"] = 1 - S.agree_seed_only
    S.to_csv(C.RESULTS / "tuned_dependency.csv", index=False)
    M = S.groupby(["base", "var"])[["flip", "disagree", "seedonly", "rerun_disagree"]].median().reset_index()
    piv = {m: M.pivot(index="base", columns="var", values=m)[list(VAR)] for m in ["flip", "disagree", "seedonly", "rerun_disagree"]}
    with open(T / "tab_tuned_dependency.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * 12 + "}\\toprule\n & \\multicolumn{4}{c}{replace-one flip rate} & \\multicolumn{4}{c}{seed-only disagreement}"
                " & \\multicolumn{4}{c}{same-seed rerun disagreement}\\\\\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-13}\n"
                "Learner & def. & grid & RS-8 & RS-0.3s & def. & grid & RS-8 & RS-0.3s & def. & grid & RS-8 & RS-0.3s\\\\\\midrule\n")
        for b in piv["flip"].index:
            cells = [f"{piv[m].loc[b, v]:.3f}" for m in ["flip", "seedonly", "rerun_disagree"] for v in VAR]
            f.write(tex(b) + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    # paired comparisons over (dataset, base)
    W = S.pivot_table(index=["dataset", "base"], columns="var", values=["flip", "seedonly", "rerun_disagree", "disagree"])
    for m, k in [("flip", "Flip"), ("seedonly", "Seed"), ("disagree", "Dis")]:
        for v in ["tuned", "rsn8", "rs0.3"]:
            mac(f"{k}Up{VW[v]}", 100 * float((W[(m, v)] > W[(m, "default")] + 1e-12).mean()), "{:.0f}")
            mac(f"{k}Ratio{VW[v]}", float((W[(m, v)] / W[(m, "default")].clip(lower=1e-4)).median()), "{:.1f}")
        mac(f"{k}MedDef", float(W[(m, "default")].median()), "{:.3f}")
        for v in ["tuned", "rsn8", "rs0.3"]:
            mac(f"{k}Med{VW[v]}", float(W[(m, v)].median()), "{:.3f}")
    rer = W["rerun_disagree"]
    mac("RerunPosRSt", int((rer["rs0.3"] > 0).sum()), "{}"); mac("RerunPosRSn", int((rer["rsn8"] > 0).sum()), "{}")
    mac("RerunPosDef", int((rer["default"] > 0).sum()), "{}"); mac("RerunPosGrid", int((rer["tuned"] > 0).sum()), "{}")
    mac("RerunN", len(rer), "{}"); mac("RerunMaxRSt", float(rer["rs0.3"].max()), "{:.3f}")
    mac("RerunMaxAlgo", rer["rs0.3"].idxmax()[1])
    mac("RSnFlipVsGrid", 100 * float((W[("flip", "rsn8")] > W[("flip", "tuned")]).mean()), "{:.0f}")
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    order = list(piv["flip"].index)
    x = np.arange(len(order)); w = 0.2
    cols = {"default": "#BBBBBB", "tuned": "#4C78A8", "rsn8": "#F58518", "rs0.3": "#54A24B"}
    for ax, m, ttl in zip(axs, ["flip", "seedonly", "rerun_disagree"], ["replace-one flip rate", "seed-only disagreement", "same-seed rerun disagreement"]):
        for j, v in enumerate(VAR):
            ax.bar(x + (j - 1.5) * w, piv[m].loc[order, v], w, color=cols[v], label=VAR[v])
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=70, ha="right", fontsize=6); ax.set_title(ttl)
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(F / "fig_tuned_dependency.pdf"); plt.close(fig)

# ================================================================== 2. prequential comparison
sm = P._read(C.RESULTS / "tier1" / "stream_*.csv")
if len(sm):
    sm = sm[sm.dataset.isin(["elec", "airlines", "covtype"]) & sm["mode"].isin(["frozen", "retrain", "stream"])]   # v0.4-0.9 design; see make_figures_v10.py
if len(sm):
    sm.to_csv(C.RESULTS / "stream_all.csv", index=False)
    piv = sm.pivot_table(index="algo", columns=["dataset", "mode"], values="acc")
    batch = sorted(sm[sm["mode"] == "frozen"].algo.unique()); river = sorted(sm[sm["mode"] == "stream"].algo.unique())
    G = sm[sm["mode"].isin(["frozen", "retrain"])].pivot_table(index=["dataset", "algo"], columns="mode", values="acc")
    G["gain"] = G.retrain - G.frozen
    mac("RetrainGainMed", 100 * float(G.gain.median()), "{:+.1f}"); mac("RetrainHelps", 100 * float((G.gain > 0).mean()), "{:.0f}")
    for ds, g in G.groupby(level=0):
        mac(f"RetrainGain{ds}", 100 * float(g.gain.median()), "{:+.1f}")
    best_rows = []
    for ds, g in sm.groupby("dataset"):
        g = g.assign(lbl=g.algo + " (" + g["mode"] + ")").sort_values("acc", ascending=False)
        bb = g[g["mode"] == "retrain"].iloc[0]; bf = g[g["mode"] == "frozen"].iloc[0]
        bs = g[g["mode"] == "stream"].sort_values("acc", ascending=False).iloc[0]
        best_rows.append(dict(dataset=ds, best=g.lbl.iloc[0], best_acc=g.acc.iloc[0], best_frozen=bf.algo, frozen_acc=bf.acc,
                              best_retrain=bb.algo, retrain_acc=bb.acc, best_stream=bs.algo, stream_acc=bs.acc))
        mac(f"StreamBest{ds}", g.lbl.iloc[0].replace("(", "[").replace(")", "]"))
        mac(f"StreamARFvsRetrain{ds}", 100 * float(g[(g.algo == "ARF")].acc.iloc[0] - bb.acc), "{:+.1f}")
        mac(f"StreamBestRetrain{ds}", bb.algo); mac(f"StreamBestRetrainAcc{ds}", 100 * float(bb.acc), "{:.1f}")
        mac(f"StreamARFAcc{ds}", 100 * float(g[g.algo == "ARF"].acc.iloc[0]), "{:.1f}")
    BR = pd.DataFrame(best_rows); BR.to_csv(C.RESULTS / "stream_best.csv", index=False)
    dss = sorted(sm.dataset.unique())
    with open(T / "tab_stream.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "rr" * len(dss) + "}\\toprule\n & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{tex(d)}}}" for d in dss)
                + "\\\\\n" + "".join(f"\\cmidrule(lr){{{2 + 2*i}-{3 + 2*i}}}" for i in range(len(dss))) + "\nLearner" + " & frozen & retrain" * len(dss) + "\\\\\\midrule\n")
        order = sorted(batch, key=lambda a: -np.nanmean([piv.get((d, "retrain"), pd.Series(dtype=float)).get(a, np.nan) for d in dss]))
        for a in order:
            f.write(tex(a) + "".join(f" & {piv.loc[a, (d, 'frozen')]:.3f} & {piv.loc[a, (d, 'retrain')]:.3f}" for d in dss) + "\\\\\n")
        f.write("\\midrule\n")
        for a in river:
            f.write(tex(a) + " (test-then-train)" + "".join(f" & \\multicolumn{{2}}{{c}}{{{piv.loc[a, (d, 'stream')]:.3f}}}" for d in dss) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    # does profile predict adaptivity? retrain gain rank vs main-profile ranks on these datasets
    R = P.load_all(); H = P.headline_table(R); Rk = P.ranks(H[H.scenario == "default"])
    Gr = G.reset_index(); Gr["gr"] = Gr.groupby("dataset").gain.rank(ascending=False)
    Jg = Gr.merge(Rk, on=["dataset", "algo"])
    for c in ["ACC", "STAB", "MEM", "CMI", "SE"]:
        mac(f"RetrainRho{c}", spearmanr(Jg.gr, Jg[c], nan_policy="omit")[0])
    mac("RetrainNcells", len(Jg), "{}")
    # chunk-wise curves figure
    fig, axs = plt.subplots(1, len(dss), figsize=(7.2, 2.4), sharey=False)
    for ax, d in zip(np.atleast_1d(axs), dss):
        g = sm[sm.dataset == d]
        show = [(BR[BR.dataset == d].best_retrain.iloc[0], "retrain", "#4C78A8", "-"),
                (BR[BR.dataset == d].best_retrain.iloc[0], "frozen", "#4C78A8", ":"), ("ARF", "stream", "#54A24B", "-"),
                ("HT", "stream", "#B279A2", "--")]
        for a, mo, col, ls in show:
            r = g[(g.algo == a) & (g["mode"] == mo)]
            if len(r):
                ch = [float(v) for v in r.chunks.iloc[0].split(";")]
                ax.plot(np.arange(len(ch)) * 500, ch, color=col, ls=ls, lw=1.2, label=f"{a} ({mo})")
        ax.set_title(d); ax.set_xlabel("position in future segment")
        ax.legend(fontsize=5.5, frameon=False)
    np.atleast_1d(axs)[0].set_ylabel("accuracy per 500-point chunk")
    fig.tight_layout(); fig.savefig(F / "fig_stream.pdf"); plt.close(fig)

# ================================================================== 3. DP anchors on multi-class data
RM = P.load_all(results=C.ROOT / "results_mc")
Hm = P.headline_table(RM); Hm = Hm[Hm.scenario == "default"]
if Hm.algo.str.startswith("DP").any():
    out = {}
    from ddprof.algorithms import FAMILY
    for lab, keep in [("all", list(Hm.algo.unique())), ("nonDP", [a for a in Hm.algo.unique() if not a.startswith("DP") and FAMILY.get(a) != "noise"])]:
        Rm = P.ranks(Hm[Hm.algo.isin(keep)])
        for a, b in [("SE", "REP"), ("SE", "MEM"), ("SE", "CMI"), ("SE", "STAB"), ("SE", "COMP"), ("CMI", "MEM"), ("STAB", "REP")]:
            v = spearmanr(Rm[a], Rm[b], nan_policy="omit")[0]; out[(lab, f"{a}--{b}")] = v
            mac(f"MCA{lab}{a}{b}", v)
        mac(f"MCAN{lab}", len(keep), "{}")
    T3 = pd.Series(out).unstack(0); T3.to_csv(C.RESULTS / "multiclass_anchor.csv")
    with open(T / "tab_mc_anchor.tex", "w") as f:
        f.write("\\begin{tabular}{lrr}\\toprule\nPair & all learners (%d) & ordinary learners (%d)\\\\\\midrule\n" % (MAC["MCANall"] and int(MAC["MCANall"]), int(MAC["MCANnonDP"])))
        for pr, r in T3.iterrows():
            f.write(f"{pr} & {r['all']:+.2f} & {r['nonDP']:+.2f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    V = P.rank_vectors(P.ranks(Hm))
    for a in [x for x in ["DP-MLP(e=1)", "DP-MLP(e=8)", "SGD-MLP", "DP-LR(e=1)", "DP-LR(e=8)"] if x in V.index]:
        k = a.replace("(e=1)", "one").replace("(e=8)", "eight").replace("-", "")
        mac(f"MCV{k}SE", V.loc[a, "SE"], "{:.1f}"); mac(f"MCV{k}CMI", V.loc[a, "CMI"], "{:.1f}"); mac(f"MCV{k}MIA", V.loc[a, "MIA"], "{:.1f}")
    ss = Hm.dropna(subset=["lira_eps_lb"])
    mac("MCDPMLPoneEps", float(ss[ss.algo == "DP-MLP(e=1)"].lira_eps_lb.max())); mac("MCDPMLPeightEps", float(ss[ss.algo == "DP-MLP(e=8)"].lira_eps_lb.max()))
    mac("MCSGDMLPEps", float(ss[ss.algo == "SGD-MLP"].lira_eps_lb.max()))
    if (ss.algo == "DP-LR(e=1)").any():
        mac("MCDPLRoneEps", float(ss[ss.algo == "DP-LR(e=1)"].lira_eps_lb.max())); mac("MCDPLReightEps", float(ss[ss.algo == "DP-LR(e=8)"].lira_eps_lb.max()))
    mac("MCNAnchors", int(Hm.algo.str.startswith("DP").groupby(Hm.algo).first().sum()), "{}")
    mac("MCNAlgosAll", Hm.algo.nunique(), "{}")

with open(T / "macros_v6.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v6.json", "w"), indent=1)
print(len(MAC), "v6 macros"); print(json.dumps(MAC, indent=0))
