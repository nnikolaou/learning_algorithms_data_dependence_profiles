"""Iteration-0.10 analyses: why pooling masks some proxies but not others (raw group medians vs n),
noise-to-signal analogues for output perturbation and label randomisation, an expanded drift study
(twelve streams of three kinds, three retraining windows) and an expanded tuning study (eight datasets,
tier-1 and tier-2 dependency of tuned learners, tuning gains). Writes figures, tables and
build/generated/macros_v10.tex."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, wilcoxon, binomtest
from ddprof import config as C, profiles as P
from ddprof.algorithms import FAMILY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}
_DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety").replace(".", "p")
    name = "".join(_DIG.get(ch, ch) for ch in name if ch.isalnum())      # TeX control words: letters only
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("~", r"$\sim$").replace("&", r"\&").replace("%", r"\%")


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
algos = list(Hd.algo.unique())
DP = [a for a in algos if a.startswith("DP")]
NOISE = [a for a in algos if FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOISE]

# ================================================================== 1. which proxies does pooling mask, and why?
NS = P._read(C.ROOT / "results_nsweep" / "tier2_scaling" / "summary_*.csv")
if len(NS):
    dsw = sorted(NS.dataset.unique())
    base = Hd[Hd.dataset.isin(dsw)][["dataset", "algo", "mem_mean", "fcmi_mean", "lira_adv"]].assign(n=C.N0)
    if (NS.n == C.N0).any():          # same-K n0 = 200 point available
        base = base.iloc[0:0]
    S = pd.concat([base, NS[["dataset", "algo", "n", "mem_mean", "fcmi_mean", "lira_adv"]]], ignore_index=True)
    S["grp"] = np.where(S.algo.isin(DP), "DP", np.where(S.algo.isin(NOISE), "noise", "ord"))
    rows = []
    for n, g in S.groupby("n"):
        for m, lab in [("mem_mean", "MEM"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA")]:
            # per dataset: median over DP learners / median over ordinary learners, then median over datasets
            r = []
            for ds, h in g.groupby("dataset"):
                o = h[h.grp == "ord"][m].median(); d = h[h.grp == "DP"][m].median()
                if o > 1e-4:
                    r.append(max(d, 0) / o)
            rows.append(dict(n=n, proxy=lab, ratio=float(np.median(r))))
            mac(f"Ratio{lab}{n}", float(np.median(r)))
    RT = pd.DataFrame(rows); RT.to_csv(C.RESULTS / "nsweep_group_ratios.csv", index=False)
    with open(T / "tab_group_ratios.tex", "w") as f:
        ns = sorted(RT.n.unique())
        f.write("\\begin{tabular}{l" + "r" * len(ns) + "}\\toprule\nProxy & " + " & ".join(f"$n_0{{=}}{n}$" for n in ns) + "\\\\\\midrule\n")
        for lab, nm in [("MEM", "memorisation"), ("CMI", "f-CMI"), ("MIA", "LiRA advantage")]:
            f.write(nm + " & " + " & ".join(f"{RT[(RT.n == n) & (RT.proxy == lab)].ratio.iloc[0]:.2f}" for n in ns) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 2. noise-to-signal analogues
NSR = pd.read_csv(C.ROOT / "results_dial" / "nsr.csv")
RD = P.load_all(results=C.ROOT / "results_dial")
lc, maj = RD["lc"], RD["maj"]
rows = []
for (ds, al), g in lc[(lc.noise == 0) & lc.algo.str.startswith("DP-LR(e=")].groupby(["dataset", "algo"]):
    b = maj[maj.dataset == ds].acc.mean()
    m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy()
    gain = a.max() - b
    rows.append(dict(dataset=ds, algo=al, N90=P._loginterp_n(ns, a, b + 0.9 * gain) if gain > 0.01 else ns[-1]))
DL = pd.DataFrame(rows).merge(RD["ss"][["dataset", "algo", "mem_mean"]], on=["dataset", "algo"], how="left")
DL = DL.merge(NSR.groupby(["dataset", "algo"]).nsr.median().reset_index(), on=["dataset", "algo"], how="inner")
for m in ["N90", "mem_mean"]:
    rs = [spearmanr(np.log10(g.nsr), g[m])[0] for _, g in DL.groupby("dataset") if g[m].nunique() > 1]
    mac(f"DPLRnsrRho{m.replace('_', '')}", float(np.nanmedian(rs)))
for e in ["1", "8"]:
    mac(f"DPLRnsr{e}", float(DL[DL.algo == f"DP-LR(e={e})"].nsr.median()), "{:.2f}")
mac("DPLRnsrNDatasets", DL.dataset.nunique(), "{}")
# label randomised response: binary flip probability p = 1/(1+e^eps); effective sample factor (1-2p)^2
p = 1 / (1 + np.e)
mac("RRflip", p, "{:.2f}"); mac("RRpredFactor", 1 / (1 - 2 * p) ** 2, "{:.1f}")
r = (Hd[Hd.algo == "RR-LR"].set_index("dataset").N90 / Hd[Hd.algo == "LR"].set_index("dataset").N90).dropna()
mac("RRobsFactor", float(r.median()), "{:.1f}")
mac("RRobsFactorQone", float(r.quantile(0.25)), "{:.1f}"); mac("RRobsFactorQthree", float(r.quantile(0.75)), "{:.1f}")

# ================================================================== 3. drift: twelve streams of three kinds
KIND = {"elec": "real", "airlines": "real", "covtype": "real", "weather": "real",
        "sea_a": "synthetic", "agr_a": "synthetic", "sea_g": "synthetic", "agr_g": "synthetic",
        "magic~pc1": "shift", "adult~pc1": "shift", "phoneme~pc1": "shift", "spambase~pc1": "shift"}
dr = P._read(C.RESULTS / "tier1" / "drift_*.csv")
sm = P._read(C.RESULTS / "tier1" / "stream_*.csv")
dr = dr[dr.dataset.isin(KIND)]; sm = sm[sm.dataset.isin(KIND)]
if len(dr) and len(sm):
    dr["kind"] = dr.dataset.map(KIND); sm["kind"] = sm.dataset.map(KIND)
    dr["loss"] = dr.acc_iid - dr.acc_future
    rnd = dr[(dr["mode"] == "random") & (dr.n == 1024)].groupby(["kind", "dataset", "algo"])[["loss", "acc_iid"]].mean().reset_index()
    mac("DriftNStreams", rnd.dataset.nunique(), "{}")
    for k, g in rnd.groupby("kind"):
        mac(f"DriftLoss{k}", 100 * float(g.loss.median()), "{:.1f}")
        rs = [spearmanr(h.acc_iid, h.loss)[0] for _, h in g.groupby("dataset")]
        mac(f"DriftRhoAcc{k}", float(np.median(rs)))
    rs = [spearmanr(h.acc_iid, h.loss)[0] for _, h in rnd.groupby("dataset")]
    mac("DriftRhoAccAll", float(np.median(rs))); mac("DriftRhoAccPos", int(sum(np.array(rs) > 0)), "{}")
    # recent window vs random sample of the past (n = 1024)
    rec = dr[dr.n == 1024].pivot_table(index=["kind", "dataset", "algo"], columns="mode", values="acc_future").reset_index()
    rec["gain"] = rec.recent - rec.random
    for k, g in rec.groupby("kind"):
        mac(f"RecentGain{k}", 100 * float(g.gain.median()), "{:+.1f}")
    # retraining policies (prequential)
    batch = sm[sm["mode"].str.startswith("retrain") | (sm["mode"] == "frozen")]
    G = batch.pivot_table(index=["kind", "dataset", "algo"], columns="mode", values="acc").reset_index()
    wins = [c for c in ["retrain256", "retrain", "retrain4096"] if c in G]
    for w in wins:
        G[f"gain_{w}"] = G[w] - G.frozen
    G["best_w"] = G[wins].idxmax(axis=1)
    rows = []
    for k, g in G.groupby("kind"):
        row = dict(kind=k, streams=g.dataset.nunique())
        for w in wins:
            row[w] = 100 * float(g[f"gain_{w}"].median())
            mac(f"Retrain{k}{w.replace('retrain', 'W') if w != 'retrain' else 'Wonek'}", row[w], "{:+.1f}")
        row["share_best"] = {w: float((g.best_w == w).mean()) for w in wins}
        rows.append(row)
    G.to_csv(C.RESULTS / "drift_retrain_policies.csv", index=False)
    mac("RetrainAllGain", 100 * float(G["gain_retrain"].median()), "{:+.1f}")
    mac("RetrainAllHelps", 100 * float((G["gain_retrain"] > 0).mean()), "{:.0f}")
    # best overall per stream: river vs retrained batch learner
    rv = sm[sm["mode"] == "stream"].groupby("dataset").acc.max()
    bb = sm[sm["mode"].str.startswith("retrain")].groupby("dataset").acc.max()
    fz = sm[sm["mode"] == "frozen"].groupby("dataset").acc.max()
    mac("RiverBeatsRetrain", int((rv > bb).sum()), "{}")
    mac("RiverMinusRetrainMed", 100 * float((rv - bb).median()), "{:+.1f}")
    mac("BestRetrainMinusBestFrozen", 100 * float((bb - fz).median()), "{:+.1f}")
    # does a learner's dependency profile predict drift loss or retraining gain?
    V = P.rank_vectors(P.ranks(Hd))
    dep = V[["STAB", "REP", "CMI", "MEM"]].mean(axis=1)
    cor = []
    for ds, g in rnd.groupby("dataset"):
        g = g[g.algo.isin(dep.index)]
        cor.append(dict(dataset=ds, loss=spearmanr(dep.loc[g.algo], g.loss)[0]))
    for ds, g in G.groupby("dataset"):
        g = g[g.algo.isin(dep.index)]
        cor.append(dict(dataset=ds, gain=spearmanr(dep.loc[g.algo], g.gain_retrain)[0]))
    CR = pd.DataFrame(cor).groupby("dataset").first()
    mac("DepDriftLossRho", float(CR.loss.median())); mac("DepRetrainGainRho", float(CR.gain.median()))
    mac("DepDriftLossPos", int((CR.loss > 0).sum()), "{}"); mac("DepRetrainGainPos", int((CR.gain > 0).sum()), "{}")
    # table per stream
    with open(T / "tab_drift12.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrrrl}\\toprule\nStream & kind & drift loss & recent$-$random & \\multicolumn{3}{c}{retraining gain, window} & River$-$retrain & best\\\\\n"
                "\\cmidrule(lr){5-7} & & & & 256 & 1024 & 4096 & & \\\\\\midrule\n")
        for k in ["real", "synthetic", "shift"]:
            for ds in sorted(G[G.kind == k].dataset.unique()):
                g = G[G.dataset == ds]; l = rnd[rnd.dataset == ds].loss.median(); rg = rec[rec.dataset == ds].gain.median()
                best = sm[sm.dataset == ds].sort_values("acc", ascending=False).iloc[0]
                f.write(f"{tex(ds)} & {k} & {100 * l:.1f} & {100 * rg:+.1f} & " + " & ".join(f"{100 * g[f'gain_{w}'].median():+.1f}" for w in wins)
                        + f" & {100 * (rv[ds] - bb[ds]):+.1f} & {tex(best.algo)} [{best['mode'].replace('retrain', 'r')}]\\\\\n")
            f.write("\\midrule\n" if k != "shift" else "")
        f.write("\\bottomrule\\end{tabular}\n")
    # figure: retraining gain by window and stream kind
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4))
    cols = {"real": "#1565C0", "synthetic": "#7F7F7F", "shift": "#C62828"}
    for k, g in G.groupby("kind"):
        axs[0].plot([{"retrain256": 256, "retrain": 1024, "retrain4096": 4096}[w] for w in wins], [100 * g[f"gain_{w}"].median() for w in wins], marker="o", ms=3, color=cols[k], label=k)
    axs[0].set_xscale("log"); axs[0].set_xticks([256, 1024, 4096]); axs[0].set_xticklabels(["256", "1024", "4096"])
    axs[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].axhline(0, color="k", lw=0.5); axs[0].set_xlabel("retraining window"); axs[0].set_ylabel("median gain over frozen (points)")
    axs[0].legend(fontsize=6, frameon=False)
    for k, g in rnd.groupby("kind"):
        axs[1].scatter(100 * g.acc_iid, 100 * g.loss, s=4, alpha=0.5, color=cols[k], label=k)
    axs[1].set_xlabel("i.i.d. accuracy (%)"); axs[1].set_ylabel("drift loss (points)")
    fig.suptitle("Drift on twelve streams of three kinds: retraining helps on every kind; a 1024-point window is a good default", fontsize=8, y=1.03)
    fig.tight_layout(); fig.savefig(F / "fig_drift12.pdf"); plt.close(fig)

# ================================================================== 4. tuning: eight datasets
VAR = {"": "default", "@tuned": "grid (4 configs)", "@rsn8": "random search (8 configs)", "@rs0.3": "random search (0.3 s)"}
def _variant(a):
    for v in ["@tuned", "@rsn8", "@rs0.3", "@rs3"]:
        if a.endswith(v):
            return a[:-len(v)], v
    return a, ""
dep = []
for root in ["results_rs", "results_tune10"]:
    for meas in ["stability", "replicability", "rerun"]:
        d = P._read(C.ROOT / root / "tier1" / f"{meas}_*.csv")
        if len(d):
            if meas == "stability":
                d = d.groupby(["dataset", "algo"]).flip.mean().reset_index()
            elif meas == "replicability":
                d = d.assign(disagree=1 - d.agree_shared, seed_dis=1 - d.agree_seed_only)[["dataset", "algo", "disagree", "seed_dis"]]
            else:
                d = d[["dataset", "algo", "rerun_disagree"]]
            dep.append(d.assign(meas=meas))
if dep:
    D = None
    for meas in ["stability", "replicability", "rerun"]:
        x = pd.concat([d for d in dep if d.meas.iloc[0] == meas]).drop(columns="meas").drop_duplicates(["dataset", "algo"], keep="last")
        D = x if D is None else D.merge(x, on=["dataset", "algo"], how="outer")
    D["base"], D["var"] = zip(*D.algo.map(_variant))
    mac("TuneNDatasets", D.dataset.nunique(), "{}"); mac("TuneNLearners", D.base.nunique(), "{}")
    rows = []
    for v, nm in VAR.items():
        g = D[D["var"] == v]
        rows.append(dict(var=nm, flip=g.flip.median(), disagree=g.disagree.median(), seed_dis=g.seed_dis.median(), rerun=g.rerun_disagree.median()))
        k = {"": "Def", "@tuned": "Grid", "@rsn8": "RSn", "@rs0.3": "RSb"}[v]
        mac(f"TuneFlip{k}", float(g.flip.median()), "{:.3f}"); mac(f"TuneDis{k}", float(g.disagree.median()), "{:.3f}")
        mac(f"TuneSeedDis{k}", float(g.seed_dis.median()), "{:.3f}")
        if v:
            pr = D[D["var"] == ""].set_index(["dataset", "base"])[["flip", "disagree"]].join(
                g.set_index(["dataset", "base"])[["flip", "disagree"]], rsuffix="_t").dropna()
            up = (pr.flip_t > pr.flip).mean(); mac(f"TuneFlipUp{k}", 100 * float(up), "{:.0f}")
            pv_ = float(wilcoxon(pr.flip_t, pr.flip).pvalue); e_ = int(np.floor(np.log10(pv_)))
            MAC[f"TuneFlipP{k}"] = f"{pv_ / 10 ** e_:.0f}\\times10^{{{e_}}}"
            mac(f"TuneDisUp{k}", 100 * float((pr.disagree_t > pr.disagree).mean()), "{:.0f}")
            mac(f"TuneNPairs{k}", len(pr), "{}")
    TD = pd.DataFrame(rows); TD.to_csv(C.RESULTS / "tuning_dependency8.csv", index=False)
    with open(T / "tab_tuning8.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrr}\\toprule\nVariant & flip rate & disagreement (shared seed) & seed-only disagreement & same-seed rerun\\\\\\midrule\n")
        for _, r in TD.iterrows():
            f.write(f"{r['var']} & {r.flip:.3f} & {r.disagree:.3f} & {r.seed_dis:.3f} & {r.rerun:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
# tuning gains at n = 128 and 1024 (default learning curves from the main study)
lcs = [P._read(C.ROOT / r / "tier1" / "lc_*.csv") for r in ["results_rs", "results_tune10"]] + [R["lc"][R["lc"].algo.str.endswith("@tuned")]]
L = pd.concat([x for x in lcs if len(x)], ignore_index=True)
L = L[(L.noise == 0) & L.n.isin([128, 1024])][["dataset", "algo", "n", "rep", "acc"]]
L["base"], L["var"] = zip(*L.algo.map(_variant))
Ld = R["lc"][(R["lc"].noise == 0) & R["lc"].n.isin([128, 1024]) & ~R["lc"].algo.str.contains("@")]
Ld = Ld.groupby(["dataset", "algo", "n"]).acc.mean().rename("acc_def").reset_index().rename(columns={"algo": "base"})
Lg = L.groupby(["dataset", "base", "var", "n"]).acc.mean().reset_index().merge(Ld, on=["dataset", "base", "n"])
Lg["gain"] = 100 * (Lg.acc - Lg.acc_def)
Lg.to_csv(C.RESULTS / "tuning_gains8.csv", index=False)
mac("GainNDatasets", Lg.dataset.nunique(), "{}")
with open(T / "tab_tuning_gains8.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\n & \\multicolumn{2}{c}{$n=128$} & \\multicolumn{2}{c}{$n=1024$}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Variant & median gain & worse than default & median gain & worse than default\\\\\\midrule\n")
    for v, nm in [("@tuned", "grid (4 configs)"), ("@rs0.3", "random search (0.3 s)"), ("@rs3", "random search (3 s)")]:
        cells = []
        for n in (128, 1024):
            g = Lg[(Lg["var"] == v) & (Lg.n == n)]
            cells += [f"{g.gain.median():+.1f}", f"{100 * (g.gain < 0).mean():.0f}\\%"]
            k = {"@tuned": "Grid", "@rs0.3": "RSb", "@rs3": "RSbig"}[v]
            mac(f"Gain{k}{n}", float(g.gain.median()), "{:+.1f}"); mac(f"Worse{k}{n}", 100 * float((g.gain < 0).mean()), "{:.0f}")
        f.write(nm + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# tier 2 of tuned learners
T2 = P._read(C.ROOT / "results_tune10" / "tier2" / "summary_*.csv")
if False and len(T2):      # superseded by make_figures_v11.py (eight datasets)
    T2["base"], T2["var"] = zip(*T2.algo.map(_variant))
    pv = T2.pivot_table(index=["dataset", "base"], columns="var", values=["mem_mean", "fcmi_mean", "lira_adv"]).dropna()
    for m, k in [("mem_mean", "Mem"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA")]:
        d = pv[(m, "@tuned")] - pv[(m, "")]
        mac(f"TTwo{k}Up", 100 * float((d > 0).mean()), "{:.0f}"); mac(f"TTwo{k}Med", float(d.median()), "{:+.3f}")
    mac("TTwoNPairs", len(pv), "{}"); mac("TTwoNDatasets", T2.dataset.nunique(), "{}")

with open(C.ROOT / "build" / "generated" / "macros_v10.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v10.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
