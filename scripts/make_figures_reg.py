"""Iteration-0.15: all regression analyses (results_reg*/). Mirrors the classification analyses: profiles and
headline table, agreement between proxies, learner-set (two-routes) test, capacity / privacy / noise / neural dials,
noise-to-signal and inflation, sample-size sweep, theory checks, unlearning cost, tuning, drift, data conditions,
compute, reliability, n0 = 1000 replication, effect sizes and the comparison with classification.
Writes figures, tables (tab_reg_*) and build/generated/macros_reg.tex (macros prefixed Rg)."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.stats import spearmanr, kendalltau, wilcoxon
from ddprof import config as C, profiles as P, regression as RG

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}
_DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))
ROOT = C.ROOT


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety")
    name = "Rg" + "".join(_DIG.get(ch, ch) for ch in name if ch.isalnum())
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("~", r"$\sim$").replace("&", r"\&").replace("%", r"\%")


def rk(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = out.groupby("dataset")[c].rank()
    return out


def boot_rho(df, a, b, B=400, seed=0):
    dss = df.dataset.unique(); G = {d: df[df.dataset == d] for d in dss}; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        X = pd.concat([G[d] for d in rng.choice(dss, len(dss))]); bs.append(spearmanr(X[a], X[b], nan_policy="omit")[0])
    return spearmanr(df[a], df[b], nan_policy="omit")[0], *np.nanpercentile(bs, [2.5, 97.5])


def lc_n90(lc, maj, filt=None):
    rows = []
    lc = lc[lc.noise == 0]
    if filt is not None:
        lc = lc[lc.algo.map(filt)]
    for (ds, al), g in lc.groupby(["dataset", "algo"]):
        m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy(); gain = a.max()
        rows.append(dict(dataset=ds, algo=al, N90=P._loginterp_n(ns, a, 0.9 * gain) if gain > 0.01 else ns[-1], plateau=a.max()))
    return pd.DataFrame(rows)


MEAS = ["SE", "STAB", "REP", "COMP", "LBLN", "CMI", "MIA", "MEM", "FRAG"]
R = P.load_all(results=ROOT / "results_reg")
H = P.headline_table(R); Hd = H[H.scenario == "default"].copy()
algos = sorted(Hd.algo.unique())
DP = [a for a in algos if RG.FAMILY.get(a) == "private"]; NOI = [a for a in algos if RG.FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOI]
mac("NDatasets", Hd.dataset.nunique(), "{}"); mac("NAlgos", len(algos), "{}"); mac("NOrd", len(ORD), "{}"); mac("NDP", len(DP), "{}"); mac("NNoise", len(NOI), "{}")
U = P._read(ROOT / "results_reg" / "tier1" / "unlearning_*.csv")
if len(U):
    um = U[U.kind == "memorised"].groupby(["dataset", "algo"]).agg(UNL=("disagree", "mean"), forget=("self_change", "mean")).reset_index()
    ur = U[U.kind == "random"].groupby(["dataset", "algo"]).agg(UNLr=("disagree", "mean"), free=("free", "mean")).reset_index()
    Hd = Hd.merge(um, on=["dataset", "algo"], how="left").merge(ur, on=["dataset", "algo"], how="left")
MEASU = MEAS + (["UNL"] if "UNL" in Hd else [])

# ================================================================== 1. profiles, headline table, effect sizes
Rk = rk(Hd, MEASU + ["plateau"]); Rk["ACC"] = Hd.groupby("dataset").plateau.rank(ascending=False)
V = Rk.groupby("algo")[MEASU + ["ACC"]].mean(); V["overall"] = V[MEAS].mean(axis=1); V = V.sort_values("overall")
V.to_csv(C.RESULTS / "reg_rank_vectors.csv")
ordv = V[V.index.isin(ORD)]
mac("BestOrd", ordv.index[0]); mac("WorstOrd", ordv.index[-1]); mac("BestAll", V.index[0])
MED = Hd.groupby("algo")[["plateau", "N90", "flip", "disagree_shared", "fcmi_mean", "mem_mean", "lira_adv"] + (["UNL"] if "UNL" in Hd else [])].median()
with open(T / "tab_reg_headline.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrr}\\toprule\nLearner & $R^2$ (\\%) & N@90 & $|\\Delta f|$ ($10^{-2}\\sigma_y$) & RMS diff.\\ ($10^{-2}\\sigma_y$) & e-CMI (mnat) & MEM ($10^{-2}\\sigma_y^2$) & LiRA adv.\\ (\\%) & UNL ($10^{-2}\\sigma_y$)\\\\\\midrule\n")
    for a in V.index:
        m = MED.loc[a]; v = V.loc[a]
        f.write(tex(a) + f" & {100 * m.plateau:.1f} & {m.N90:.0f} ({v.SE:.0f}) & {100 * m.flip:.1f} ({v.STAB:.0f}) & {100 * m.disagree_shared:.1f} ({v.REP:.0f}) & "
                f"{1000 * m.fcmi_mean:.0f} ({v.CMI:.0f}) & {100 * m.mem_mean:.1f} ({v.MEM:.0f}) & {100 * m.lira_adv:.1f} ({v.MIA:.0f}) & "
                + (f"{100 * m.UNL:.2f} ({v.UNL:.0f})" if "UNL" in m else "--") + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# effect sizes
AXC = {"SE": "N90", "STAB": "flip", "REP": "disagree_shared", "COMP": "ratio", "LBLN": "ESL", "CMI": "fcmi_mean", "MIA": "lira_adv", "MEM": "mem_mean", "FRAG": "drop_auc"}
FL = {"N90": 1.0, "flip": 1e-3, "disagree_shared": 1e-3, "ratio": 1e-2, "ESL": 1e-2, "fcmi_mean": 5e-3, "lira_adv": 5e-3, "mem_mean": 5e-3, "drop_auc": 1e-3}
E = []
for ax, col in AXC.items():
    x = Hd[["dataset", "algo", col]].dropna().copy(); x[col] = x[col].clip(lower=0) + FL[col]
    x["l"] = np.log2(x[col] / x.groupby("dataset")[col].transform("median")); E.append(x.groupby("algo").l.median().rename(ax))
EF = pd.concat(E, axis=1); EF["overall"] = EF.mean(axis=1)
agree = [spearmanr(V.loc[EF.index, a], EF[a])[0] for a in MEAS]
mac("RawRankRhoMed", float(np.median(agree))); mac("RawRankRhoMin", float(np.min(agree)))
for a in MEAS:
    mac(f"Spread{a}", float(2 ** (EF[a].max() - EF[a].min())), "{:.0f}")
# radar
cols = MEAS; ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False); M = len(V)
show = [a for a in ["Ridge", "kNN", "SVR", "CART", "RF", "GBT", "MLP", "SGD-MLP", "DP-SSP(e=1)", "DP-RF(e=1)", "DP-MLP(e=1)", "LapLabel-Ridge"] if a in V.index]
fig, axs = plt.subplots(2, 6, figsize=(9, 3.4), subplot_kw=dict(polar=True))
med = (M - V[cols].median()) / (M - 1)
for ax, a in zip(axs.ravel(), show):
    s = ((M - V.loc[a, cols]) / (M - 1)).to_numpy(float)
    col = "#C62828" if a in DP else ("#1565C0" if a in NOI else "#2E7D32")
    ax.fill(np.r_[ang, ang[:1]], np.r_[s, s[:1]], alpha=0.25, color=col); ax.plot(np.r_[ang, ang[:1]], np.r_[s, s[:1]], lw=0.8, color=col)
    ax.plot(np.r_[ang, ang[:1]], np.r_[med, med[:1]], lw=0.5, color="grey")
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=5); ax.set_title(a, fontsize=7, pad=4)
fig.suptitle("Regression: rank profiles (outer = less data-dependent; grey = median learner; green ordinary, red DP, blue noise)", fontsize=7.5, y=1.02)
fig.tight_layout(); fig.savefig(F / "fig_reg_radar.pdf"); plt.close(fig)

# ================================================================== 2. agreement between proxies
Rr = Rk[MEASU].copy()
CR = Rr.corr(method="spearman")
four = [CR.loc[a, b] for a, b in itertools.combinations(["STAB", "REP", "CMI", "MEM"], 2)]
mac("ClusterFourMin", min(four)); mac("ClusterFourMax", max(four))
mac("RhoCMIMIA", CR.loc["CMI", "MIA"]); mac("RhoRepMIA", CR.loc["REP", "MIA"]); mac("RhoCOMPCMI", CR.loc["COMP", "CMI"])
mac("RhoCOMPSTAB", CR.loc["COMP", "STAB"]); mac("FragMaxAbs", float(CR.loc["FRAG"].drop("FRAG").abs().max()))
if "UNL" in CR:
    for c in ["STAB", "REP", "MEM", "CMI", "MIA", "FRAG"]:
        mac(f"UnlRho{c}", CR.loc["UNL", c])
ev = np.linalg.eigvalsh(Rr[MEAS].dropna().corr(method="spearman").to_numpy())[::-1]
mac("EigVarTwo", 100 * float(ev[:2].sum() / ev.sum()), "{:.0f}")
fig, ax = plt.subplots(figsize=(3.6, 3.2))
im = ax.imshow(CR.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r"); ax.set_xticks(range(len(CR))); ax.set_yticks(range(len(CR)))
ax.set_xticklabels(CR.columns, rotation=90, fontsize=6); ax.set_yticklabels(CR.index, fontsize=6)
for i in range(len(CR)):
    for j in range(len(CR)):
        ax.text(j, i, f"{CR.iloc[i, j]:.2f}", ha="center", va="center", fontsize=4.5)
ax.set_title("Regression: Spearman correlation of within-dataset ranks", fontsize=7)
fig.tight_layout(); fig.savefig(F / "fig_reg_corr.pdf"); plt.close(fig)

# ================================================================== 3. learner sets (two routes)
PAIRS = [("SE", "REP"), ("SE", "MEM"), ("SE", "CMI"), ("SE", "STAB"), ("SE", "COMP"), ("SE", "MIA")] + ([("SE", "UNL")] if "UNL" in Hd else [])
SETS = {"Ord": ORD, "OrdDP": ORD + DP, "OrdNoise": ORD + NOI, "All": algos}
rows = []
for lab, keep in SETS.items():
    sub = rk(Hd[Hd.algo.isin(keep)], [c for c in set(sum(PAIRS, ()))])
    for a, b in PAIRS:
        r, lo, hi = boot_rho(sub, a, b)
        rows.append(dict(set=lab, pair=f"{a}--{b}", rho=r, lo=lo, hi=hi)); mac(f"Set{lab}{a}{b}", r); mac(f"Set{lab}{a}{b}Lo", lo); mac(f"Set{lab}{a}{b}Hi", hi)
AS = pd.DataFrame(rows); AS.to_csv(C.RESULTS / "reg_sets.csv", index=False)
with open(T / "tab_reg_sets.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nPair & ordinary & + DP & + noise & all\\\\\\midrule\n")
    for p in AS.pair.unique():
        f.write(p + " & " + " & ".join(f"{r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]" for _, r in AS[AS.pair == p].set_index("set").loc[list(SETS)].iterrows()) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
eff = Hd.assign(g=np.where(Hd.algo.isin(DP), "Dp", np.where(Hd.algo.isin(NOI), "Noise", "Ord"))).groupby("g")[["N90", "mem_mean", "plateau"]].median()
for g, r in eff.iterrows():
    mac(f"Eff{g}Nninety", r.N90, "{:.0f}"); mac(f"Eff{g}Mem", 100 * r.mem_mean, "{:.1f}"); mac(f"Eff{g}Acc", 100 * r.plateau, "{:.1f}")

# ================================================================== 4. dials (capacity, privacy, noise, neural)
RD = P.load_all(results=ROOT / "results_reg_dial")
if len(RD["lc"]):
    D = lc_n90(RD["lc"], RD["maj"])
    D = D.merge(RD["stab"].groupby(["dataset", "algo"]).flip.mean().reset_index(), on=["dataset", "algo"], how="left")
    D = D.merge(RD["rep"].assign(dis=lambda x: 1 - x.agree_shared)[["dataset", "algo", "dis"]], on=["dataset", "algo"], how="left")
    D = D.merge(RD["ss"][["dataset", "algo", "mem_mean", "fcmi_mean", "lira_adv"]], on=["dataset", "algo"], how="left")
    ud = P._read(ROOT / "results_reg_dial" / "tier1" / "unlearning_*.csv")
    if len(ud):
        D = D.merge(ud[ud.kind == "memorised"].groupby(["dataset", "algo"]).disagree.mean().rename("UNL").reset_index(), on=["dataset", "algo"], how="left")

    def pos(a):
        if a.startswith("CART-d"):
            return "depth", 30.0 if a[6:] == "inf" else float(a[6:]), -1
        if a.startswith("DP-SSP"):
            return "eps", float(a.split("e=")[1].rstrip(")")), -1
        if a.startswith("Noisy-MLP(s="):
            return "noise", float(a.split("s=")[1].rstrip(")")), 1
        if a.startswith("MLP-h"):
            return ("width_wd" if a.endswith("-wd") else "width"), float(a[5:].split("-")[0]), -1
        if a.startswith("MLP-p"):
            return "dropout", float(a[5:]), 1
        return None, np.nan, 0
    D["dial"], D["val"], D["sign"] = zip(*D.algo.map(pos)); D = D.dropna(subset=["dial"])
    D.to_csv(C.RESULTS / "reg_dials.csv", index=False)
    mac("DialNDatasets", D[D.dial == "depth"].dataset.nunique(), "{}"); mac("NNNDatasets", D[D.dial == "dropout"].dataset.nunique(), "{}")
    K_ = {"depth": "Depth", "eps": "Eps", "noise": "Noise", "width": "Width", "width_wd": "WidthWd", "dropout": "Drop"}
    for dial, g in D.groupby("dial"):
        for m, mk in [("N90", "Nninety"), ("mem_mean", "Mem"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA"), ("flip", "Flip"), ("UNL", "Unl")]:
            if m in g:
                rs = [spearmanr(h.sign * h.val, h[m])[0] for _, h in g.groupby("dataset") if h[m].nunique() > 1]
                mac(f"Dial{K_[dial]}{mk}", float(np.nanmedian(rs)))   # positive = rises when moving towards LESS dependency (depth/eps/width) or MORE noise
        agg = g.groupby("val")[["N90", "mem_mean", "plateau"] + (["UNL"] if "UNL" in g else [])].median().sort_values("val" if False else "N90")
    ga = D[D.dial == "eps"].groupby("val")[["N90", "mem_mean"]].median().sort_index(); gd = D[D.dial == "depth"].groupby("val")[["N90", "mem_mean"]].median().sort_index()
    if len(ga):
        mac("DialEpsNlo", ga.N90.iloc[0], "{:.0f}"); mac("DialEpsNhi", ga.N90.iloc[-1], "{:.0f}")
        mac("DialEpsMemlo", 100 * ga.mem_mean.iloc[0], "{:.1f}"); mac("DialEpsMemhi", 100 * ga.mem_mean.iloc[-1], "{:.1f}")
    if len(gd):
        mac("DialDepNlo", gd.N90.iloc[0], "{:.0f}"); mac("DialDepNhi", gd.N90.iloc[-1], "{:.0f}")
        mac("DialDepMemlo", 100 * gd.mem_mean.iloc[0], "{:.1f}"); mac("DialDepMemhi", 100 * gd.mem_mean.iloc[-1], "{:.1f}")
    pw = D[D.dial.isin(["width", "width_wd"])].pivot_table(index=["dataset", "val"], columns="dial", values=["mem_mean", "N90"]).dropna()
    if len(pw):
        mac("WdMemDown", 100 * float((pw[("mem_mean", "width_wd")] < pw[("mem_mean", "width")]).mean()), "{:.0f}")
        mac("WdNDown", 100 * float((pw[("N90", "width_wd")] <= pw[("N90", "width")]).mean()), "{:.0f}")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_reg_dials import plot as _plot_reg_dials
    _plot_reg_dials(D, F / "fig_reg_dials.pdf")
    with open(T / "tab_reg_dials.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrrr}\\toprule\nDial & setting & $R^2$ (\\%) & N@90 & MEM ($10^{-2}\\sigma_y^2$) & e-CMI & LiRA adv.\\ (\\%) & UNL ($10^{-2}\\sigma_y$)\\\\\\midrule\n")
        names = [("depth", "CART depth", "{:g}"), ("eps", "DP-SSP $\\varepsilon$", "{:g}"), ("noise", "noisy MLP $s$", "{:g}"), ("width", "MLP width", "{:g}"),
                 ("width_wd", "MLP width + w.d.", "{:g}"), ("dropout", "MLP dropout", "{:g}")]
        for i, (dial, nm, fm) in enumerate(names):
            g = D[D.dial == dial].groupby("val")[["plateau", "N90", "mem_mean", "fcmi_mean", "lira_adv"] + (["UNL"] if "UNL" in D else [])].median()
            for v, r in g.iterrows():
                lab = ("$\\infty$" if (dial == "depth" and v == 30) or (dial == "eps" and v > 1e8) else fm.format(v))
                f.write(f"{nm} & {lab} & {100 * r.plateau:.1f} & {r.N90:.0f} & {100 * r.mem_mean:.1f} & {r.fcmi_mean:.3f} & {100 * r.lira_adv:.1f} & " + (f"{100 * r.UNL:.2f}" if "UNL" in r else "--") + "\\\\\n")
            if i < len(names) - 1 and len(g):
                f.write("\\midrule\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 5. noise-to-signal, predicted and observed inflation
NS = ROOT / "results_reg_dial" / "nsr_reg.csv"
if NS.exists() and len(RD["lc"]):
    N = pd.read_csv(NS)
    n2 = N[N.n0 == 200].groupby(["dataset", "algo"]).nsr.median().reset_index()
    X = D.merge(n2, on=["dataset", "algo"], how="inner")
    for dial, k in [("noise", "Noise"), ("eps", "Eps"), ("dropout", "Drop")]:
        g = X[X.dial == dial]
        rs = [spearmanr(np.log10(h.nsr.clip(lower=1e-3)), h.N90)[0] for _, h in g.groupby("dataset") if h.N90.nunique() > 1]
        mac(f"NSRRho{k}", float(np.nanmedian(rs)))
        a = g.groupby("val").nsr.median()
        if len(a):
            mac(f"NSR{k}Max", a.iloc[-1] if dial != "eps" else a.iloc[0], "{:.2f}")
    # observed inflation at n = 1024 vs noise-free twin; predicted (variance-based) at n0 = 1024
    lc = pd.concat([R["lc"], RD["lc"]], ignore_index=True); lc = lc[lc.noise == 0].groupby(["dataset", "algo", "n"]).acc.mean().reset_index()

    def eff_inf(ds, a, tw, n=1024):
        g = lc[(lc.dataset == ds) & (lc.algo == a)].set_index("n").acc; t = lc[(lc.dataset == ds) & (lc.algo == tw)].set_index("n").acc.sort_index()
        if n not in g.index or len(t) < 2:
            return np.nan, False
        tg = g[n]; ns = t.index.to_numpy(float); env = np.maximum.accumulate(t.to_numpy())
        if tg <= env[0]:
            return n / ns[0], True
        if tg >= env[-1]:
            return n / ns[-1], False
        k = int(np.argmax(env >= tg)); x0, x1, y0, y1 = np.log(ns[k - 1]), np.log(ns[k]), env[k - 1], env[k]
        return n / np.exp(x0 + (tg - y0) / max(y1 - y0, 1e-12) * (x1 - x0)), False
    TW = {**{f"DP-SSP(e={e})": "DP-SSP(e=1e9)" for e in ("0.25", "0.5", "1", "2", "4", "8", "16", "64")},
          **{f"Noisy-MLP(s={s})": "Noisy-MLP(s=0)" for s in (1, 4, 16, 64, 256)}, "LapLabel-Ridge": "Ridge",
          "DP-MLP(e=1)": "SGD-MLP", "DP-MLP(e=8)": "SGD-MLP"}
    p1 = N[N.n0 == 1024].groupby(["dataset", "algo"]).pred_inflation.median()
    rows = []
    ss = pd.concat([R["ss"][["dataset", "algo", "mem_mean"]], RD["ss"][["dataset", "algo", "mem_mean"]]]).drop_duplicates(["dataset", "algo"], keep="last").set_index(["dataset", "algo"]).mem_mean
    for (ds, a), pv in p1.items():
        if a in TW:
            o, c = eff_inf(ds, a, TW[a])
            if not np.isnan(o):
                mch = "output perturbation" if a.startswith("DP-SSP") else ("label noise" if a == "LapLabel-Ridge" else "gradient noise")
                lfc = np.log2((max(ss.get((ds, a), np.nan), 0) + 5e-3) / (max(ss.get((ds, TW[a]), np.nan), 0) + 5e-3))
                rows.append(dict(dataset=ds, algo=a, mech=mch, pred=pv, obs=o, cens=c, mem_lfc=lfc))
    IN = pd.DataFrame(rows); IN.to_csv(C.RESULTS / "reg_inflation.csv", index=False)
    if len(IN):
        cap = 1024 / 16
        IN["predc"] = IN.pred.clip(upper=cap)
        mac("InflRho", spearmanr(np.log(IN.predc), np.log(IN.obs), nan_policy="omit")[0]); mac("InflN", len(IN), "{}")
        for mch, g in IN.groupby("mech"):
            k = {"output perturbation": "Out", "gradient noise": "Grad", "label noise": "Lab"}[mch]
            gu = g[~g.cens]
            if len(gu):
                mac(f"InflBias{k}", float(np.median(np.log2(gu.predc / gu.obs))), "{:+.1f}")
        dd = IN.dropna(subset=["mem_lfc"]); mac("InflMemRho", spearmanr(np.log(dd.obs), dd.mem_lfc)[0])

# ================================================================== 6. sample-size sweep
NSW = P._read(ROOT / "results_reg" / "tier2_scaling" / "summary_*.csv")
if len(NSW):
    S = NSW.merge(Hd[["dataset", "algo", "N90"]], on=["dataset", "algo"]).rename(columns={"N90": "SE", "mem_mean": "MEM", "fcmi_mean": "CMI", "lira_adv": "MIA"})
    rows = []
    for n, g in S.groupby("n"):
        for lab, keep in [("Ord", ORD), ("OrdDP", ORD + DP), ("All", algos)]:
            for m in ("MEM", "CMI", "MIA"):
                sub = rk(g[g.algo.isin(keep)], ["SE", m]); r, lo, hi = boot_rho(sub, "SE", m)
                rows.append(dict(n=n, set=lab, pair=f"SE--{m}", rho=r, lo=lo, hi=hi)); mac(f"Nsw{lab}SE{m}{n}", r)
        rr = []
        for ds, h in g.groupby("dataset"):
            o = h[h.algo.isin(ORD)].MEM.median(); dpm = h[h.algo.isin(DP)].MEM.median()
            if o > 1e-4:
                rr.append(max(dpm, 0) / o)
        mac(f"NswRatioMem{n}", float(np.median(rr)))
    NT = pd.DataFrame(rows); NT.to_csv(C.RESULTS / "reg_nsweep.csv", index=False); mac("NswNDatasets", S.dataset.nunique(), "{}")
    ns = sorted(S.n.unique())
    with open(T / "tab_reg_nsweep.tex", "w") as f:
        f.write("\\begin{tabular}{ll" + "r" * len(ns) + "}\\toprule\nLearner set & Pair & " + " & ".join(f"$n_0{{=}}{n}$" for n in ns) + "\\\\\\midrule\n")
        for lab, nm in [("Ord", "ordinary"), ("OrdDP", "+ DP"), ("All", "all")]:
            for m in ("MEM", "CMI", "MIA"):
                f.write(f"{nm} & SE--{m} & " + " & ".join(f"{NT[(NT.n == n) & (NT.set == lab) & (NT.pair == f'SE--{m}')].iloc[0].rho:+.2f} [{NT[(NT.n == n) & (NT.set == lab) & (NT.pair == f'SE--{m}')].iloc[0].lo:+.2f}, {NT[(NT.n == n) & (NT.set == lab) & (NT.pair == f'SE--{m}')].iloc[0].hi:+.2f}]" for n in ns) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 7. theory checks
dpe = Hd[Hd.algo.isin(DP)].lira_eps_lb.max(); mac("DPAllEpsMax", float(dpe))
mac("FracBoundNonvac", 100 * float((Hd.fcmi_bound < 1).mean()), "{:.0f}")
ok = Hd[(Hd.gen_gap > 0.01)]
mac("BoundTight", float((ok.fcmi_bound / ok.gen_gap).median()), "{:.1f}")
mac("BoundOrderRho", spearmanr(Hd.fcmi_bound, Hd.gen_gap)[0])
mac("BoundHolds", 100 * float((Hd.fcmi_bound >= Hd.gen_gap - 1e-9).mean()), "{:.0f}")
MS = P._read(ROOT / "results_reg" / "tier2_multi" / "summary_*.csv")
if len(MS):
    base0 = R["ss"][["dataset", "algo", "fcmi_mean", "mem_mean", "lira_adv"]].assign(ss_seed=0)
    A_ = pd.concat([base0, MS[["dataset", "algo", "fcmi_mean", "mem_mean", "lira_adv", "ss_seed"]]])
    A_ = A_[A_.dataset.isin(MS.dataset.unique())]
    taus, same, indep = [], [], []
    for (ds), g in A_.groupby("dataset"):
        pv = g.pivot_table(index="algo", columns="ss_seed", values=["fcmi_mean", "mem_mean", "lira_adv"])
        seeds = sorted(g.ss_seed.unique())
        for m in ["mem_mean", "fcmi_mean", "lira_adv"]:
            for s1, s2 in itertools.combinations(seeds, 2):
                taus.append(kendalltau(pv[(m, s1)], pv[(m, s2)])[0])
        for s1, s2 in itertools.permutations(seeds, 2):
            indep.append(spearmanr(pv[("fcmi_mean", s1)], pv[("mem_mean", s2)])[0])
        for s1 in seeds:
            same.append(spearmanr(pv[("fcmi_mean", s1)], pv[("mem_mean", s1)])[0])
    mac("RelTau", float(np.median(taus))); mac("IndepCMIMEM", float(np.median(indep))); mac("SameCMIMEM", float(np.median(same)))
lbj = C.RESULTS / "lower_bound_reg_macros.json"
if lbj.exists():
    MAC.update(json.load(open(lbj)))

# ================================================================== 8. unlearning cost
if "UNL" in Hd:
    T1 = Hd.groupby("algo")[["UNL", "UNLr", "free", "forget"]].median().join(Rk.groupby("algo").UNL.mean().rename("rank")).sort_values("rank")
    with open(T / "tab_reg_unlearning.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrr}\\toprule\nLearner & UNL, memorised ($10^{-2}\\sigma_y$) & UNL, random ($10^{-2}\\sigma_y$) & forgotten (\\%) & mean rank\\\\\\midrule\n")
        for a, r in T1.iterrows():
            f.write(f"{tex(a)} & {100 * r.UNL:.2f} & {100 * r.UNLr:.2f} & {100 * r.forget:.0f} & {r['rank']:.1f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    mac("UnlBest", T1.index[0]); mac("UnlWorst", T1.index[-1])
    mac("UnlMemOverRand", float((Hd.UNL / Hd.UNLr.clip(lower=1e-4)).median()), "{:.1f}")
    mac("UnlForgetMem", 100 * float(Hd.forget.median()), "{:.0f}")
    PEX = [a for a in ["DP-MLP(e=1)", "DP-MLP(e=8)", "Noisy-MLP"] if a in algos]
    sd = Hd.groupby("algo")[["UNL", "seed_only_disagree"]].median()
    mac("UnlSeedRatio", float((sd.loc[PEX, "UNL"] / sd.loc[PEX, "seed_only_disagree"].clip(lower=1e-4)).median()))
    for a, k in [("DP-SSP(e=1)", "DPSSP"), ("CART", "CART"), ("Ridge", "Ridge"), ("DP-MLP(e=1)", "DPMLP"), ("LapLabel-Ridge", "LapLabel")]:
        if a in T1.index:
            mac(f"Unl{k}", 100 * T1.loc[a, "UNL"], "{:.2f}")

# ================================================================== 9. tuning
RT = ROOT / "results_reg_tune"
if (RT / "tier1").exists():
    st = P._read(RT / "tier1" / "stability_*.csv").groupby(["dataset", "algo"]).flip.mean().reset_index()
    rp = P._read(RT / "tier1" / "replicability_*.csv").assign(dis=lambda x: 1 - x.agree_shared, sdis=lambda x: 1 - x.agree_seed_only)[["dataset", "algo", "dis", "sdis"]]
    TD = st.merge(rp, on=["dataset", "algo"])
    TD["base"] = TD.algo.str.split("@").str[0]; TD["var"] = TD.algo.map(lambda a: a.split("@")[1] if "@" in a else "")
    mac("TuneNDatasets", TD.dataset.nunique(), "{}"); mac("TuneNLearners", TD.base.nunique(), "{}")
    rows = []
    for v, k, nm in [("", "Def", "default"), ("tuned", "Grid", "grid (4 configs)"), ("rsn8", "RSn", "random search (8 configs)")]:
        g = TD[TD["var"] == v]
        rows.append(dict(var=nm, flip=g.flip.median(), dis=g.dis.median(), sdis=g.sdis.median()))
        mac(f"TuneFlip{k}", 100 * float(g.flip.median()), "{:.2f}"); mac(f"TuneSeedDis{k}", 100 * float(g.sdis.median()), "{:.2f}")
        if v:
            pr = TD[TD["var"] == ""].set_index(["dataset", "base"])[["flip"]].join(g.set_index(["dataset", "base"])[["flip"]], rsuffix="_t").dropna()
            mac(f"TuneFlipUp{k}", 100 * float((pr.flip_t > pr.flip).mean()), "{:.0f}")
            pv_ = float(wilcoxon(pr.flip_t, pr.flip).pvalue); e_ = int(np.floor(np.log10(max(pv_, 1e-300))))
            MAC[f"RgTuneFlipP{k}"] = f"{pv_ / 10 ** e_:.0f}\\times10^{{{e_}}}"
    with open(T / "tab_reg_tuning.tex", "w") as f:
        f.write("\\begin{tabular}{lrrr}\\toprule\nVariant & $|\\Delta f|$ ($10^{-2}\\sigma_y$) & RMS diff., shared seed ($10^{-2}\\sigma_y$) & RMS diff., seed only ($10^{-2}\\sigma_y$)\\\\\\midrule\n")
        for r in rows:
            f.write(f"{r['var']} & {100 * r['flip']:.2f} & {100 * r['dis']:.2f} & {100 * r['sdis']:.2f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    L = P._read(RT / "tier1" / "lc_*.csv")
    if len(L):
        L = L[L.noise == 0]; L["base"] = L.algo.str.split("@").str[0]; L["var"] = L.algo.map(lambda a: a.split("@")[1] if "@" in a else "")
        G = L.groupby(["dataset", "base", "var", "n"]).acc.mean().unstack("var")
        for v, k in [("tuned", "Grid"), ("rsn8", "RSn")]:
            if v in G:
                for n in (128, 1024):
                    d_ = 100 * (G[v] - G[""]).xs(n, level="n")
                    mac(f"Gain{k}{n}", float(d_.median()), "{:+.1f}"); mac(f"Worse{k}{n}", 100 * float((d_ < 0).mean()), "{:.0f}")
    T2t = P._read(RT / "tier2" / "summary_*.csv")
    if len(T2t):
        T2t["base"] = T2t.algo.str.split("@").str[0]; T2t["tuned"] = T2t.algo.str.contains("@")
        pv = T2t.pivot_table(index=["dataset", "base"], columns="tuned", values=["mem_mean", "lira_adv"]).dropna()
        for m, k in [("mem_mean", "Mem"), ("lira_adv", "MIA")]:
            d_ = pv[(m, True)] - pv[(m, False)]
            mac(f"TTwo{k}Up", 100 * float((d_ > 0).mean()), "{:.0f}")
        mac("TTwoNPairs", len(pv), "{}")

# ================================================================== 10. drift and streams
dr = P._read(ROOT / "results_reg" / "tier1" / "drift_*.csv"); sm = P._read(ROOT / "results_reg" / "tier1" / "stream_*.csv")
if len(dr) and len(sm):
    from ddprof.real_streams import REAL_STREAMS
    kind = lambda d: "real" if d in REAL_STREAMS else ("shift" if d.endswith("~pc1") else "synthetic")
    dr["kind"] = dr.dataset.map(kind); sm["kind"] = sm.dataset.map(kind)
    dr["loss"] = dr.acc_iid - dr.acc_future
    rnd = dr[(dr["mode"] == "random") & (dr.n == 1024)].groupby(["kind", "dataset", "algo"])[["loss", "acc_iid"]].mean().reset_index()
    mac("DriftNStreams", rnd.dataset.nunique(), "{}")
    for k, g in rnd.groupby("kind"):
        mac(f"DriftLoss{k}", 100 * float(g.loss.median()), "{:.1f}")
    rec = dr[dr.n == 1024].pivot_table(index=["kind", "dataset", "algo"], columns="mode", values="acc_future").reset_index(); rec["gain"] = rec.recent - rec.random
    for k, g in rec.groupby("kind"):
        mac(f"RecentGain{k}", 100 * float(g.gain.median()), "{:+.1f}")
    Gs = sm[sm["mode"] != "stream"].pivot_table(index=["kind", "dataset", "algo"], columns="mode", values="acc").reset_index()
    for w in ["retrain256", "retrain", "retrain4096"]:
        Gs[f"g_{w}"] = Gs[w] - Gs.frozen
    mac("RetrainHelps", 100 * float((Gs.g_retrain > 0).mean()), "{:.0f}"); mac("RetrainGain", 100 * float(Gs.g_retrain.median()), "{:+.1f}")
    rv = sm[sm["mode"] == "stream"].groupby("dataset").acc.max(); bb = sm[sm["mode"].str.startswith("retrain")].groupby("dataset").acc.max()
    mac("RiverBeats", int((rv > bb).sum()), "{}")
    for k, g in Gs.groupby("kind"):
        mac(f"RetrainHelps{k}", 100 * float((g.g_retrain > 0).mean()), "{:.0f}"); mac(f"RetrainGain{k}", 100 * float(g.g_retrain.median()), "{:+.1f}")
        ds_k = g.dataset.unique(); mac(f"DriftN{k}", len(ds_k), "{}")
        mac(f"RiverBeats{k}", int((rv[ds_k] > bb[ds_k]).sum()), "{}")
        mac(f"BestWin{k}", ["256", "1024", "4096"][int(np.argmax([g[f"g_{w}"].median() for w in ["retrain256", "retrain", "retrain4096"]]))], "{}")
    depv = V[["STAB", "REP", "CMI", "MEM"]].mean(axis=1)
    cl = [spearmanr(depv.loc[g.algo[g.algo.isin(depv.index)]], g[g.algo.isin(depv.index)].loss)[0] for _, g in rnd.groupby("dataset")]
    mac("DepDriftRho", float(np.nanmedian(cl)))
    with open(T / "tab_reg_drift.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrrr}\\toprule\nStream & kind & drift loss & recent$-$random & \\multicolumn{3}{c}{retraining gain, window} & River$-$retrain\\\\\n\\cmidrule(lr){5-7} & & & & 256 & 1024 & 4096 & \\\\\\midrule\n")
        for ds in sorted(Gs.dataset.unique(), key=lambda d: (kind(d), d)):
            g = Gs[Gs.dataset == ds]
            f.write(f"{tex(ds)} & {kind(ds)} & {100 * rnd[rnd.dataset == ds].loss.median():.1f} & {100 * rec[rec.dataset == ds].gain.median():+.1f} & "
                    + " & ".join(f"{100 * g[f'g_{w}'].median():+.1f}" for w in ["retrain256", "retrain", "retrain4096"]) + f" & {100 * (rv[ds] - bb[ds]):+.1f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")

# ================================================================== 11. data conditions and compute
cd = P._read(ROOT / "results_reg" / "tier1" / "conditions_*.csv")
if len(cd):
    clean = R["lc"][(R["lc"].noise == 0) & (R["lc"].n == 512)].groupby(["dataset", "algo"]).acc.mean().rename("clean").reset_index()
    cdd = cd.groupby(["dataset", "algo", "cond"]).acc.mean().reset_index().merge(clean, on=["dataset", "algo"])
    cdd["drop"] = cdd.clean - cdd.acc
    W = cdd.pivot_table(index=["dataset", "algo"], columns="cond", values="drop").reset_index()
    Wr = rk(W, list(RG.CONDITIONS))
    pr = [spearmanr(Wr[a], Wr[b], nan_policy="omit")[0] for a, b in itertools.combinations(RG.CONDITIONS, 2)]
    mac("CondRhoMed", float(np.median(pr)))
    Wm = Wr.merge(Rk[["dataset", "algo", "MEM"]], on=["dataset", "algo"])
    mac("CondRhoMEMlabel", spearmanr(Wm.label_noise, Wm.MEM, nan_policy="omit")[0])
lcm = R["lc"][R["lc"].noise == 0].groupby(["dataset", "algo", "n"])[["acc", "fit_time"]].mean().reset_index()
bud = {}
for b in (0.01, 0.3):
    rr = []
    for (ds, al), g in lcm.groupby(["dataset", "algo"]):
        ok_ = g[g.fit_time <= b]
        rr.append(dict(dataset=ds, algo=al, acc=ok_.acc.max() if len(ok_) else 0.0))
    bud[b] = pd.DataFrame(rr)
bb_ = bud[0.01].merge(bud[0.3], on=["dataset", "algo"])
bb_ = rk(bb_, ["acc_x", "acc_y"]); mac("BudRho", spearmanr(bb_.acc_x, bb_.acc_y)[0])
for b in (0.01, 0.3):
    best = rk(bud[b], ["acc"]).groupby("algo").acc.mean().sort_values(ascending=False).index[0]
    mac(f"BudBest{'Lo' if b == 0.01 else 'Hi'}", best)

# ================================================================== 12. n0 = 1000 replication (tier 1)
RN = ROOT / "results_reg_n1000" / "tier1"
if RN.exists():
    s1 = P._read(RN / "stability_*.csv").groupby(["dataset", "algo"]).flip.mean().reset_index()
    r1 = P._read(RN / "replicability_*.csv").assign(dis=lambda x: 1 - x.agree_shared)[["dataset", "algo", "dis"]]
    N1 = s1.merge(r1, on=["dataset", "algo"]).merge(Hd[["dataset", "algo", "N90", "flip", "disagree_shared"]], on=["dataset", "algo"])
    Nr = rk(N1, ["flip_x", "dis", "N90", "flip_y", "disagree_shared"])
    mac("NkStabTau", spearmanr(Nr.flip_x, Nr.flip_y)[0]); mac("NkRepTau", spearmanr(Nr.dis, Nr.disagree_shared)[0])
    o = Nr[Nr.algo.isin(ORD)]; mac("NkOrdSEREP", spearmanr(o.N90, o.dis)[0]); mac("NkDatasets", N1.dataset.nunique(), "{}")

# ================================================================== 13. comparison with classification
MAP = {"Ridge": "LR", "kNN": "kNN", "SVR": "SVM", "CART": "CART", "RF": "RF", "ET": "ET", "GBT": "GBT", "AdaBoost": "AdaBoost", "MLP": "MLP",
       "SGD-MLP": "SGD-MLP", "DP-SSP(e=1)": "DP-LR(e=1)", "DP-SSP(e=8)": "DP-LR(e=8)", "DP-MLP(e=1)": "DP-MLP(e=1)", "DP-MLP(e=8)": "DP-MLP(e=8)",
       "DP-RF(e=1)": "DP-RF(e=1)", "DP-RF(e=8)": "DP-RF(e=8)", "LapLabel-Ridge": "RR-LR", "Noisy-MLP": "Noisy-MLP"}
cv = C.RESULTS / "rank_vectors.csv"
if cv.exists():
    VC = pd.read_csv(cv, index_col=0)
    pairs = [(r, c) for r, c in MAP.items() if r in V.index and c in VC.index]
    vr = V.loc[[r for r, _ in pairs]]; vc = VC.loc[[c for _, c in pairs]]
    taus = {m: kendalltau(vr[m].to_numpy(), vc[m].to_numpy())[0] for m in MEAS if m in vc}
    for m, t in taus.items():
        mac(f"ClsTau{m}", t)
    mac("ClsTauOverall", kendalltau(vr[MEAS].mean(axis=1).to_numpy(), vc[[m for m in MEAS if m in vc]].mean(axis=1).to_numpy())[0])
    mac("ClsTauMed", float(np.median(list(taus.values())))); mac("ClsNPairs", len(pairs), "{}")
    with open(T / "tab_reg_vs_cls.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * len(taus) + "}\\toprule\n & " + " & ".join(taus) + "\\\\\\midrule\nKendall $\\tau$ & " + " & ".join(f"{t:+.2f}" for t in taus.values()) + "\\\\\n\\bottomrule\\end{tabular}\n")

# ================================================================== 14. running example (California housing)
ex = Hd[Hd.dataset == "537_houses"].set_index("algo")
for a, k in [("Ridge", "Ridge"), ("CART", "CART"), ("DP-SSP(e=1)", "DPSSP")]:
    if a in ex.index:
        r = ex.loc[a]
        mac(f"Ex{k}Acc", 100 * r.plateau, "{:.0f}"); mac(f"Ex{k}N", r.N90, "{:.0f}"); mac(f"Ex{k}Flip", 100 * r.flip, "{:.1f}")
        mac(f"Ex{k}Mem", 100 * r.mem_mean, "{:.1f}"); mac(f"Ex{k}MIA", 100 * r.lira_adv, "{:.1f}")
        if "UNL" in r:
            mac(f"Ex{k}Unl", 100 * r.UNL, "{:.1f}")

with open(ROOT / "build" / "generated" / "macros_reg.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_reg.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
