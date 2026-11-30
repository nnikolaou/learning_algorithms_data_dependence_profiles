"""Iteration-0.9 analyses: sample-size sweep of the pooled relation (n0 = 200 ... 2000), noise-scale dial for the
non-private noisy MLP and noise-to-signal ratios, loss-based (e-CMI) multi-class sensitivity, effect sizes.
Writes figures, tables and build/generated/macros_v9.tex."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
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
    name = "".join(_DIG.get(ch, ch) for ch in name)        # TeX control words cannot contain digits
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
algos = list(Hd.algo.unique())
DP = [a for a in algos if a.startswith("DP")]
NOISE = [a for a in algos if FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOISE]
SETS = {"Ord": ORD, "OrdDP": ORD + DP, "All": algos}


def rho_boot(df, a, b, boot=400, seed=0):
    """Spearman of within-dataset ranks, 95% dataset-bootstrap interval."""
    Rk = df.copy()
    for c in (a, b):
        Rk[c] = Rk.groupby("dataset")[c].rank()
    r = spearmanr(Rk[a], Rk[b], nan_policy="omit")[0]
    rng = np.random.default_rng(seed); dss = Rk.dataset.unique(); G = {d: Rk[Rk.dataset == d] for d in dss}
    bs = []
    for _ in range(boot):
        B = pd.concat([G[d] for d in rng.choice(dss, len(dss))])      # one resample for both columns
        bs.append(spearmanr(B[a], B[b], nan_policy="omit")[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return r, lo, hi


# ================================================================== 1. sample-size sweep
NS = P._read(C.ROOT / "results_nsweep" / "tier2_scaling" / "summary_*.csv")
if len(NS):
    dsw = sorted(NS.dataset.unique())
    base = Hd[Hd.dataset.isin(dsw)][["dataset", "algo", "N90", "mem_mean", "fcmi_mean", "lira_adv", "fcmi_bound", "gen_gap"]].assign(n=C.N0)
    if (NS.n == C.N0).any():          # v0.10: the sweep has its own n0 = 200 point at the same K; use it
        base = base.iloc[0:0]
    S = pd.concat([base, NS[["dataset", "algo", "n", "mem_mean", "fcmi_mean", "lira_adv", "fcmi_bound", "gen_gap"]]
                   .merge(Hd[["dataset", "algo", "N90"]], on=["dataset", "algo"])], ignore_index=True)
    S = S.rename(columns={"N90": "SE", "mem_mean": "MEM", "fcmi_mean": "CMI", "lira_adv": "MIA"})
    rows = []
    for n, g in S.groupby("n"):
        for lab, keep in SETS.items():
            for m in ("MEM", "CMI", "MIA"):
                r, lo, hi = rho_boot(g[g.algo.isin(keep)], "SE", m)
                rows.append(dict(n=n, set=lab, pair=f"SE--{m}", rho=r, lo=lo, hi=hi))
                mac(f"Nsw{lab}SE{m}{n}", r)
                mac(f"Nsw{lab}SE{m}{n}Lo", lo); mac(f"Nsw{lab}SE{m}{n}Hi", hi)
        # how far the DP learners sit below the ordinary learners on memorisation (median ratio)
        med = g.groupby("algo").MEM.median()
        mac(f"NswDPMemRatio{n}", float(med[med.index.isin(DP)].median() / med[med.index.isin(ORD)].median()))
        mac(f"NswFracNonvac{n}", 100 * float((g.fcmi_bound < 0.5).mean()), "{:.0f}")
    NT = pd.DataFrame(rows); NT.to_csv(C.RESULTS / "nsweep_correlations.csv", index=False)
    mac("NswNDatasets", len(dsw), "{}")
    with open(T / "tab_nsweep.tex", "w") as f:
        ns = sorted(S.n.unique())
        f.write("\\begin{tabular}{ll" + "r" * len(ns) + "}\\toprule\nLearner set & Pair & " +
                " & ".join(f"$n_0{{=}}{n}$" for n in ns) + "\\\\\\midrule\n")
        for lab, nm in [("Ord", "ordinary"), ("OrdDP", "+ DP"), ("All", "all")]:
            for m in ("MEM", "CMI", "MIA"):
                cells = []
                for n in ns:
                    r = NT[(NT.n == n) & (NT.set == lab) & (NT.pair == f"SE--{m}")].iloc[0]
                    cells.append(f"{r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]")
                f.write(f"{nm} & SE--{m} & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for ax, m in zip(axs, ("MEM", "CMI")):
        for lab, col, nm in [("Ord", "#2E7D32", "ordinary"), ("OrdDP", "#7F7F7F", "ordinary + DP"), ("All", "#C62828", "all learners")]:
            g = NT[(NT.set == lab) & (NT.pair == f"SE--{m}")].sort_values("n")
            ax.plot(g.n, g.rho, marker="o", ms=3, color=col, label=nm)
            ax.fill_between(g.n, g.lo, g.hi, color=col, alpha=0.12, lw=0)
        ax.axhline(0, color="k", lw=0.5); ax.set_xscale("log"); ax.set_xticks(sorted(S.n.unique()))
        ax.set_xticklabels([str(n) for n in sorted(S.n.unique())]); ax.set_xlabel("training size $n_0$")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel(f"Spearman $\\rho$(SE, {m})")
    axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"Sample efficiency vs. dependency as $n_0$ grows ({len(dsw)} datasets; 95% dataset-bootstrap bands)", fontsize=8, y=1.03)
    fig.tight_layout(); fig.savefig(F / "fig_nsweep.pdf"); plt.close(fig)

# ================================================================== 2. noise-scale dial and noise-to-signal ratio
RD = P.load_all(results=C.ROOT / "results_dial")
NSR = pd.read_csv(C.ROOT / "results_dial" / "nsr.csv") if (C.ROOT / "results_dial" / "nsr.csv").exists() else pd.DataFrame()
if len(RD["lc"]) and len(NSR):
    lc, maj = RD["lc"], RD["maj"]
    rows = []
    for (ds, al), g in lc[(lc.noise == 0) & lc.algo.str.startswith("Noisy-MLP(s=")].groupby(["dataset", "algo"]):
        b = maj[maj.dataset == ds].acc.mean()
        m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy()
        gain = a.max() - b
        rows.append(dict(dataset=ds, algo=al, N90=P._loginterp_n(ns, a, b + 0.9 * gain) if gain > 0.01 else ns[-1], plateau=a.max()))
    D = pd.DataFrame(rows)
    D = D.merge(RD["stab"].groupby(["dataset", "algo"]).flip.mean().reset_index(), on=["dataset", "algo"], how="left")
    D = D.merge(RD["ss"][["dataset", "algo", "fcmi_mean", "mem_mean", "lira_adv", "lira_eps_lb"]], on=["dataset", "algo"], how="left")
    # main-study MLP-type learners for comparison (same proxies, from the default results)
    Dm = Hd[Hd.algo.isin(["SGD-MLP", "DP-MLP(e=1)", "DP-MLP(e=8)", "Noisy-MLP"])][["dataset", "algo", "N90", "plateau", "mem_mean", "fcmi_mean", "lira_adv"]]
    D = pd.concat([D, Dm], ignore_index=True)
    nsr = NSR.groupby(["dataset", "algo"]).nsr.median().reset_index()
    D = D.merge(nsr, on=["dataset", "algo"], how="left")
    D["s"] = D.algo.str.extract(r"s=([0-9.]+)")[0].astype(float)
    D.to_csv(C.RESULTS / "noise_dial.csv", index=False)
    dial = D[D.s.notna()]
    agg = dial.groupby("s")[["nsr", "N90", "mem_mean", "fcmi_mean", "flip", "lira_adv", "plateau"]].median().reset_index()
    agg.to_csv(C.RESULTS / "noise_dial_agg.csv", index=False)
    for m in ["N90", "mem_mean", "fcmi_mean", "flip", "lira_adv"]:
        rs = [spearmanr(g.s, g[m])[0] for _, g in dial.groupby("dataset") if g[m].nunique() > 1]
        mac(f"NDial{m.replace('_', '')}", float(np.nanmedian(rs)))
    for _, r in agg.iterrows():
        k = f"{r.s:g}"
        mac(f"NDialNSR{k}", r.nsr, "{:.1f}"); mac(f"NDialNninety{k}", r.N90, "{:.0f}"); mac(f"NDialMem{k}", r.mem_mean, "{:.3f}")
        mac(f"NDialAcc{k}", 100 * r.plateau, "{:.1f}")
    with open(T / "tab_noise_dial.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrr}\\toprule\nLearner & noise/signal & accuracy & N@90 & MEM & f-CMI & LiRA adv.\\\\\\midrule\n")
        comp = D[D.s.isna()].groupby("algo")[["nsr", "plateau", "N90", "mem_mean", "fcmi_mean", "lira_adv"]].median()
        for _, r in agg.iterrows():
            f.write(f"noisy MLP, $s={r.s:g}$ & {r.nsr:.1f} & {100 * r.plateau:.1f} & {r.N90:.0f} & {r.mem_mean:.3f} & {r.fcmi_mean:.3f} & {r.lira_adv:.3f}\\\\\n")
        f.write("\\midrule\n")
        for a in ["SGD-MLP", "Noisy-MLP", "DP-MLP(e=8)", "DP-MLP(e=1)"]:
            if a in comp.index:
                r = comp.loc[a]
                f.write(f"{a} & {r.nsr:.1f} & {100 * r.plateau:.1f} & {r.N90:.0f} & {r.mem_mean:.3f} & {r.fcmi_mean:.3f} & {r.lira_adv:.3f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    gm = D[D.s.isna()].groupby("algo")[["nsr", "N90", "mem_mean", "plateau"]].median()
    for a in gm.index:
        k = a.replace("(e=1)", "one").replace("(e=8)", "eight").replace("-", "")
        mac(f"NSR{k}", gm.loc[a, "nsr"], "{:.1f}")
    # all SGD-trained MLPs (dial + DP + twins): within-dataset rank correlations with log NSR
    allm = D.copy(); allm["lnsr"] = np.log10(allm.nsr.clip(lower=1e-2))
    for m in ["N90", "mem_mean"]:
        rs = [spearmanr(g.lnsr, g[m])[0] for _, g in allm.groupby("dataset") if g[m].nunique() > 1]
        mac(f"NSRrho{m.replace('_', '')}", float(np.nanmedian(rs)))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_noise_dial import plot as _plot_noise_dial
    _plot_noise_dial(allm, F / "fig_noise_dial.pdf")
    mac("NDialNDatasets", dial.dataset.nunique(), "{}")

# ================================================================== 3. multi-class: loss-based e-CMI sensitivity
SM = P._read(C.ROOT / "results_mc" / "tier2" / "summary_*.csv")
if len(SM) and "ecmi_mean" in SM:
    SM = SM.dropna(subset=["ecmi_mean"])
    rs = [spearmanr(g.fcmi_mean, g.ecmi_mean)[0] for _, g in SM.groupby("dataset")]
    mac("MCecmiRho", float(np.median(rs)))
    mac("MCecmiNDatasets", SM.dataset.nunique(), "{}")
    mac("MCecmiNonvac", 100 * float((SM.ecmi_bound < 0.5).mean()), "{:.0f}")
    mac("MCecmiOverF", float((SM.ecmi_mean / SM.fcmi_mean.clip(lower=1e-4))[SM.fcmi_mean > 0.01].median()), "{:.2f}")

# ================================================================== 4. effect sizes (raw medians per learner group)
eff = Hd.assign(grp=np.where(Hd.algo.isin(DP), "DP", np.where(Hd.algo.isin(NOISE), "noise", "ordinary")))
E = eff.groupby("grp")[["N90", "mem_mean", "fcmi_mean", "plateau"]].median()
E.to_csv(C.RESULTS / "effect_sizes.csv")
for g in E.index:
    mac(f"Eff{g.capitalize()}Nninety", E.loc[g, "N90"], "{:.0f}"); mac(f"Eff{g.capitalize()}Mem", E.loc[g, "mem_mean"], "{:.3f}")
    mac(f"Eff{g.capitalize()}Acc", 100 * E.loc[g, "plateau"], "{:.1f}")

with open(C.ROOT / "build" / "generated" / "macros_v9.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v9.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
