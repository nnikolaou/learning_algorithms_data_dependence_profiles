"""Iteration-0.8 analyses: noise vs DP anchors, capacity and privacy dials, n0=1000 replication,
independent-supersample CMI/MEM, MI-estimator validation, raw-scale and leave-one-family-out robustness,
synthetic drift streams. Writes figures, tables and build/generated/macros_v8.tex."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
from ddprof import config as C, profiles as P, tier2
from ddprof.algorithms import FAMILY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}


_DIG = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety")
    name = "".join(_DIG.get(ch, ch) for ch in name)   # TeX control words cannot contain digits
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
algos = list(Hd.algo.unique())
DP = [a for a in algos if a.startswith("DP")]
NOISE = [a for a in algos if FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOISE]
mac("NOrd", len(ORD), "{}"); mac("NDP", len(DP), "{}"); mac("NNoise", len(NOISE), "{}")
PAIRS = [("SE", "REP"), ("SE", "MEM"), ("SE", "CMI"), ("SE", "STAB"), ("SE", "COMP"), ("STAB", "REP"), ("CMI", "MEM"), ("CMI", "MIA")]


def corr_set(Hsub, pairs, boot=500, seed=0):
    Rk = P.ranks(Hsub)
    out = {}
    rng = np.random.default_rng(seed)
    dss = Rk.dataset.unique(); groups = {d: Rk[Rk.dataset == d] for d in dss}
    bs = {p: [] for p in pairs}
    for _ in range(boot):
        B = pd.concat([groups[d] for d in rng.choice(dss, len(dss))])
        for p in pairs:
            bs[p].append(spearmanr(B[p[0]], B[p[1]], nan_policy="omit")[0])
    for p in pairs:
        r = spearmanr(Rk[p[0]], Rk[p[1]], nan_policy="omit")[0]
        lo, hi = np.nanpercentile(bs[p], [2.5, 97.5])
        out[p] = (r, lo, hi)
    return out


# ================================================================== 1. DP vs non-DP noise anchors
sets = {"Ord": ORD, "OrdDP": ORD + DP, "OrdNoise": ORD + NOISE, "All": ORD + DP + NOISE}
rows = []
for lab, keep in sets.items():
    cs = corr_set(Hd[Hd.algo.isin(keep)], PAIRS)
    for p, (r, lo, hi) in cs.items():
        rows.append(dict(set=lab, pair=f"{p[0]}--{p[1]}", rho=r, lo=lo, hi=hi))
        mac(f"Set{lab}{p[0]}{p[1]}", r); mac(f"Set{lab}{p[0]}{p[1]}Lo", lo); mac(f"Set{lab}{p[0]}{p[1]}Hi", hi)
AS = pd.DataFrame(rows); AS.to_csv(C.RESULTS / "anchor_sets.csv", index=False)
W = AS.pivot(index="pair", columns="set", values="rho")[list(sets)]
with open(T / "tab_anchor_sets.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrr}\\toprule\nPair & ordinary (%d) & + DP (%d) & + non-DP noise (%d) & all (%d)\\\\\\midrule\n"
            % (len(ORD), len(ORD + DP), len(ORD + NOISE), len(algos)))
    for p in [f"{a}--{b}" for a, b in PAIRS]:
        cells = []
        for lab in sets:
            r = AS[(AS.set == lab) & (AS.pair == p)].iloc[0]
            cells.append(f"{r.rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]")
        f.write(p + " & " + " & ".join(cells) + "\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
V = P.rank_vectors(P.ranks(Hd))
for a in DP + NOISE:
    k = a.replace("(e=1)", "one").replace("(e=8)", "eight").replace("-", "")
    for c in ["SE", "MEM", "CMI", "MIA", "STAB", "ACC"]:
        mac(f"W{k}{c}", V.loc[a, c], "{:.1f}")
T2 = Hd.dropna(subset=["lira_eps_lb"])
for a in ["DP-RF(e=1)", "DP-RF(e=8)"]:
    k = a.replace("(e=1)", "one").replace("(e=8)", "eight").replace("-", "")
    mac(f"{k}Eps", float(T2[T2.algo == a].lira_eps_lb.max())); mac(f"{k}Acc", 100 * float(Hd[Hd.algo == a].plateau.median()), "{:.1f}")
mac("DPAllEpsMax", float(T2[T2.algo.isin(DP)].lira_eps_lb.max()))
mac("NoisyMLPEps", float(T2[T2.algo == "Noisy-MLP"].lira_eps_lb.max())); mac("RRLREps", float(T2[T2.algo == "RR-LR"].lira_eps_lb.max()))
mac("NoisyMLPAcc", 100 * float(Hd[Hd.algo == "Noisy-MLP"].plateau.median()), "{:.1f}")
mac("RRLRAcc", 100 * float(Hd[Hd.algo == "RR-LR"].plateau.median()), "{:.1f}")

# ================================================================== 2. capacity and privacy dials
RD = P.load_all(results=C.ROOT / "results_dial")
if len(RD["lc"]):
    lc = RD["lc"]; maj = RD["maj"]
    rows = []
    for (ds, al), g in lc[lc.noise == 0].groupby(["dataset", "algo"]):
        base = maj[maj.dataset == ds].acc.mean()
        m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy()
        gain = a.max() - base
        n90 = P._loginterp_n(ns, a, base + 0.9 * gain) if gain > 0.01 else ns[-1]
        rows.append(dict(dataset=ds, algo=al, N90=n90, plateau=a.max()))
    D = pd.DataFrame(rows)
    st = RD["stab"].groupby(["dataset", "algo"]).flip.mean().reset_index()
    rp = RD["rep"].assign(disagree=lambda x: 1 - x.agree_shared)[["dataset", "algo", "disagree"]]
    ss = RD["ss"][["dataset", "algo", "fcmi_mean", "mem_mean", "lira_auc"]]
    D = D.merge(st, on=["dataset", "algo"]).merge(rp, on=["dataset", "algo"]).merge(ss, on=["dataset", "algo"], how="left")
    D = D[D.algo.str.startswith("CART-d") | D.algo.str.startswith("DP-LR")]     # the v0.9 noise dial is analysed in make_figures_v9.py

    def pos(a):
        if a.startswith("CART-d"):
            d = a[6:]; return ("depth", 30.0 if d == "inf" else float(d))
        e = float(a.split("e=")[1].rstrip(")")); return ("eps", e)
    D["dial"], D["val"] = zip(*D.algo.map(pos))
    D.to_csv(C.RESULTS / "dials.csv", index=False)
    agg = D.groupby(["dial", "val"])[["N90", "mem_mean", "fcmi_mean", "flip", "disagree", "lira_auc", "plateau"]].median().reset_index()
    agg.to_csv(C.RESULTS / "dials_agg.csv", index=False)
    # within-dataset monotonicity: Spearman between dial position (towards LESS dependency) and each measure
    for dial, sign in [("depth", -1), ("eps", -1)]:     # less dependency = smaller depth / smaller eps
        for m in ["N90", "mem_mean", "fcmi_mean", "flip", "disagree"]:
            rs = []
            for ds, g in D[D.dial == dial].groupby("dataset"):
                if g[m].nunique() > 1:
                    rs.append(spearmanr(sign * g.val, g[m])[0])
            mac(f"Dial{dial.capitalize()}{m.replace('_', '')}", float(np.nanmedian(rs)))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (m, lab) in zip(axs, [("mem_mean", "memorisation"), ("fcmi_mean", "f-CMI per example"), ("flip", "replace-one flip rate")]):
        for dial, col, lbl in [("depth", "#9D755D", "CART depth (capacity)"), ("eps", "#7F7F7F", "DP-LR $\\varepsilon$ (privacy noise)")]:
            g = agg[agg.dial == dial].sort_values("val")
            ax.plot(g[m], g.N90, marker="o", ms=3, color=col, label=lbl)
            for _, r in g.iloc[[0, -1]].iterrows():
                tag = ("d=" + ("∞" if r.val == 30 else f"{r.val:g}")) if dial == "depth" else ("ε=" + ("∞" if r.val > 1e8 else f"{r.val:g}"))
                ax.annotate(tag, (r[m], r.N90), fontsize=5.5, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel(lab); ax.set_yscale("log")
    axs[0].set_ylabel("N@90 (median over datasets)"); axs[0].legend(fontsize=6, frameon=False)
    fig.suptitle("Two routes to low data dependency: lowering capacity speeds up saturation, adding privacy noise slows it", fontsize=8, y=1.03)
    fig.tight_layout(); fig.savefig(F / "fig_dials.pdf"); plt.close(fig)
    mac("DialNDatasets", D.dataset.nunique(), "{}")
    ga = agg[agg.dial == "eps"].sort_values("val"); gd = agg[agg.dial == "depth"].sort_values("val")
    mac("DialEpsNlo", ga.N90.iloc[0], "{:.0f}"); mac("DialEpsNhi", ga.N90.iloc[-1], "{:.0f}")
    mac("DialEpsMemlo", ga.mem_mean.iloc[0], "{:.3f}"); mac("DialEpsMemhi", ga.mem_mean.iloc[-1], "{:.3f}")
    mac("DialDepNlo", gd.N90.iloc[0], "{:.0f}"); mac("DialDepNhi", gd.N90.iloc[-1], "{:.0f}")
    mac("DialDepMemlo", gd.mem_mean.iloc[0], "{:.3f}"); mac("DialDepMemhi", gd.mem_mean.iloc[-1], "{:.3f}")

# ================================================================== 3. n0 = 1000 replication
RN = C.ROOT / "results_n1000"
stn = P._read(RN / "tier1" / "stability_*.csv")
if len(stn):
    stn = stn.groupby(["dataset", "algo"]).flip.mean().reset_index()
    rpn = P._read(RN / "tier1" / "replicability_*.csv").assign(disagree=lambda x: 1 - x.agree_shared)[["dataset", "algo", "disagree"]]
    cpn = P._read(RN / "tier1" / "compression_*.csv")[["dataset", "algo", "ratio"]]
    ssn = P._read(RN / "tier2" / "summary_*.csv")[["dataset", "algo", "fcmi_mean", "fcmi_bound", "gen_gap", "lira_adv", "mem_mean"]]
    N1 = stn.merge(rpn, on=["dataset", "algo"]).merge(cpn, on=["dataset", "algo"]).merge(ssn, on=["dataset", "algo"])
    N1 = N1.merge(Hd[["dataset", "algo", "N90"]], on=["dataset", "algo"])
    N1 = N1.rename(columns={"flip": "STAB", "disagree": "REP", "ratio": "COMP", "fcmi_mean": "CMI", "lira_adv": "MIA", "mem_mean": "MEM", "N90": "SE"})
    N1["base"] = N1.algo; N1["scenario"] = "n1000"; N1["plateau"] = 0; N1["N90_best"] = 0
    H200 = Hd[Hd.dataset.isin(N1.dataset.unique())]

    def cors(Hx, keep):
        Rk = Hx[Hx.algo.isin(keep)].copy()
        for c in ["SE", "STAB", "REP", "COMP", "CMI", "MIA", "MEM"]:
            Rk[c] = Rk.groupby("dataset")[c].rank()
        return {p: spearmanr(Rk[p[0]], Rk[p[1]], nan_policy="omit")[0] for p in PAIRS}
    rows = []
    for lab, keep in [("Ord", ORD), ("All", algos)]:
        c2, c1 = cors(H200, keep), cors(N1, keep)
        for p in PAIRS:
            rows.append(dict(set=lab, pair=f"{p[0]}--{p[1]}", n200=c2[p], n1000=c1[p]))
            mac(f"Nk{lab}{p[0]}{p[1]}", c1[p]); mac(f"Nh{lab}{p[0]}{p[1]}", c2[p])
    NT = pd.DataFrame(rows); NT.to_csv(C.RESULTS / "n1000_correlations.csv", index=False)
    with open(T / "tab_n1000.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrr}\\toprule\n & \\multicolumn{2}{c}{ordinary learners} & \\multicolumn{2}{c}{all learners}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
                "Pair & $n_0{=}200$ & $n_0{=}1000$ & $n_0{=}200$ & $n_0{=}1000$\\\\\\midrule\n")
        for p in [f"{a}--{b}" for a, b in PAIRS]:
            a_ = NT[(NT.set == "Ord") & (NT.pair == p)].iloc[0]; b_ = NT[(NT.set == "All") & (NT.pair == p)].iloc[0]
            f.write(f"{p} & {a_.n200:+.2f} & {a_.n1000:+.2f} & {b_.n200:+.2f} & {b_.n1000:+.2f}\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    mac("NkSignAgree", int((np.sign(NT.n200) == np.sign(NT.n1000)).sum()), "{}"); mac("NkNPairs", len(NT), "{}")
    mac("NkDatasets", N1.dataset.nunique(), "{}")
    mac("NkFracNonvac", 100 * float((N1.fcmi_bound < 0.5).mean()), "{:.0f}")
    mac("NkTight", float((N1.fcmi_bound / N1.gen_gap.clip(lower=1e-3))[N1.gen_gap > 0.01].median()), "{:.1f}")
    V1 = N1.copy()
    for c in ["STAB", "REP", "CMI", "MEM", "MIA", "COMP"]:
        V1[c] = V1.groupby("dataset")[c].rank()
    v1 = V1.groupby("algo")[["STAB", "REP", "CMI", "MEM", "MIA", "COMP"]].mean().mean(1)
    v2 = P.rank_vectors(P.ranks(H200))[["STAB", "REP", "CMI", "MEM", "MIA", "COMP"]].mean(1)
    mac("NkTauProfile", kendalltau(v1.loc[v2.index], v2)[0])

# ================================================================== 4. independent supersamples: CMI vs MEM
MS = P._read(C.RESULTS / "tier2_multi" / "summary_*.csv")
if len(MS):
    MS = MS[~MS.algo.str.contains("@")]
    same, indep = [], []
    for ds, g in MS.groupby("dataset"):
        P_ = g.pivot_table(index="algo", columns="ss_seed", values=["fcmi_mean", "mem_mean"])
        seeds = sorted(g.ss_seed.unique())
        for s1, s2 in itertools.permutations(seeds, 2):
            indep.append(spearmanr(P_[("fcmi_mean", s1)], P_[("mem_mean", s2)])[0])
        for s1 in seeds:
            same.append(spearmanr(P_[("fcmi_mean", s1)], P_[("mem_mean", s1)])[0])
    mac("IndepCMIMEM", float(np.median(indep))); mac("SameCMIMEM", float(np.median(same)))

# ================================================================== 5. MI estimator validation on known ground truth
def sim(a_in, a_out, K, n=200, Kc=2, seed=0):
    """Member predicted correctly w.p. a_in, non-member w.p. a_out (errors uniform over other classes)."""
    rng = np.random.default_rng(seed)
    U = rng.integers(0, 2, (K, n)); ys = rng.integers(0, Kc, 2 * n)
    member = np.zeros((K, 2 * n), bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    corr = rng.random((K, 2 * n)) < np.where(member, a_in, a_out)
    wrong = (ys[None, :] + rng.integers(1, Kc, (K, 2 * n))) % Kc if Kc > 2 else 1 - ys[None, :]
    P_ = np.where(corr, ys[None, :], wrong).astype(np.int8)
    return dict(U=U, preds=P_, ys=ys, train_acc=np.ones(K), test_acc=np.zeros(K))


def true_mi(a_in, a_out, Kc):
    """Exact I(U; (f(z0), f(z1))) for the simulation (per pair)."""
    probs = {}
    def pc(a):  # distribution over (correct?) outcomes collapsed to correct / each wrong class
        return [a] + [(1 - a) / (Kc - 1)] * (Kc - 1)
    I = 0.0
    p0 = np.outer(pc(a_in), pc(a_out)).ravel(); p1 = np.outer(pc(a_out), pc(a_in)).ravel()
    pm = 0.5 * (p0 + p1)
    for p in (p0, p1):
        nz = p > 0
        I += 0.5 * np.sum(p[nz] * np.log(p[nz] / pm[nz]))
    return I
rows = []
for Kc in (2, 5):
    for a_in, a_out in [(0.8, 0.8), (0.9, 0.8), (1.0, 0.8), (1.0, 0.6)]:
        tm = true_mi(a_in, a_out, Kc)
        for K in (32, 64, 128):
            rr = [tier2.fcmi(sim(a_in, a_out, K, Kc=Kc, seed=s)) for s in range(5)]
            est = [r["fcmi_mean"] for r in rr]; eest = [r["ecmi_mean"] for r in rr]
            rows.append(dict(classes=Kc, a_in=a_in, a_out=a_out, K=K, true=tm, est=np.mean(est), sd=np.std(est),
                             est_e=np.mean(eest), sd_e=np.std(eest)))
MV = pd.DataFrame(rows); MV.to_csv(C.RESULTS / "mi_validation.csv", index=False)
with open(T / "tab_mi_validation.tex", "w") as f:
    f.write("\\begin{tabular}{rrrrrrr}\\toprule\nclasses & $a_{\\text{in}}$ & $a_{\\text{out}}$ & $K$ & true MI & f-CMI est. (s.d.) & e-CMI est. (s.d.)\\\\\\midrule\n")
    for _, r in MV.iterrows():
        f.write(f"{int(r.classes)} & {r.a_in:.1f} & {r.a_out:.1f} & {int(r.K)} & {r.true:.3f} & {r.est:.3f} ({r.sd:.3f}) & {r.est_e:.3f} ({r.sd_e:.3f})\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
MV64 = MV[MV.K >= 64]          # resolutions used in the main study (K = 64, 128); K = 32 is reported separately
mac("MIBiasMax", float((MV64.est - MV64.true).abs().max()), "{:.3f}")
mac("MIFloorKthirtytwo", float(MV[(MV.K == 32) & (MV.classes == 2) & (MV.a_in == MV.a_out)].est.mean()), "{:.3f}")
mac("MIBiasNullBin", float(MV64[(MV64.classes == 2) & (MV64.a_in == MV64.a_out)].est.max()), "{:.3f}")
mac("EMIBiasMax", float((MV64.est_e - MV64.true).abs().max()), "{:.3f}")
mac("MIBiasNullMC", float(MV[(MV.classes == 5) & (MV.a_in == MV.a_out)].est.max()), "{:.3f}")

# ================================================================== 6. raw-scale correlations and leave-one-family-out
Z = Hd[["dataset", "algo"] + [c for c in ["SE", "STAB", "REP", "COMP", "CMI", "MIA", "MEM"]]].copy()
for c in ["SE", "STAB", "REP", "COMP", "CMI", "MIA", "MEM"]:
    x = np.log(Z[c].clip(lower=1e-4)) if c in ("SE",) else Z[c]
    Z[c] = (x - Z.assign(x=x).groupby("dataset").x.transform("mean")) / Z.assign(x=x).groupby("dataset").x.transform("std")
for lab, keep in [("Ord", ORD), ("All", algos)]:
    z = Z[Z.algo.isin(keep)]
    for p in PAIRS:
        mac(f"Raw{lab}{p[0]}{p[1]}", float(np.corrcoef(z[p[0]].fillna(0), z[p[1]].fillna(0))[0, 1]))
fams = sorted({FAMILY[a] for a in ORD})
rows = []
for fam in fams:
    keep = [a for a in ORD if FAMILY[a] != fam]
    Rk = P.ranks(Hd[Hd.algo.isin(keep)])
    for p in [("SE", "REP"), ("SE", "MEM"), ("STAB", "REP"), ("CMI", "MEM")]:
        rows.append(dict(dropped=fam, pair=f"{p[0]}--{p[1]}", rho=spearmanr(Rk[p[0]], Rk[p[1]], nan_policy="omit")[0]))
LO = pd.DataFrame(rows); LO.to_csv(C.RESULTS / "leave_family_out.csv", index=False)
for p, g in LO.groupby("pair"):
    k = p.replace("--", "")
    mac(f"LOFO{k}Min", g.rho.min()); mac(f"LOFO{k}Max", g.rho.max())
mac("LOFONFam", len(fams), "{}")

# ================================================================== 7. synthetic drift streams
sm = P._read(C.RESULTS / "tier1" / "stream_*.csv")
if len(sm):
    sy = sm[sm.dataset.isin(["sea_a", "agr_a"]) & sm["mode"].isin(["frozen", "retrain", "stream"])]   # v0.8 design
    if len(sy):
        G = sy[sy["mode"].isin(["frozen", "retrain"])].pivot_table(index=["dataset", "algo"], columns="mode", values="acc")
        mac("SynRetrainGain", 100 * float((G.retrain - G.frozen).median()), "{:+.1f}")
        for ds, g in sy.groupby("dataset"):
            best = g.sort_values("acc", ascending=False).iloc[0]
            mac(f"SynBest{ds.replace('_', '')}", f"{best.algo} [{best['mode']}]")
            arf = g[g.algo == "ARF"].acc.iloc[0]; br = g[g["mode"] == "retrain"].acc.max()
            mac(f"SynARFvsRetrain{ds.replace('_', '')}", 100 * float(arf - br), "{:+.1f}")
dr = P._read(C.RESULTS / "tier1" / "drift_*.csv")
if len(dr):
    dy = dr[dr.dataset.isin(["sea_a", "agr_a"]) & (dr.get("mode", "random") == "random")]
    if len(dy):
        mac("SynDriftLoss", 100 * float((dy.acc_iid - dy.acc_future).median()), "{:.1f}")

with open(T / "macros_v8.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{tex(v)}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v8.json", "w"), indent=1)
print(len(MAC), "v8 macros"); print(json.dumps(MAC, indent=0))
