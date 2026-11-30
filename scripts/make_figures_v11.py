"""Iteration-0.11 analyses: (1) noise-to-signal ratios normalised by the sample-size inflation each mechanism
predicts, compared with the observed effective-sample inflation from learning curves; (2) raw effect-size
profiles (log2 fold change against the median learner of each dataset) and their agreement with rank profiles;
(3) tier-2 proxies of tuned learners on eight datasets; (4) dependency lower bounds (Proposition 3) checked on
singleton data. Writes figures, tables and build/generated/macros_v11.tex."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
from ddprof import config as C, profiles as P
from ddprof.algorithms import FAMILY

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "figure.dpi": 150,
                     "savefig.bbox": "tight", "axes.spines.top": False, "axes.spines.right": False})
F, T = C.FIGURES, C.TABLES
MAC = {}
_DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety")
    name = "".join(_DIG.get(ch, ch) for ch in name if ch.isalnum())
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


R = P.load_all()
H = P.headline_table(R)
Hd = H[H.scenario == "default"].copy()
algos = list(Hd.algo.unique())
DP = [a for a in algos if a.startswith("DP")]
NOISE = [a for a in algos if FAMILY.get(a) == "noise"]
ORD = [a for a in algos if a not in DP and a not in NOISE]

# ================================================================== 1. predicted vs observed sample-size inflation
NE = 1024                                         # training size at which inflation is compared
RD = P.load_all(results=C.ROOT / "results_dial")
lc = pd.concat([R["lc"], RD["lc"]], ignore_index=True)
lc = lc[lc.noise == 0].groupby(["dataset", "algo", "n"]).acc.mean().reset_index()


def eff_inflation(ds, a, twin, n=NE):
    """n / n_twin, where n_twin is the size at which the noise-free twin reaches the noisy learner's accuracy at n
    (log-interpolated monotone envelope). Returns (value, censored) -- censored if below the twin's smallest n."""
    g = lc[(lc.dataset == ds) & (lc.algo == a)].set_index("n").acc
    t = lc[(lc.dataset == ds) & (lc.algo == twin)].set_index("n").acc.sort_index()
    if n not in g.index or len(t) < 2:
        return np.nan, False
    tgt = g[n]; ns = t.index.to_numpy(float); env = np.maximum.accumulate(t.to_numpy())
    if tgt <= env[0]:
        return n / ns[0], True
    if tgt >= env[-1]:
        k = len(ns) - 1
        return n / ns[k], False
    k = int(np.argmax(env >= tgt))
    x0, x1, y0, y1 = np.log(ns[k - 1]), np.log(ns[k]), env[k - 1], env[k]
    return n / np.exp(x0 + (tgt - y0) / max(y1 - y0, 1e-12) * (x1 - x0)), False


TWIN = {**{f"Noisy-MLP(s={s})": "Noisy-MLP(s=0)" for s in (1, 4, 16, 64, 256)}, "Noisy-MLP": "Noisy-MLP(s=0)",
        "DP-MLP(e=1)": "SGD-MLP", "DP-MLP(e=8)": "SGD-MLP", "RR-LR": "LR",
        **{f"DP-LR(e={e})": "DP-LR(e=1e9)" for e in ("0.25", "0.5", "1", "2", "4", "8", "16", "64")}}
MECH = lambda a: "gradient noise" if "MLP" in a else ("label RR" if a == "RR-LR" else "output perturbation")
path = C.ROOT / "results_dial" / f"nsr_n{NE}.csv"
if path.exists():
    PR = pd.read_csv(path).groupby(["dataset", "algo"])[["pred_inflation", "pred_inflation_risk", "nsr"]].median().reset_index()
    rows = []
    for _, r in PR.iterrows():
        if r.algo not in TWIN:
            continue
        v, cens = eff_inflation(r.dataset, r.algo, TWIN[r.algo])
        if np.isnan(v):
            continue
        rows.append(dict(dataset=r.dataset, algo=r.algo, mech=MECH(r.algo), obs=v, censored=cens,
                         pred=r.pred_inflation, pred_risk=r.pred_inflation_risk, nsr=r.nsr))
    IN = pd.DataFrame(rows); IN.to_csv(C.RESULTS / "inflation.csv", index=False)
    cap = NE / 16                                  # largest observable inflation (smallest learning-curve size 16)
    for col, k in [("pred", "Full"), ("pred_risk", "Risk")]:
        pc = IN[col].clip(upper=cap)
        mac(f"Infl{k}Rho", spearmanr(np.log(pc), np.log(IN.obs))[0])
        unc = ~IN.censored
        mac(f"Infl{k}LogErr", float(np.median(np.abs(np.log2(pc[unc] / IN.obs[unc])))), "{:.1f}")
        mac(f"Infl{k}WithinTwo", 100 * float((np.abs(np.log2(pc[unc] / IN.obs[unc])) <= 1).mean()), "{:.0f}")
        for mch, g in IN.groupby("mech"):
            kk = {"gradient noise": "Grad", "output perturbation": "Out", "label RR": "RR"}[mch]
            gu = g[~g.censored]
            mac(f"Infl{k}Bias{kk}", float(np.median(np.log2(gu[col].clip(upper=cap) / gu.obs))), "{:+.1f}")
            mac(f"Infl{k}Rho{kk}", spearmanr(np.log(g[col].clip(upper=cap)), np.log(g.obs))[0] if g[col].nunique() > 2 else np.nan)
    mac("InflNPoints", len(IN), "{}"); mac("InflCensored", 100 * float(IN.censored.mean()), "{:.0f}")
    # common currency: memorisation change against observed inflation, pooled over the three mechanisms
    ss = pd.concat([R["ss"][["dataset", "algo", "mem_mean"]], RD["ss"][["dataset", "algo", "mem_mean"]]]).drop_duplicates(["dataset", "algo"], keep="last")
    mm = ss.set_index(["dataset", "algo"]).mem_mean
    IN["mem_lfc"] = [np.log2((max(mm.get((d, a), np.nan), 0) + 5e-3) / (max(mm.get((d, TWIN[a]), np.nan), 0) + 5e-3))
                     for d, a in zip(IN.dataset, IN.algo)]
    dd = IN.dropna(subset=["mem_lfc"])
    mac("InflMemRho", spearmanr(np.log(dd.obs), dd.mem_lfc)[0]); mac("InflMemN", len(dd), "{}")
    for mch, g in dd.groupby("mech"):
        kk = {"gradient noise": "Grad", "output perturbation": "Out", "label RR": "RR"}[mch]
        mac(f"InflMemRho{kk}", spearmanr(np.log(g.obs), g.mem_lfc)[0])
    IN.to_csv(C.RESULTS / "inflation.csv", index=False)
    agg = IN.groupby(["mech", "algo"])[["nsr", "pred", "pred_risk", "obs"]].median().reset_index()
    agg["cens"] = IN.groupby(["mech", "algo"]).censored.mean().values
    e2 = agg[agg.algo == "DP-LR(e=2)"].iloc[0]
    MAC["InflOutEtwo"] = f"$\\varepsilon=2$: {e2.pred:.0f}$\\times$ predicted, {e2.obs:.0f}$\\times$ observed"
    with open(T / "tab_inflation.tex", "w") as f:
        f.write("\\begin{tabular}{llrrrrr}\\toprule\nMechanism & Learner & NSR & \\multicolumn{2}{c}{predicted inflation} & observed & censored\\\\\n"
                "\\cmidrule(lr){4-5} & & & variance & risk-weighted & inflation & \\\\\\midrule\n")
        for _, r in agg.sort_values(["mech", "pred_risk"]).iterrows():
            f.write(f"{r.mech} & {r.algo} & {r.nsr:.2f} & {r.pred:.1f} & {r.pred_risk:.1f} & {r.obs:.1f} & {100 * r.cens:.0f}\\%\\\\\n")
        f.write("\\bottomrule\\end{tabular}\n")
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.8))
    cols = {"gradient noise": "#1565C0", "output perturbation": "#C62828", "label RR": "#2E7D32"}
    for ax, col, lab in [(axs[0], "pred", "variance-based"), (axs[1], "pred_risk", "risk-weighted")]:
        for mch, g in IN.groupby("mech"):
            ax.scatter(g[col].clip(upper=cap), g.obs, s=6, alpha=0.6, color=cols[mch], label=mch,
                       marker="o")
        lim = [1, cap * 1.2]
        ax.plot(lim, lim, color="k", lw=0.6, ls="--"); ax.axhline(cap, color="grey", lw=0.5, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(lab + " inflation")
    axs[0].set_ylabel(f"observed inflation at $n={NE}$"); axs[0].legend(fontsize=6, frameon=False)
    for mch, g in dd.groupby("mech"):
        axs[2].scatter(g.obs, g.mem_lfc, s=6, alpha=0.6, color=cols[mch])
    axs[2].set_xscale("log"); axs[2].axhline(0, color="k", lw=0.5)
    axs[2].set_xlabel(f"observed inflation at $n={NE}$"); axs[2].set_ylabel("log$_2$ MEM vs. noise-free twin")
    fig.suptitle("Noise-to-signal ratios as predicted sample-size inflation (dotted: censoring limit)", fontsize=8, y=1.02)
    fig.tight_layout(); fig.savefig(F / "fig_inflation.pdf"); plt.close(fig)

# ================================================================== 2. raw effect-size profiles
AX = {"SE": "N90", "STAB": "flip", "REP": "disagree_shared", "COMP": "ratio", "LBLN": "ESL",
      "CMI": "fcmi_mean", "MIA": "lira_adv", "MEM": "mem_mean", "FRAG": "drop_auc"}
FLOOR = {"N90": 1.0, "flip": 1e-3, "disagree_shared": 1e-3, "ratio": 1e-2, "ESL": 1e-2,
         "fcmi_mean": 5e-3, "lira_adv": 5e-3, "mem_mean": 5e-3, "drop_auc": 1e-3}   # resolution floors
E = []
for ax_, col in AX.items():
    if col not in Hd:
        continue
    x = Hd[["dataset", "algo", col]].dropna().copy()
    x[col] = x[col].clip(lower=0) + FLOOR[col]
    med = x.groupby("dataset")[col].transform("median")
    x["lfc"] = np.log2(x[col] / med)                     # +1 = twice the median learner's dependency
    E.append(x.groupby("algo").lfc.median().rename(ax_))
EF = pd.concat(E, axis=1)
EF["overall"] = EF.mean(axis=1)
EF = EF.sort_values("overall")
EF.to_csv(C.RESULTS / "effect_profiles.csv")
V = P.rank_vectors(P.ranks(Hd))
agree = {a: spearmanr(V.loc[EF.index, a], EF[a])[0] for a in EF.columns if a in V and a != "overall"}
for a, r in agree.items():
    mac(f"RawRankRho{a}", r)
mac("RawRankRhoMin", min(agree.values())); mac("RawRankRhoMed", float(np.median(list(agree.values()))))
mac("RawRankTauOverall", kendalltau(V.loc[EF.index, "overall"], EF["overall"])[0])
mac("RawRankRhoOverall", spearmanr(V.loc[EF.index, "overall"], EF["overall"])[0])
# spread: how much more dependent is the most dependent learner than the least, per axis (fold)
for a in [c for c in EF.columns if c != "overall"]:
    mac(f"RawSpread{a}", float(2 ** (EF[a].max() - EF[a].min())), "{:.0f}")
cols9 = [c for c in ["SE", "STAB", "REP", "COMP", "LBLN", "CMI", "MIA", "MEM", "FRAG"] if c in EF]
with open(T / "tab_effect_profiles.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "r" * (len(cols9) + 1) + "}\\toprule\nLearner & " + " & ".join(cols9) + " & mean\\\\\\midrule\n")
    for a, r in EF.iterrows():
        f.write(a.replace("_", r"\_") + " & " + " & ".join(f"{r[c]:+.1f}" for c in cols9) + f" & {r.overall:+.2f}\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# headline candidate: raw medians with units + mean rank in brackets for six key axes
MED = Hd.groupby("algo")[[AX[c] for c in cols9] + ["plateau"]].median()
with open(T / "tab_headline_raw.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrr}\\toprule\nLearner & acc.\\ (\\%) & N@90 & flip (\\%) & disagr.\\ (\\%) & f-CMI (mnat) & MEM (\\%) & LiRA adv.\\ (\\%)\\\\\\midrule\n")
    for a in V.index:
        m = MED.loc[a]; v = V.loc[a]
        f.write(a.replace("_", r"\_") + f" & {100 * m.plateau:.1f} & {m.N90:.0f} ({v.SE:.0f}) & {100 * m.flip:.1f} ({v.STAB:.0f}) & "
                f"{100 * m.disagree_shared:.1f} ({v.REP:.0f}) & {1000 * m.fcmi_mean:.0f} ({v.CMI:.0f}) & {100 * m.mem_mean:.1f} ({v.MEM:.0f}) & "
                f"{100 * m.lira_adv:.1f} ({v.MIA:.0f})\\\\\n")
    f.write("\\bottomrule\\end{tabular}\n")
# radar of effect profiles (outward = less dependent), same layout as the rank radar
sel = [a for a in ["NB", "LR", "SVM", "CART", "RF", "GBT", "MLP", "kNN", "C-1NN", "DP-LR(e=1)", "DP-RF(e=1)", "RR-LR"] if a in EF.index]
ang = np.linspace(0, 2 * np.pi, len(cols9), endpoint=False)
fig, axs = plt.subplots(2, 6, figsize=(9, 3.4), subplot_kw=dict(polar=True))
for ax, a in zip(axs.ravel(), sel):
    s = np.clip(-EF.loc[a, cols9].to_numpy(float), -3, 3) + 3      # 0 (6x more dependent) .. 6 (6x less), median learner = 3
    ax.fill(np.r_[ang, ang[:1]], np.r_[s, s[:1]], alpha=0.25, color="#1565C0"); ax.plot(np.r_[ang, ang[:1]], np.r_[s, s[:1]], lw=0.8, color="#1565C0")
    ax.plot(np.r_[ang, ang[:1]], [3] * (len(cols9) + 1), lw=0.5, color="grey")
    ax.set_ylim(0, 6); ax.set_yticks([]); ax.set_xticks(ang); ax.set_xticklabels(cols9, fontsize=5); ax.set_title(a, fontsize=7, pad=4)
fig.suptitle("Raw effect-size profiles: log$_2$ fold change against the median learner (grey ring = median; outward = less dependent; clipped at $\\pm$3)", fontsize=7.5, y=1.02)
fig.tight_layout(); fig.savefig(F / "fig_radar_effect.pdf"); plt.close(fig)

# ================================================================== 3. tier 2 of tuned learners (eight datasets)
T2 = P._read(C.ROOT / "results_tune10" / "tier2" / "summary_*.csv")
if len(T2):
    T2["base"] = T2.algo.str.replace("@tuned", "", regex=False); T2["tuned"] = T2.algo.str.endswith("@tuned")
    pv = T2.pivot_table(index=["dataset", "base"], columns="tuned", values=["mem_mean", "fcmi_mean", "lira_adv"]).dropna()
    for m, k in [("mem_mean", "Mem"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA")]:
        d = pv[(m, True)] - pv[(m, False)]
        mac(f"TTwo{k}Up", 100 * float((d > 0).mean()), "{:.0f}"); mac(f"TTwo{k}Med", float(d.median()), "{:+.3f}")
    mac("TTwoNPairs", len(pv), "{}"); mac("TTwoNDatasets", T2.dataset.nunique(), "{}")

# ================================================================== 4. lower-bound check
lb = C.RESULTS / "lower_bound_macros.json"
if lb.exists():
    for k, v in json.load(open(lb)).items():
        MAC[k] = v

with open(C.ROOT / "build" / "generated" / "macros_v11.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v11.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
