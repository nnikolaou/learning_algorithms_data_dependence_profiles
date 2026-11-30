"""Analysis of the CIFAR-10 dials (results_cifar/): table, figure and macros for the paper.
Outputs build/generated/tab_cifar.tex, macros_cifar.tex and figures/fig_cifar_dials.pdf."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import profiles as P

R = ROOT / "results_cifar"; T = ROOT / "build" / "generated"; T2_ = ROOT / "paper" / "generated"; F = ROOT / "figures"
MAC, _DIG = {}, dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = "".join(_DIG.get(ch, ch) for ch in name.replace("N90", "Nninety"))
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


S = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(str(R / "summary_*.json")))]).set_index("algo")
LC = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "lc_*.csv"))])
UN = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "unl_*.csv"))])
rows = []
for al, g in LC.groupby("algo"):
    m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy()
    gain = a.max() - 0.1
    n90 = P._loginterp_n(ns, a, 0.1 + 0.9 * gain) if gain > 0.01 else 2 * ns[-1]
    rows.append(dict(algo=al, N90=n90, plateau=a.max()))
S = S.join(pd.DataFrame(rows).set_index("algo"))
um = UN[UN.kind == "memorised"].groupby("algo").agg(UNL=("disagree", "mean"), forget=("self_change", "mean"))
ur = UN[UN.kind == "random"].groupby("algo").agg(UNLr=("disagree", "mean"))
S = S.join(um).join(ur)
S["gap"] = S.train_acc - S.test_acc
sb = R / "seed_baseline.csv"
if sb.exists():
    S = S.join(pd.read_csv(sb).set_index("algo"))
    S["unl_ratio"] = S.UNL / S.seed_disagree
# observed sample-size inflation of DP-SGD relative to its noise-free twin: n_twin needed to reach the DP model's
# accuracy at the largest n (censored at n_max / n_min when the twin is already better at the smallest n)
cur = LC.groupby(["algo", "n"]).acc.mean().unstack()
if "CNN-w16-clip" in cur.index:
    tw = cur.loc["CNN-w16-clip"]; ns = tw.index.to_numpy(float); nmax = ns[-1]
    for al in ("CNN-w16-dp8", "CNN-w16-dp1"):
        if al in cur.index:
            target = cur.loc[al].iloc[-1]
            n_t = P._loginterp_n(ns, tw.to_numpy(), target)
            cens = target <= tw.iloc[0]
            S.loc[al, "infl"] = nmax / ns[0] if cens else nmax / n_t
            S.loc[al, "infl_cens"] = bool(cens)
S.to_csv(R / "cifar_summary.csv")

DIALS = {"width": [f"CNN-w{c}" for c in (8, 16, 32, 64)], "width_wd": [f"CNN-w{c}-wd" for c in (8, 16, 32, 64)],
         "dropout": ["CNN-w32", "CNN-w32-p0.25", "CNN-w32-p0.5"], "dp": ["CNN-w16-clip", "CNN-w16-dp8", "CNN-w16-dp1"]}
VAL = {"width": [8, 16, 32, 64], "width_wd": [8, 16, 32, 64], "dropout": [0, 0.25, 0.5], "dp": [0, 1, 2]}   # dp: increasing noise
mac("CfNSettings", len(S), "{}")
for d, al in DIALS.items():
    al = [a for a in al if a in S.index]
    if len(al) < 2:
        continue
    v = VAL[d][:len(al)]; k = {"width": "Width", "width_wd": "WidthWd", "dropout": "Drop", "dp": "DP"}[d]
    for m_, mk in [("N90", "Nninety"), ("mem_mean", "Mem"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA"), ("UNL", "Unl"),
                   ("test_acc", "Acc"), ("gap", "Gap")]:
        if m_ in S:
            mac(f"Cf{k}{mk}Rho", spearmanr(v, S.loc[al, m_])[0])
            pct = m_ in ("mem_mean", "lira_adv", "UNL", "test_acc", "gap")      # reported in % in the text
            for e, a_ in (("Lo", al[0]), ("Hi", al[-1])):
                mac(f"Cf{k}{mk}{e}", (100 if pct else 1) * S.loc[a_, m_], "{:.0f}" if m_ == "N90" else "{:.1f}" if pct else "{:.3f}")
# weight decay at fixed width
pairs = [(f"CNN-w{c}", f"CNN-w{c}-wd") for c in (8, 16, 32, 64) if f"CNN-w{c}" in S.index and f"CNN-w{c}-wd" in S.index]
if pairs:
    mac("CfWdMemDown", sum(S.loc[b, "mem_mean"] < S.loc[a, "mem_mean"] for a, b in pairs), "{}")
    mac("CfWdNDown", sum(S.loc[b, "N90"] <= S.loc[a, "N90"] for a, b in pairs), "{}")
    mac("CfWdPairs", len(pairs), "{}")
for al in ("CNN-w16-dp8", "CNN-w16-dp1"):
    if "infl" in S and al in S.index and not pd.isna(S.loc[al, "infl"]):
        k = al.replace("CNN-w16-", "")
        mac(f"CfInfl{k}", S.loc[al, "infl"], "{:.0f}" if S.loc[al, "infl_cens"] else "{:.1f}"); mac(f"CfInflCens{k}", ">" if S.loc[al, "infl_cens"] else "", "{}")
if "unl_ratio" in S:
    mac("CfUnlRatioMin", S.unl_ratio.min()); mac("CfUnlRatioMax", S.unl_ratio.max()); mac("CfUnlRatioMed", float(S.unl_ratio.median()))
for al in S.index:
    k = al.replace("CNN-", "").replace("-", "").replace(".", "p")
    for m_, fmt, sc in [("N90", "{:.0f}", 1), ("mem_mean", "{:.1f}", 100), ("lira_adv", "{:.1f}", 100), ("UNL", "{:.1f}", 100),
                        ("test_acc", "{:.1f}", 100), ("seed_disagree", "{:.1f}", 100), ("sigma", "{:.2f}", 1)]:
        if m_ in S and not pd.isna(S.loc[al, m_]):
            mac(f"Cf{k}{m_.replace('_', '')}", sc * S.loc[al, m_], fmt)

cfg_width = lambda al: al.split("-w")[1].split("-")[0]
order = sum(DIALS.values(), []); order = list(dict.fromkeys(a for a in order if a in S.index))
lab = {"CNN-w16-clip": "DP-SGD twin (no noise)", "CNN-w16-dp8": "DP-SGD $\\varepsilon{=}8$", "CNN-w16-dp1": "DP-SGD $\\varepsilon{=}1$"}
COLS = [("test_acc", 100, "{:.1f}", max), ("N90", 1, "{:.0f}", min), ("gap", 100, "{:.1f}", min), ("mem_mean", 100, "{:.1f}", min),
        ("fcmi_mean", 1, "{:.3f}", min), ("ecmi_mean", 1, "{:.3f}", min), ("lira_adv", 100, "{:.1f}", min), ("UNL", 100, "{:.1f}", min)]
with open(T / "tab_cifar.tex", "w") as f:
    f.write("\\begin{tabular}{lrrrrrrrrr}\\toprule\nSetting & test acc.\\ (\\%) & N@90 & gap (\\%) & MEM (\\%) & f-CMI & e-CMI & MIA (\\%) & UNL (\\%) & seed (\\%)\\\\\\midrule\n")
    groups = [DIALS["width"], DIALS["width_wd"], DIALS["dropout"], DIALS["dp"]]
    for gi, grp in enumerate(groups):
        grp = [a for a in grp if a in S.index]
        # best value per column within each dial, compared as printed (Table conventions, Supplementary Sect. S-conventions)
        txt = {m_: [fmt.format(sc * S.loc[a, m_]) for a in grp] for m_, sc, fmt, _ in COLS}
        best = {m_: fn(float(v) for v in txt[m_]) for m_, _, _, fn in COLS}
        for ia, al in enumerate(grp):
            r = S.loc[al]; c_ = cfg_width(al)
            if gi == 2:
                name = f"width {c_}, dropout $p{{=}}{al.split('-p')[1] if '-p' in al else '0'}$"
            else:
                name = lab.get(al, f"width {c_}" + (" + w.d." if al.endswith("-wd") else ""))
            cells = [("\\textbf{%s}" % txt[m_][ia]) if float(txt[m_][ia]) == best[m_] else txt[m_][ia] for m_, _, _, _ in COLS]
            sd = f"{100 * r.seed_disagree:.1f}" if "seed_disagree" in r and not pd.isna(r.seed_disagree) else "--"
            f.write(name + " & " + " & ".join(cells) + f" & {sd}\\\\\n")
        if gi < len(groups) - 1:
            f.write("\\midrule\n")
    f.write("\\bottomrule\\end{tabular}\n")
with open(T / "macros_cifar.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
import shutil
for fn in ("tab_cifar.tex", "macros_cifar.tex"):
    shutil.copy(T / fn, T2_ / fn)
json.dump(MAC, open(ROOT / "results" / "macros_cifar.json", "w"), indent=1)
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from fig_cifar_dials import plot
    plot(S, DIALS, F / "fig_cifar_dials.pdf", LC)
except ImportError:
    pass
print(S[["test_acc", "N90", "gap", "mem_mean", "fcmi_mean", "ecmi_mean", "lira_adv", "UNL"]].round(3).to_string())
