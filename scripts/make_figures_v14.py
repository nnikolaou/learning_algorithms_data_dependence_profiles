"""Iteration-0.14 analyses: width dial (with / without weight decay) and dropout dial for a one-hidden-layer MLP.
Tests whether the two routes and the unlearning results carry over inside a neural family: widening (capacity) and
dropout (per-example noise). Writes figures, tables and build/generated/macros_v14.tex."""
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
_DIG = dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = name.replace("N90", "Nninety")
    name = "".join(_DIG.get(ch, ch) for ch in name if ch.isalnum())
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


RD = P.load_all(results=C.ROOT / "results_dial")
lc, maj = RD["lc"], RD["maj"]
isnn = lambda a: a.startswith("MLP-h") or a.startswith("MLP-p")
rows = []
for (ds, al), g in lc[(lc.noise == 0) & lc.algo.map(isnn)].groupby(["dataset", "algo"]):
    b = maj[maj.dataset == ds].acc.mean()
    m = g.groupby("n").acc.mean(); ns, a = m.index.to_numpy(float), m.to_numpy()
    gain = a.max() - b
    rows.append(dict(dataset=ds, algo=al, N90=P._loginterp_n(ns, a, b + 0.9 * gain) if gain > 0.01 else ns[-1], plateau=a.max()))
D = pd.DataFrame(rows)
D = D.merge(RD["stab"].groupby(["dataset", "algo"]).flip.mean().reset_index(), on=["dataset", "algo"], how="left")
D = D.merge(RD["rep"].assign(disagree=lambda x: 1 - x.agree_shared)[["dataset", "algo", "disagree"]], on=["dataset", "algo"], how="left")
ss = RD["ss"]; ss = ss[ss.algo.map(isnn)]
D = D.merge(ss[["dataset", "algo", "mem_mean", "fcmi_mean", "lira_adv", "gen_gap"]], on=["dataset", "algo"], how="left")
u = P._read(C.ROOT / "results_dial" / "tier1" / "unlearning_*.csv")
if len(u):
    u = u[u.algo.map(isnn)]
    D = D.merge(u[u.kind == "memorised"].groupby(["dataset", "algo"]).disagree.mean().rename("UNL").reset_index(), on=["dataset", "algo"], how="left")


def parse(a):
    if a.startswith("MLP-h"):
        return ("width_wd" if a.endswith("-wd") else "width"), float(a[5:].split("-")[0])
    return "dropout", float(a[5:])


D["dial"], D["val"] = zip(*D.algo.map(parse))
nsr = C.ROOT / "results_dial" / "nsr_dropout.csv"
if nsr.exists():
    N = pd.read_csv(nsr).groupby(["dataset", "algo"]).nsr.median().reset_index()
    D = D.merge(N, on=["dataset", "algo"], how="left")
D.to_csv(C.RESULTS / "nn_dials.csv", index=False)
mac("NNNDatasets", D.dataset.nunique(), "{}")
METRICS = [("N90", "Nninety"), ("mem_mean", "Mem"), ("fcmi_mean", "CMI"), ("lira_adv", "MIA"), ("flip", "Flip"), ("disagree", "Rep"), ("UNL", "Unl"), ("gen_gap", "Gap")]
for dial, k in [("width", "Width"), ("width_wd", "WidthWd"), ("dropout", "Drop")]:
    g = D[D.dial == dial]
    for m, mk in METRICS:
        if m not in g:
            continue
        rs = [spearmanr(h.val, h[m])[0] for _, h in g.groupby("dataset") if h[m].nunique() > 1]
        mac(f"NN{k}{mk}", float(np.nanmedian(rs)))
    agg = g.groupby("val")[[c for c, _ in METRICS if c in g] + ["plateau"] + (["nsr"] if "nsr" in g else [])].median()
    for v, r in agg.iterrows():
        vk = f"{v:g}".replace(".", "p")
        mac(f"NN{k}{vk}Nninety", r.N90, "{:.0f}"); mac(f"NN{k}{vk}Mem", 100 * r.mem_mean, "{:.1f}")
        mac(f"NN{k}{vk}Acc", 100 * r.plateau, "{:.1f}")
        if "UNL" in r:
            mac(f"NN{k}{vk}Unl", 100 * r.UNL, "{:.1f}")
        if "nsr" in r and not np.isnan(r.nsr):
            mac(f"NN{k}{vk}NSR", r.nsr, "{:.2f}")
# weight decay at fixed width: does it reduce dependency?
pw = D[D.dial.isin(["width", "width_wd"])].pivot_table(index=["dataset", "val"], columns="dial", values=["mem_mean", "N90", "UNL"]).dropna()
mac("NNWdMemDown", 100 * float((pw[("mem_mean", "width_wd")] < pw[("mem_mean", "width")]).mean()), "{:.0f}")
mac("NNWdNDown", 100 * float((pw[("N90", "width_wd")] <= pw[("N90", "width")]).mean()), "{:.0f}")

# tables
with open(T / "tab_nn_dials.tex", "w") as f:
    f.write("\\begin{tabular}{llrrrrrrr}\\toprule\nDial & setting & acc.\\ (\\%) & N@90 & flip (\\%) & f-CMI & MEM (\\%) & LiRA adv.\\ (\\%) & UNL (\\%)\\\\\\midrule\n")
    for dial, nm, lab in [("width", "width", "$H={}$"), ("width_wd", "width + w.d.", "$H={}$"), ("dropout", "dropout", "$p={}$")]:
        agg = D[D.dial == dial].groupby("val")[["plateau", "N90", "flip", "fcmi_mean", "mem_mean", "lira_adv", "UNL"]].median()
        for v, r in agg.iterrows():
            f.write(f"{nm} & {lab.format(f'{v:g}')} & {100 * r.plateau:.1f} & {r.N90:.0f} & {100 * r.flip:.1f} & {r.fcmi_mean:.3f} & {100 * r.mem_mean:.1f} & {100 * r.lira_adv:.1f} & {100 * r.UNL:.2f}\\\\\n")
        if dial != "dropout":
            f.write("\\midrule\n")
    f.write("\\bottomrule\\end{tabular}\n")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fig_nn_dials import plot as _plot_nn_dials
_plot_nn_dials(D, F / "fig_nn_dials.pdf")

with open(C.ROOT / "build" / "generated" / "macros_v14.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(C.RESULTS / "macros_v14.json", "w"), indent=1)
print(json.dumps(MAC, indent=1))
