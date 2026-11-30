"""Figure 'fig_unlearning'. Left: mean within-dataset rank of unlearning cost against mean rank of sample
efficiency, one point per learner, coloured by learner group. Right: unlearning cost against N@90 along the three
dials of the main study; the two ends of every dial are labelled. Label positions are set by hand so that no label
overlaps a point, a line, an axis or another label. Called by make_figures_v13.py; can also be run on its own
(reads results/unl_rank_means.csv and results/unl_dials_agg.csv)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
GCOL = {"ordinary": "#2E7D32", "dp": "#C62828", "noise": "#1565C0"}
DCOL = {"depth": "#9D755D", "eps": "#C62828", "noise": "#1565C0"}
DLAB = {"depth": "CART depth (capacity)", "eps": "DP-LR $\\varepsilon$ (privacy)", "noise": "noisy MLP $s$ (noise)"}
UNL_FLOOR = 0.005     # guard for the log axis (all medians are above it)

# left panel: label offsets in points (dx, dy, ha); unlisted learners get (4, 3, "left")
LEFT = {"LDA": (-5, 0, "right"), "LR": (-12, 11, "right"), "NB": (10, -10, "left"), "ET": (4, 1, "left"),
        "AdaBoost": (0, 7, "center"), "GBT": (4, 3, "left"), "RF": (4, 0, "left"), "MLP": (4, -3, "left"),
        "SGD-MLP": (4, 3, "left"), "CART": (4, 2, "left"), "DP-MLP(e=8)": (4, 0, "left"), "C-1NN": (4, 0, "left"),
        "RR-LR": (4, 0, "left"), "DP-MLP(e=1)": (0, 7, "center"), "Noisy-MLP": (4, 0, "left"), "SVM": (-5, 0, "right"),
        "DP-RF(e=8)": (-5, 0, "right"), "DP-LR(e=8)": (4, 3, "left"), "kNN": (4, -3, "left"), "DP-RF(e=1)": (-5, 0, "right"),
        "DP-LR(e=1)": (-5, -3, "right")}
# right panel: label positions in data coordinates (x in %, y, ha), keyed by (dial, value)
RIGHT = {("depth", 1.0): (0.03, 58, "left"), ("depth", 30.0): (6.0, 640, "left"),
         ("eps", 0.25): (0.035, 2400, "left"), ("eps", 1e9): (1.2, 150, "left"),
         ("noise", 0.0): (5.0, 250, "left"), ("noise", 256.0): (22.0, 2250, "center")}


def end_text(dial, v):
    if dial == "depth":
        return "depth " + ("unlimited" if v >= 30 else f"{v:g}")
    if dial == "eps":
        return "no noise" if v >= 1e8 else f"$\\varepsilon={v:g}$"
    return f"$s={v:g}$"


def plot(mr, aggs, out):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1))
    # ---- left
    a0 = ax[0]
    for a, r in mr.iterrows():
        col = GCOL[r.group]
        a0.scatter(r.SE, r.UNL, s=16, color=col, zorder=3)
        dx, dy, ha = LEFT.get(a, (4, 3, "left"))
        far = abs(dx) > 9 or abs(dy) > 9
        a0.annotate(a, (r.SE, r.UNL), xytext=(dx, dy), textcoords="offset points", fontsize=6, color=col, ha=ha, va="center",
                    zorder=4, arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=0, shrinkB=2) if far else None)
    a0.set_xlabel("mean rank, sample efficiency (SE)"); a0.set_ylabel("mean rank, unlearning cost (UNL)")
    a0.set_xlim(4.5, 19.5); a0.set_ylim(1, 23)
    hl = [Line2D([], [], marker="o", ls="", color=GCOL[g], ms=4, label=l) for g, l in
          [("ordinary", "ordinary"), ("dp", "DP"), ("noise", "noise (no guarantee)")]]
    a0.legend(handles=hl, fontsize=6, frameon=False, loc="upper left")
    # ---- right
    a1 = ax[1]
    for dial in ["depth", "eps", "noise"]:
        g = aggs[aggs.dial == dial].sort_values("val")
        x, y = np.maximum(100 * g.UNL.to_numpy(), UNL_FLOOR), g.N90.to_numpy()
        a1.plot(x, y, marker="o", ms=3, lw=1.2, color=DCOL[dial], label=DLAB[dial], zorder=2)
        for i in (0, len(g) - 1):
            v = g.val.iloc[i]
            a1.scatter(x[i], y[i], s=30, color=DCOL[dial], edgecolor="black", linewidth=0.6, zorder=4)
            tx, ty, ha = RIGHT.get((dial, v), (x[i] * 1.3, y[i], "left"))
            a1.annotate(end_text(dial, v), (x[i], y[i]), xytext=(tx, ty), textcoords="data", fontsize=6.3, color=DCOL[dial], ha=ha,
                        va="center", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=DCOL[dial], lw=0.6, shrinkA=1, shrinkB=3))
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlim(0.006, 120); a1.set_ylim(42, 3200)
    a1.set_xlabel("UNL, memorised deletions (%)"); a1.set_ylabel("N@90 (median)")
    a1.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    plot(pd.read_csv(ROOT / "results" / "unl_rank_means.csv", index_col=0), pd.read_csv(ROOT / "results" / "unl_dials_agg.csv"),
         ROOT / "figures" / "fig_unlearning.pdf")
    print("wrote figures/fig_unlearning.pdf")
