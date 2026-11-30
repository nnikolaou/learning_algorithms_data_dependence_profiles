"""Figure 'fig_noise_dial': memorisation and N@90 of all SGD-trained MLPs against their noise-to-signal ratio.
Called by make_figures_v9.py; can also be run on its own (reads results/noise_dial.csv). Labels are placed with
hand-tuned offsets (in points) so that they do not overlap; unlisted labels go up and to the right."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
COL = {"dial": "#1565C0", "dp": "#C62828", "twin": "#2E7D32"}


def kind(a):
    return "dp" if a.startswith("DP") else ("twin" if a == "SGD-MLP" else "dial")


def label(a):
    if a.startswith("Noisy-MLP(s="):
        return "s=" + a.split("s=")[1].rstrip(")")
    return {"Noisy-MLP": "noisy MLP (main)", "SGD-MLP": "SGD-MLP (no noise)",
            "DP-MLP(e=1)": "DP-MLP ε=1", "DP-MLP(e=8)": "DP-MLP ε=8"}.get(a, a)


OFF = {  # (dx, dy) in points, per panel
    "mem_mean": {"Noisy-MLP(s=0)": (0, 6), "SGD-MLP": (6, 3), "Noisy-MLP(s=1)": (-6, -11), "Noisy-MLP": (-62, 6),
                 "Noisy-MLP(s=4)": (6, -2), "Noisy-MLP(s=16)": (6, 0), "DP-MLP(e=8)": (6, -2), "Noisy-MLP(s=64)": (-30, 0),
                 "DP-MLP(e=1)": (-8, 9), "Noisy-MLP(s=256)": (-36, -2)},
    "N90": {"Noisy-MLP(s=0)": (0, 6), "SGD-MLP": (6, 3), "Noisy-MLP(s=1)": (-4, -12), "Noisy-MLP": (-66, 6),
            "Noisy-MLP(s=4)": (6, -4), "Noisy-MLP(s=16)": (6, -2), "Noisy-MLP(s=64)": (-30, -2), "DP-MLP(e=8)": (6, -2),
            "Noisy-MLP(s=256)": (-38, 3), "DP-MLP(e=1)": (5, -9)},
}
X0 = 0.05   # position of noise-free learners (NSR = 0) on the log axis


def plot(allm, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, (m, lab) in zip(axs, [("mem_mean", "memorisation"), ("N90", "N@90")]):
        x = allm.groupby("algo")[["nsr", m]].median()
        x["xp"] = np.where(x.nsr <= 0, X0, np.maximum(x.nsr, X0))
        dial = x[x.index.str.startswith("Noisy-MLP(s=")].copy()
        dial["s"] = dial.index.str.extract(r"s=([0-9.]+)", expand=False).astype(float).to_numpy()
        dial = dial.sort_values("s")
        ax.plot(dial.xp, dial[m], color=COL["dial"], lw=0.8, alpha=0.5, zorder=1)
        for a, r in x.iterrows():
            k = kind(a)
            ax.scatter(r.xp, r[m], s=22 if a == "Noisy-MLP" else 16, color=COL[k], zorder=3,
                       marker="D" if a == "Noisy-MLP" else "o", edgecolor="white", linewidth=0.4)
            dx, dy = OFF.get(m, {}).get(a, (5, 3))
            far = abs(dx) > 20 or abs(dy) > 10
            ax.annotate(label(a), (r.xp, r[m]), xytext=(dx, dy), textcoords="offset points", fontsize=6, color=COL[k],
                        va="center", zorder=4,
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.4, shrinkA=0, shrinkB=2) if far else None)
        ax.set_xscale("log"); ax.set_xlim(0.03, 600)
        ax.set_xticks([X0, 1, 10, 100]); ax.set_xticklabels(["0", "1", "10", "100"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("noise-to-signal ratio (median)"); ax.set_ylabel(lab + " (median)")
        if m == "N90":
            ax.set_yscale("log")
        ax.margins(y=0.15)
    handles = [Line2D([], [], marker="o", ls="-", color=COL["dial"], ms=4, lw=0.8, label="noisy MLP, noise-scale dial $s$ (no guarantee)"),
               Line2D([], [], marker="D", ls="", color=COL["dial"], ms=4, label="main noisy MLP (no guarantee)"),
               Line2D([], [], marker="o", ls="", color=COL["dp"], ms=4, label="DP-MLP (DP-SGD)"),
               Line2D([], [], marker="o", ls="", color=COL["twin"], ms=4, label="noise-free twin")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    D = pd.read_csv(ROOT / "results" / "noise_dial.csv")
    plot(D, ROOT / "figures" / "fig_noise_dial.pdf")
    print("wrote figures/fig_noise_dial.pdf")
