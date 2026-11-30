"""Figure 'fig_reg_dials': regression dials, memorisation (left) and unlearning cost (right) against N@90. The two
ends of every dial are labelled; label positions are set by hand (data coordinates) so that every label is legible
and joined to its point by a leader line. Memorisation can be negative for very noisy learners, so its axis is
linear. Called by make_figures_reg.py; can also be run on its own
(reads results/reg_dials.csv)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DIALS = [("depth", "#9D755D", "CART depth (capacity)"), ("eps", "#C62828", "DP-SSP $\\varepsilon$ (privacy)"),
         ("noise", "#1565C0", "noisy MLP $s$ (noise)"), ("width_wd", "#2E7D32", "MLP width $H$ + weight decay"),
         ("dropout", "#6A1B9A", "MLP dropout $p$")]
POS = {
    "mem_mean": {("eps", 0.25): (-2.07, 2900, "center"), ("eps", 1e9): (-0.8, 30, "right"),
                 ("noise", 0.0): (12.5, 170, "center"), ("noise", 256.0): (8.0, 2900, "center"),
                 ("depth", 1.0): (6.0, 40, "left"), ("depth", 30.0): (29.5, 200, "center"),
                 ("width_wd", 2.0): (6.5, 100, "left"), ("width_wd", 512.0): (14.0, 750, "center"),
                 ("dropout", 0.0): (21.0, 750, "center"), ("dropout", 0.75): (-1.5, 300, "center")},
    "UNL": {("eps", 0.25): (0.62, 2900, "left"), ("eps", 1e9): (2.5, 36, "left"),
            ("noise", 0.0): (8.0, 900, "center"), ("noise", 256.0): (853, 2900, "center"),
            ("depth", 1.0): (0.6, 120, "center"), ("depth", 30.0): (9.5, 160, "center"),
            ("width_wd", 2.0): (11, 85, "center"), ("width_wd", 512.0): (13, 650, "center"),
            ("dropout", 0.0): (40, 500, "left"), ("dropout", 0.75): (25, 110, "center")},
}
LIM = {"mem_mean": ((-6.5, 34), (22, 4200)), "UNL": ((0.3, 2500), (22, 4200))}


def end_text(dial, v):
    if dial == "depth":
        return "depth " + ("$\\infty$" if v >= 30 else f"{v:g}")
    if dial == "eps":
        return "no noise" if v >= 1e8 else f"$\\varepsilon={v:g}$"
    if dial == "noise":
        return f"$s={v:g}$" + (" (diverged)" if v >= 256 else "")
    if dial == "width_wd":
        return f"$H={v:g}$"
    return f"$p={v:g}$"


def plot(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.8))
    for ax, (m, xl) in zip(axs, [("mem_mean", "memorisation ($10^{-2}\\sigma_y^2$)"), ("UNL", "UNL ($10^{-2}\\sigma_y$)")]):
        for dial, col, lab in DIALS:
            g = D[D.dial == dial].groupby("val")[["N90", m]].median().reset_index().sort_values("val")
            if not len(g):
                continue
            x, y = 100 * g[m].to_numpy(), g.N90.to_numpy()
            ax.plot(x, y, marker="o", ms=3, lw=1.2, color=col, label=lab, zorder=2)
            for i in (0, len(g) - 1):
                v = g.val.iloc[i]
                ax.scatter(x[i], y[i], s=30, color=col, edgecolor="black", linewidth=0.6, zorder=4)
                tx, ty, ha = POS[m].get((dial, v), (x[i], y[i] * 1.25, "center"))
                ax.annotate(end_text(dial, v), (x[i], y[i]), xytext=(tx, ty), textcoords="data", fontsize=6.3, color=col, ha=ha,
                            va="center", zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=3))
        if m == "mem_mean":
            ax.axvline(0, color="0.8", lw=0.6, zorder=0)
        else:
            ax.set_xscale("log")
        ax.set_yscale("log"); ax.set_xlim(*LIM[m][0]); ax.set_ylim(*LIM[m][1])
        ax.set_xlabel(xl); ax.set_ylabel("N@90 (median)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, fontsize=6.3, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    plot(pd.read_csv(ROOT / "results" / "reg_dials.csv"), ROOT / "figures" / "fig_reg_dials.pdf")
    print("wrote figures/fig_reg_dials.pdf")
