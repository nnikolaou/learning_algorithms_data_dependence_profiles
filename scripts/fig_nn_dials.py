"""Figure 'fig_nn_dials': memorisation and unlearning cost against N@90 along the neural dials (width without and
with weight decay, dropout). The two ends of every dial are labelled; label positions are set by hand (data
coordinates) so that every label is legible and joined to its point by a leader line. Called by
make_figures_v14.py; can also be run on its own (reads results/nn_dials.csv)."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DIALS = [("width", "#9D755D", "width $H$, no weight decay", "H"), ("width_wd", "#2E7D32", "width $H$, weight decay $10^{-2}$", "H"),
         ("dropout", "#1565C0", "dropout rate $p$ (at $H=128$)", "p")]
# label text positions (x, y, horizontal alignment) per panel, keyed by (dial, value)
POS = {
    "mem_mean": {("width", 2): (7.9, 395, "left"), ("width", 512): (12.0, 440, "center"),
                 ("width_wd", 2): (5.9, 282, "left"), ("width_wd", 512): (6.05, 580, "center"),
                 ("dropout", 0): (10.2, 935, "right"), ("dropout", 0.75): (4.95, 470, "center")},
    "UNL": {("width", 2): (3.55, 320, "left"), ("width", 512): (4.45, 535, "left"),
            ("width_wd", 2): (5.2, 272, "left"), ("width_wd", 512): (8.05, 580, "left"),
            ("dropout", 0): (4.6, 940, "left"), ("dropout", 0.75): (7.55, 300, "right")},
}
LIM = {"mem_mean": ((3.8, 13.2), (245, 1050)), "UNL": ((3.0, 9.1), (245, 1050))}


def plot(D, out):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, (m, xl) in zip(axs, [("mem_mean", "memorisation (%)"), ("UNL", "UNL, memorised deletions (%)")]):
        for dial, col, lab, sym in DIALS:
            agg = D[D.dial == dial].groupby("val")[["N90", m]].median().reset_index().sort_values("val")
            x, y = 100 * agg[m].to_numpy(), agg.N90.to_numpy()
            ax.plot(x, y, marker="o", ms=3, lw=1.2, color=col, label=lab, zorder=2)
            for i in (0, len(agg) - 1):
                v = agg.val.iloc[i]
                ax.scatter(x[i], y[i], s=30, color=col, edgecolor="black", linewidth=0.6, zorder=4)
                tx, ty, ha = POS[m].get((dial, v), (x[i], y[i] * 1.08, "center"))
                txt = f"${sym}={v:g}$" + (" (= $H=128$)" if dial == "dropout" and v == 0 else "")
                ax.annotate(txt, (x[i], y[i]), xytext=(tx, ty), textcoords="data", fontsize=6.5, color=col, ha=ha,
                            va="center", zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=3))
        ax.set_xlim(*LIM[m][0]); ax.set_yscale("log"); ax.set_ylim(*LIM[m][1])
        ax.set_xlabel(xl); ax.set_ylabel("N@90 (median)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    plot(pd.read_csv(ROOT / "results" / "nn_dials.csv"), ROOT / "figures" / "fig_nn_dials.pdf")
    print("wrote figures/fig_nn_dials.pdf")
