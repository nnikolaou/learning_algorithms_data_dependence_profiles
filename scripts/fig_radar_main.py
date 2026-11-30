"""Compact radar figure for the main paper ('fig_radar_main'): the rank profiles of six representative learners in
one row -- the three learners of the running example (LR, full-depth CART, DP-LR at eps=1) and three further
ordinary learners spanning the range (NB, SVM, RF). The full set of 21 profiles is fig_radar (appendix).
Reads results/rank_vectors.csv; called by make_figures.py and runnable on its own."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import profiles as P

SEL = [("DP-LR(e=1)", "#7F7F7F"), ("NB", "#4C78A8"), ("LR", "#72B7B2"), ("SVM", "#E45756"), ("RF", "#54A24B"), ("CART", "#9D755D")]


def plot(V, out):
    S = P.radar_scores(V); cols = list(S.columns); med = S.median(axis=0).to_numpy()
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    fig, axs = plt.subplots(1, len(SEL), subplot_kw=dict(polar=True), figsize=(7.2, 1.75))
    for ax, (al, col) in zip(axs, SEL):
        v = S.loc[al].to_numpy()
        ax.fill(ang + ang[:1], np.r_[med, med[0]], color="#BBBBBB", alpha=0.3, lw=0)
        ax.plot(ang + ang[:1], np.r_[v, v[0]], color=col, lw=1.3)
        ax.fill(ang + ang[:1], np.r_[v, v[0]], color=col, alpha=0.30)
        ax.set_ylim(0, 1); ax.set_yticks([0.5, 1]); ax.set_yticklabels([])
        ax.set_xticks(ang); ax.set_xticklabels(cols, fontsize=4.8); ax.tick_params(pad=-3)
        ax.set_title(f"{al}\n(overall rank {V.loc[al, 'overall']:.1f})", fontsize=6.3, pad=4)
    fig.tight_layout(w_pad=0.2); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    plot(pd.read_csv(ROOT / "results" / "rank_vectors.csv", index_col=0), ROOT / "figures" / "fig_radar_main.pdf")
    print("wrote figures/fig_radar_main.pdf")
