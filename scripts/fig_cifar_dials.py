"""Figure 'fig_cifar_dials'. Left: memorisation against N@90 along the four CIFAR-10 dials (ends of each dial
labelled in the dial's colour). Right: learning curves of DP-SGD and its noise-free twin, which show the sample cost
of the noise route directly. Called by make_figures_cifar.py."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter

COL = {"width": "#9D755D", "width_wd": "#2E7D32", "dropout": "#6A1B9A", "dp": "#C62828"}
LAB = {"width": "CNN width $c$", "width_wd": "width $c$ + weight decay", "dropout": "dropout $p$ (at $c=32$)",
       "dp": "DP-SGD (at $c=16$)"}
END = {"CNN-w8": "$c=8$", "CNN-w64": "$c=64$", "CNN-w8-wd": "$c=8$", "CNN-w64-wd": "$c=64$",
       "CNN-w32-p0.5": "$p=0.5$", "CNN-w16-clip": "no noise", "CNN-w16-dp8": "$\\varepsilon=8$",
       "CNN-w16-dp1": "$\\varepsilon=1$"}
# label offsets in points (dx, dy, ha), chosen after inspecting the data so that labels do not overlap
POS = {"CNN-w8": (-8, 8, "right"), "CNN-w64": (6, 7, "left"), "CNN-w8-wd": (4, -11, "left"),
       "CNN-w64-wd": (7, -4, "left"), "CNN-w32-p0.5": (-8, -6, "right"), "CNN-w16-clip": (-4, -11, "right"),
       "CNN-w16-dp8": (8, 2, "left"), "CNN-w16-dp1": (8, 4, "left")}
LCS = [("CNN-w16-clip", "no noise (twin)", "#555555", "-"), ("CNN-w16-dp8", "$\\varepsilon=8$", "#C62828", "--"),
       ("CNN-w16-dp1", "$\\varepsilon=1$", "#C62828", ":")]


def plot(S, DIALS, out, LC=None):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    for d, al in DIALS.items():
        al = [a for a in al if a in S.index]
        if len(al) < 2:
            continue
        x, y = 100 * S.loc[al, "mem_mean"].to_numpy(), S.loc[al, "N90"].to_numpy()
        ax.plot(x, y, marker="o", ms=3, lw=1.2, color=COL[d], label=LAB[d], zorder=2)
        for i, a in enumerate(al):
            if a not in END:
                continue
            ax.scatter(x[i], y[i], s=28, color=COL[d], edgecolor="black", linewidth=0.6, zorder=4)
            dx, dy, ha = POS.get(a, (5, 6, "left"))
            ax.annotate(END[a], (x[i], y[i]), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                        color=COL[d], ha=ha, va="center", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color=COL[d], lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_yscale("log"); ax.set_xlabel("memorisation (%)"); ax.set_ylabel("N@90 (images)")
    t = [700, 1000, 1500]
    ax.yaxis.set_major_locator(FixedLocator(t)); ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in t]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(-3, 47); ax.set_ylim(620, 1950)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=6.3, frameon=False)
    ax.set_title("(a) dials", fontsize=8, loc="left", pad=22)
    ax = axs[1]
    if LC is not None:
        cur = LC.groupby(["algo", "n"]).acc.mean().unstack()
        for al, lab, c, ls in LCS:
            if al in cur.index:
                ax.plot(cur.columns, 100 * cur.loc[al], ls=ls, color=c, marker="o", ms=3, lw=1.3, label=lab)
        ax.axhline(10, color="grey", lw=0.6, ls="-."); ax.text(130, 11, "chance", fontsize=6, color="grey")
        ax.set_xscale("log"); ax.set_xlabel("training images $n$"); ax.set_ylabel("test accuracy (%)")
        ax.set_xticks([125, 250, 500, 1000, 2000]); ax.set_xticklabels(["125", "250", "500", "1000", "2000"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="upper left", fontsize=6.5, frameon=False)
        ax.set_title("(b) DP-SGD learning curves", fontsize=8, loc="left", pad=22)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)
