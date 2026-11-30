"""Running-example numbers for the paper: per-learner proxies on the spambase task (spam filter)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from ddprof import config as C, profiles as P

H = P.headline_table(P.load_all()); H = H[(H.scenario == "default") & (H.dataset == "spambase")].set_index("algo")
TAG = {"LR": "LR", "CART": "CART", "RF": "RF", "kNN": "kNN", "NB": "NB", "DP-LR(e=1)": "DPLR", "GBT": "GBT", "MLP": "MLP"}
out = []
for a, k in TAG.items():
    r = H.loc[a]
    vals = dict(Acc=f"{100 * r.plateau:.1f}", N=f"{r.N90:.0f}", Flip=f"{100 * r.flip:.1f}", Dis=f"{100 * r.disagree_shared:.1f}",
                Mem=f"{100 * r.mem_mean:.1f}", CMI=f"{r.fcmi_mean:.3f}", MIA=f"{100 * r.lira_adv:.1f}", Comp=f"{100 * r.ratio:.0f}",
                ESL=f"{r.ESL:.2f}", Drop=f"{100 * r.drop_auc:.1f}")
    for m, v in vals.items():
        out.append(f"\\newcommand{{\\Ex{k}{m}}}{{{v}}}")
L, Tr, D = H.loc["LR"], H.loc["CART"], H.loc["DP-LR(e=1)"]
out += [f"\\newcommand{{\\ExCARTMemRatio}}{{{Tr.mem_mean / L.mem_mean:.1f}}}", f"\\newcommand{{\\ExCARTNRatio}}{{{Tr.N90 / L.N90:.1f}}}",
        f"\\newcommand{{\\ExDPLRMemFactor}}{{{L.mem_mean / max(D.mem_mean, 1e-6):.0f}}}", f"\\newcommand{{\\ExDPLRNRatio}}{{{D.N90 / L.N90:.1f}}}"]
open(C.ROOT / "paper" / "macros_example.tex", "w").write("\n".join(out) + "\n")
print("\n".join(out))
