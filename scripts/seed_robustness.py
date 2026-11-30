"""v1.1: robustness of the main conclusions to the master seed, i.e. to the fixed train/test split of each dataset.
Compares the original results (master seed 0) with runs under two further master seeds (results_seed<k>/,
results_reg_seed<k>/) on the same subset of datasets and default learners. Writes macros_seeds.tex and
tab_seeds.tex to build/generated/."""
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
import sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import profiles as P
from ddprof import regression as RG

T = ROOT / "build" / "generated"
MEAS = ["SE", "STAB", "REP", "COMP", "LBLN", "CMI", "MIA", "MEM", "FRAG"]
PAIRS = [("SE", "MEM"), ("SE", "REP"), ("SE", "CMI"), ("STAB", "REP"), ("CMI", "MEM"), ("CMI", "MIA")]
MAC, _DIG = {}, dict(zip("0123456789", ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]))


def mac(name, val, fmt="{:.2f}"):
    name = "".join(_DIG.get(ch, ch) for ch in name.replace("N90", "Nninety"))
    MAC[name] = fmt.format(val) if isinstance(val, (float, np.floating)) else str(val)


def table(results, dss):
    R = P.load_all(results=results)
    if not len(R["lc"]):
        return None
    H = P.headline_table(R); H = H[(H.scenario == "default") & H.dataset.isin(dss)].copy()
    for m in MEAS:
        if m in H:
            H[m] = H.groupby("dataset")[m].rank()
    return H


def groups(domain, algos):
    if domain == "cls":
        dp = [a for a in algos if a.startswith("DP")]; noi = [a for a in algos if a in ("RR-LR", "Noisy-MLP")]
    else:
        dp = [a for a in algos if RG.FAMILY.get(a) == "private"]; noi = [a for a in algos if RG.FAMILY.get(a) == "noise"]
    ordi = [a for a in algos if a not in dp and a not in noi]
    return {"Ord": ordi, "OrdDP": ordi + dp, "All": algos}


rows, out = [], {}
for domain, base, pref in [("cls", "results", "results_seed"), ("reg", "results_reg", "results_reg_seed")]:
    runs = {k: ROOT / f"{pref}{k}" for k in (1, 2) if (ROOT / f"{pref}{k}" / "tier2").exists()}
    if not runs:
        continue
    dss = sorted(set.intersection(*[{p.name.split("summary_")[1][:-4] for p in (r / "tier2").glob("summary_*.csv")} for r in runs.values()]))
    Hs = {0: table(ROOT / base, dss), **{k: table(r, dss) for k, r in runs.items()}}
    Hs = {k: v for k, v in Hs.items() if v is not None}
    algos = sorted(set.intersection(*[set(h.algo) for h in Hs.values()]))
    G = groups(domain, algos); D = "" if domain == "cls" else "Rg"
    mac(f"Seed{D}NDatasets", len(dss), "{}"); mac(f"Seed{D}NAlgos", len(algos), "{}"); mac(f"Seed{D}NSeeds", len(Hs), "{}")
    # 1. learner profiles: mean within-dataset rank per axis, agreement across master seeds
    V = {k: h[h.algo.isin(algos)].groupby("algo")[[m for m in MEAS if m in h]].mean() for k, h in Hs.items()}
    taus, ax = [], {m: [] for m in MEAS}
    for a, b in itertools.combinations(V, 2):
        va, vb = V[a].loc[algos], V[b].loc[algos]
        taus.append(kendalltau(va.mean(axis=1), vb.mean(axis=1))[0])
        for m in MEAS:
            if m in va and m in vb:
                ax[m].append(kendalltau(va[m], vb[m])[0])
    axm = {m: float(np.mean(v)) for m, v in ax.items() if v}
    mac(f"Seed{D}TauOverall", float(np.mean(taus))); mac(f"Seed{D}TauAxisMin", min(axm.values()))
    mac(f"Seed{D}TauAxisMed", float(np.median(list(axm.values())))); mac(f"Seed{D}TauAxisMinName", min(axm, key=axm.get), "{}")
    # 2. headline correlations per learner set and seed
    signs = []
    for lab, keep in G.items():
        for p in PAIRS:
            vals = []
            for k, h in Hs.items():
                hh = h[h.algo.isin(keep)]
                vals.append(spearmanr(hh[p[0]], hh[p[1]], nan_policy="omit")[0])
            rows.append(dict(domain=domain, set=lab, pair=f"{p[0]}--{p[1]}", **{f"seed{k}": v for k, v in zip(Hs, vals)}))
            mac(f"Seed{D}{lab}{p[0]}{p[1]}Min", min(vals)); mac(f"Seed{D}{lab}{p[0]}{p[1]}Max", max(vals))
            signs.append(len(set(np.sign(np.round(vals, 2)))) == 1)
    mac(f"Seed{D}SignAgree", int(sum(signs)), "{}"); mac(f"Seed{D}NCorr", len(signs), "{}")
    out[domain] = dict(dss=dss, algos=algos, axes=axm)
    # 3. two-routes contrast per seed: ordinary SE--MEM minus pooled SE--MEM
    df = pd.DataFrame([r for r in rows if r["domain"] == domain])
    o = df[(df.set == "Ord") & (df.pair == "SE--MEM")].filter(like="seed").iloc[0]
    a = df[(df.set == "All") & (df.pair == "SE--MEM")].filter(like="seed").iloc[0]
    mac(f"Seed{D}RouteGapMin", float((o - a).min()))

df = pd.DataFrame(rows); df.to_csv(ROOT / "results" / "seed_robustness.csv", index=False)
lab = {"Ord": "ordinary", "OrdDP": "+ DP", "All": "all"}
with open(T / "tab_seeds.tex", "w") as f:
    f.write("\\begin{tabular}{lll" + "r" * 3 + "}\\toprule\nTask & learners & pair & split 0 & split 1 & split 2\\\\\\midrule\n")
    for dom in ["cls", "reg"]:
        d = df[df.domain == dom]
        for i, r in enumerate(d.itertuples()):
            name = ("classification" if dom == "cls" else "regression") if i == 0 else ""
            f.write(f"{name} & {lab[r.set]} & {r.pair} & " + " & ".join(f"{getattr(r, c):+.2f}" for c in ["seed0", "seed1", "seed2"] if hasattr(r, c)) + "\\\\\n")
        if dom == "cls" and len(df[df.domain == "reg"]):
            f.write("\\midrule\n")
    f.write("\\bottomrule\\end{tabular}\n")
with open(T / "macros_seeds.tex", "w") as f:
    for k, v in MAC.items():
        f.write(f"\\newcommand{{\\R{k}}}{{{v}}}\n")
json.dump(MAC, open(ROOT / "results" / "macros_seeds.json", "w"), indent=1)
print(json.dumps(MAC, indent=1)); print(json.dumps({k: v["axes"] for k, v in out.items()}, indent=1))
