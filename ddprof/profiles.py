"""Headline measures, within-dataset ranks, rank vectors and radar scores.

Every headline is oriented so that LOWER = LESS data-dependent. Ranks are computed within each
dataset (1 = least data-dependent; ties averaged) and averaged across datasets to give each
algorithm's rank vector. Radar score = (M - mean rank) / (M - 1) in [0, 1]; 1 = least dependent.
"""
from . import plotlabels  # noqa: F401  (learner names with epsilon in figures)
import glob
import numpy as np
import pandas as pd
from . import config as C

MEASURES = {   # key: (label, family, tier)
    "SE":    ("Sample efficiency\n(N@90)", "0 Sample efficiency", 1),
    "STAB":  ("Replace-one\nstability", "1 Stability", 1),
    "REP":   ("Replicability", "2 Replicability", 1),
    "COMP":  ("Compression\n(k*/n)", "5 Compression", 1),
    "LBLN":  ("Label-noise\nrobustness", "8 Label-noise robustness", 1),
    "CMI":   ("f-CMI", "3 Information", 2),
    "MIA":   ("Membership\nprivacy", "4 Privacy", 2),
    "MEM":   ("Memorisation", "6 Memorisation", 2),
    "FRAG":  ("Drop-robustness", "7 Finite-sample robustness", 2),
}
SHORT = {k: v[0].replace("\n", " ") for k, v in MEASURES.items()}


def _read(pattern):
    fs = sorted(glob.glob(str(pattern)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def split_name(algo):
    base, _, scen = str(algo).partition("@")
    return base, (scen or "default")


def load_all(results=None):
    R = results or C.RESULTS
    t1, t2 = R / "tier1", R / "tier2"
    out = dict(lc=_read(t1 / "lc_*.csv"), stab=_read(t1 / "stability_*.csv"), rep=_read(t1 / "replicability_*.csv"),
               comp=_read(t1 / "compression_*.csv"), maj=_read(t1 / "majority_*.csv"),
               margin=_read(t1 / "margin_*.csv"), ss=_read(t2 / "summary_*.csv"), amip=_read(t2 / "amip_*.csv"),
               scaling=_read(R / "tier2_scaling" / "summary_*.csv"))
    for k, df in out.items():
        if len(df) and "algo" in df and k != "maj":
            b = df.algo.map(split_name)
            df["base"], df["scenario"] = [x[0] for x in b], [x[1] for x in b]
    return out


def _loginterp_n(ns, acc, target):
    """Smallest n (log-linear interpolation) at which the monotone envelope of acc reaches target."""
    env = np.maximum.accumulate(acc)
    if env[0] >= target:
        return ns[0]
    j = np.argmax(env >= target)
    if env[j] < target:
        return np.nan
    l0, l1 = np.log(ns[j - 1]), np.log(ns[j])
    a0, a1 = env[j - 1], env[j]
    return float(np.exp(l0 + (target - a0) / (a1 - a0) * (l1 - l0))) if a1 > a0 else ns[j]


def curve_measures(lc, maj):
    rows = []
    for (ds, al), g in lc.groupby(["dataset", "algo"]):
        base = maj[maj.dataset == ds].acc.mean()
        clean = g[g.noise == 0].groupby("n").acc.mean()
        noisy = g[g.noise > 0].groupby("n").acc.mean()
        ns, a = clean.index.to_numpy(float), clean.to_numpy()
        plateau = a.max()
        gain = plateau - base
        target = base + C.N_AT * gain
        n90 = _loginterp_n(ns, a, target) if gain > 0.01 else ns[-1]
        n_eval = ns[-2]
        acc_noisy = noisy.loc[n_eval]
        n_clean = _loginterp_n(ns, a, acc_noisy)
        if np.isnan(n_clean):
            n_clean = ns[-1]
        esl = float(np.clip(1 - n_clean / n_eval, 0, 1))
        rows.append(dict(dataset=ds, algo=al, base=base, plateau=plateau, curve_ns=ns, curve_acc=a, acc_small=a[0], N90=n90,
                         N90_norm=np.log(n90) / np.log(ns[-1]), ESL=esl, acc_noisy=acc_noisy,
                         acc_clean_eval=clean.loc[n_eval], n_eval=n_eval,
                         noisy2n_minus_clean=(noisy.loc[ns[-1]] - clean.loc[n_eval]),
                         fit_time_max_n=g[(g.noise == 0) & (g.n == g.n.max())].fit_time.mean(), n_max=ns[-1]))
    df = pd.DataFrame(rows)
    df["scenario"] = df.algo.map(lambda a: split_name(a)[1])
    best = df.groupby(["dataset", "scenario"]).plateau.transform("max")
    # secondary: N@90 w.r.t. the BEST algorithm's plateau gain (censored at 2 n_max if never reached)
    tgt = df.base + C.N_AT * (best - df.base)
    df["N90_best"] = [(_loginterp_n(r.curve_ns, r.curve_acc, t) if not np.isnan(_loginterp_n(r.curve_ns, r.curve_acc, t))
                       else 2 * r.n_max) for r, t in zip(df.itertuples(), tgt)]
    df = df.drop(columns=["curve_ns", "curve_acc"])
    aulc = []
    for (ds, al), g in lc[lc.noise == 0].groupby(["dataset", "algo"]):
        b = maj[maj.dataset == ds].acc.mean()
        bp = best[(df.dataset == ds) & (df.algo == al)].iloc[0]
        a = g.groupby("n").acc.mean().to_numpy()
        aulc.append(dict(dataset=ds, algo=al, AULC=float(np.mean((a - b) / max(bp - b, 1e-9)))))
    return df.merge(pd.DataFrame(aulc), on=["dataset", "algo"])


def headline_table(R):
    cm = curve_measures(R["lc"], R["maj"])
    st = R["stab"].groupby(["dataset", "algo"]).agg(flip=("flip", "mean"), flip_max=("flip", "max"),
                                                    dacc=("dacc", "mean")).reset_index()
    rp = R["rep"].copy(); rp["disagree_shared"] = 1 - rp.agree_shared; rp["churn_indep"] = 1 - rp.agree_indep
    rp["seed_only_disagree"] = 1 - rp.agree_seed_only
    H = (cm.merge(st, on=["dataset", "algo"]).merge(rp.drop(columns=["base", "scenario"]), on=["dataset", "algo"])
         .merge(R["comp"].drop(columns=["base", "scenario"]), on=["dataset", "algo"]))
    H["base"] = H.algo.map(lambda a: split_name(a)[0])
    if len(R["ss"]):
        H = H.merge(R["ss"].drop(columns=["base", "scenario", "n", "K"], errors="ignore"), on=["dataset", "algo"], how="left")
    H["SE"], H["STAB"], H["REP"] = H.N90, H.flip, H.disagree_shared
    H["COMP"], H["LBLN"] = H.ratio, H.ESL
    if len(R["amip"]):
        am = R["amip"].groupby(["dataset", "algo"]).agg(drop_auc=("drop_influential", "mean"),
                                                        drop_auc_random=("drop_random", "mean")).reset_index()
        H = H.merge(am, on=["dataset", "algo"], how="left")
    if "fcmi_mean" in H:
        H["CMI"], H["MEM"] = H.fcmi_mean, H.mem_mean
        H["MIA"] = H.lira_adv if "lira_adv" in H else H.mia_adv     # v0.2: likelihood-ratio attack
        H["FRAG"] = H.drop_auc     # mean accuracy loss when the top-f influential points are dropped
    return H


def ranks(H, measures=None):
    """Within-(dataset, scenario) ranks. Pass H restricted to one scenario for a profile."""
    measures = [m for m in (measures or MEASURES) if m in H]
    Rk = H[["dataset", "algo", "base", "scenario"]].copy()
    g = H.groupby(["dataset", "scenario"])
    for m in measures:
        Rk[m] = g[m].rank(method="average", na_option="keep")
    Rk["ACC"] = g["plateau"].rank(ascending=False, method="average")
    Rk["SEb"] = g["N90_best"].rank(method="average")
    return Rk


def rank_vectors(Rk, by="algo"):
    cols = [c for c in MEASURES if c in Rk]
    V = Rk.groupby(by)[cols + ["ACC"]].mean()
    V["overall"] = V[cols].mean(1)
    return V.sort_values("overall")


def radar_scores(V):
    cols = [c for c in MEASURES if c in V]
    M = len(V)
    return (M - V[cols]) / (M - 1)
