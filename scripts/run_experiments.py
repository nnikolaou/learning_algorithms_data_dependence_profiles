"""Run tier-1 and/or tier-2 measures.

Usage:
  python scripts/run_experiments.py --tier 1 [--datasets a b] [--algos x y] [--only lc stability ...]
  python scripts/run_experiments.py --tier 2 [--draws 128]
  python scripts/run_experiments.py --tier 2 --ns 50 100 400 --draws 64      # f-CMI scaling with n
  python scripts/run_experiments.py --tier 1 --algos LR@tuned RF@tuned --lc-reps 3   # tuned scenario
  DDPROF_QUICK=1 python scripts/run_experiments.py --tier 1 --datasets wdbc    # smoke test
Results are written per (measure, dataset); rows of algorithms that are re-run are replaced
(upsert), rows of other algorithms are kept, so learners/scenarios can be added incrementally.
"""
import argparse, os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from ddprof import config as C, data, tier1, tier2
from ddprof.algorithms import PublicScaler

LC_OPTS = dict(grid=None, noise=True)       # set from the command line (--lc-grid, --no-noise)
TIER1 = {
    "lc": lambda *a, reps=C.LC_REPS: tier1.learning_curves(*a, noise=0.0, reps=reps, grid=LC_OPTS["grid"])
    + (tier1.learning_curves(*a, noise=C.LABEL_NOISE, reps=reps, grid=LC_OPTS["grid"]) if LC_OPTS["noise"] else []),
    "stability": lambda *a, reps=None: tier1.replace_one_stability(*a),
    "replicability": lambda *a, reps=None: tier1.replicability(*a),
    "compression": lambda *a, reps=None: tier1.compression(*a),
    "margin": lambda *a, reps=None: tier1.margin(*a),
    "conditions": lambda *a, reps=None: tier1.conditions(*a),         # v0.3
    "drift": None,                                                     # v0.4, needs the dataset name
    "rerun": lambda *a, reps=None: tier1.rerun(*a),                    # v0.6
    "stream": None,                                                    # v0.6, needs the dataset name
    "unlearning": None,                                                # v0.13, needs the dataset name (tier-2 raw)
}
DEFAULT_ONLY = ["lc", "stability", "replicability", "compression", "margin", "conditions", "drift"]


def upsert(df, path):
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old.algo.isin(df.algo.unique())]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def tier1_job(algo, Xp, yp, Xt, yt, sc, only, reps, ds=None, lc_opts=None):
    t = time.time()
    if lc_opts:
        LC_OPTS.update(lc_opts)
    out = {}
    for k, f in TIER1.items():
        if k not in only:
            continue
        if k == "drift":
            out[k] = [] if algo in tier1.STREAM_LEARNERS else tier1.temporal_drift(algo, ds)
        elif k == "stream":
            out[k] = tier1.prequential(algo, ds)
        elif k == "unlearning":
            out[k] = [] if algo in tier1.STREAM_LEARNERS else tier1.unlearning(algo, Xp, yp, Xt, yt, sc, ds)
        elif algo in tier1.STREAM_LEARNERS:
            out[k] = []                                   # river learners only take part in the stream comparison
        else:
            out[k] = f(algo, Xp, yp, Xt, yt, sc, reps=reps)
    out["wall"] = time.time() - t
    return algo, out


def tier2_job(algo, Xp, yp, Xt, yt, sc, ds, n, K, with_amip=True, ss_seed=0):
    t = time.time()
    res = tier2.run_supersample(algo, Xp, yp, Xt, yt, sc, n=n, K=K, seed=ss_seed)
    summ = dict(algo=algo, n=res["U"].shape[1], K=K, ss_seed=ss_seed)
    summ.update(tier2.fcmi(res)); summ.update(tier2.membership(res)); summ.update(tier2.lira(res))
    mem_s, infl, mem = tier2.memorisation(res); summ.update(mem_s)
    amip_rows = []
    if with_amip:
        amip_rows, amip_s = tier2.amip(algo, Xp, yp, Xt, yt, sc, res, infl); summ.update(amip_s)
        C.RAW.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(C.RAW / f"ss_{ds}_{algo}.npz", mem=mem, infl=infl, test_acc=res["test_acc"],
                            train_acc=res["train_acc"], U=res["U"], pairs=res["pairs"])
    summ["fit_time_mean"] = float(res["times"].mean())
    summ["wall"] = time.time() - t
    return algo, summ, amip_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, choices=[1, 2], required=True)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--algos", nargs="*")
    ap.add_argument("--only", nargs="*", default=DEFAULT_ONLY, help="tier-1 measures to (re)run (also: rerun, stream)")
    ap.add_argument("--lc-reps", type=int, default=C.LC_REPS)
    ap.add_argument("--draws", type=int, default=C.SS_DRAWS)
    ap.add_argument("--ns", type=int, nargs="*", help="tier 2 scaling mode: supersample sizes (no drop-robustness)")
    ap.add_argument("--ss-seeds", type=int, nargs="*", help="tier 2 reliability mode: extra supersample seeds")
    ap.add_argument("--lc-grid", type=int, nargs="*", help="learning-curve sizes (default: config.LC_GRID)")
    ap.add_argument("--no-noise", action="store_true", help="skip the label-noise learning curve")
    a = ap.parse_args()
    LC_OPTS.update(grid=a.lc_grid, noise=not a.no_noise)
    dss = a.datasets or (C.TIER1_DATASETS if a.tier == 1 else C.TIER2_DATASETS)
    algos = a.algos or C.ALGORITHMS
    out_dir = C.RESULTS / (f"tier{a.tier}" + ("_scaling" if a.ns else "_multi" if a.ss_seeds else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds in dss:
        t0 = time.time()
        X, y = data.load(ds)
        Xp, yp, Xt, yt = data.split(X, y)
        sc = PublicScaler().fit(Xp)              # "public" feature statistics used only by private learners
        if a.tier == 1:
            jobs = Parallel(n_jobs=C.N_JOBS)(delayed(tier1_job)(al, Xp, yp, Xt, yt, sc, a.only, a.lc_reps, ds, LC_OPTS) for al in algos)
            for key in a.only:
                df = pd.DataFrame([r for _, o in jobs for r in o[key]])
                if not len(df):
                    continue
                df.insert(0, "dataset", ds)
                upsert(df, out_dir / f"{key}_{ds}.csv")
            if "lc" in a.only and not (out_dir / f"majority_{ds}.csv").exists():
                maj = tier1.learning_curves("Majority", Xp, yp, Xt, yt, sc, reps=1)
                pd.DataFrame(maj).assign(dataset=ds).to_csv(out_dir / f"majority_{ds}.csv", index=False)
            walls = {al: o["wall"] for al, o in jobs}
        elif a.ss_seeds:
            jobs = Parallel(n_jobs=C.N_JOBS)(delayed(tier2_job)(al, Xp, yp, Xt, yt, sc, ds, C.N0, a.draws, False, sd)
                                             for sd in a.ss_seeds for al in algos)
            df = pd.DataFrame([s for _, s, _ in jobs]).assign(dataset=ds)
            path = out_dir / f"summary_{ds}.csv"
            if path.exists():
                old = pd.read_csv(path); key = set(zip(df.algo, df.ss_seed))
                old = old[[(al, z) not in key for al, z in zip(old.algo, old.ss_seed)]]
                df = pd.concat([old, df], ignore_index=True)
            df.to_csv(path, index=False)
            walls = {f"{al}@ss{s['ss_seed']}": s["wall"] for al, s, _ in jobs}
        elif a.ns:
            ns = [n for n in a.ns if 2 * n <= len(yp)]
            jobs = Parallel(n_jobs=C.N_JOBS)(delayed(tier2_job)(al, Xp, yp, Xt, yt, sc, ds, n, a.draws, False)
                                             for n in ns for al in algos)
            df = pd.DataFrame([s for _, s, _ in jobs]).assign(dataset=ds)
            path = out_dir / f"summary_{ds}.csv"
            if path.exists():
                old = pd.read_csv(path)
                key = set(zip(df.algo, df.n))
                old = old[[(al, n) not in key for al, n in zip(old.algo, old.n)]]
                df = pd.concat([old, df], ignore_index=True)
            df.to_csv(path, index=False)
            walls = {f"{al}@n{s['n']}": s["wall"] for al, s, _ in jobs}
        else:
            jobs = Parallel(n_jobs=C.N_JOBS)(delayed(tier2_job)(al, Xp, yp, Xt, yt, sc, ds, C.N0, a.draws) for al in algos)
            upsert(pd.DataFrame([s for _, s, _ in jobs]).assign(dataset=ds), out_dir / f"summary_{ds}.csv")
            upsert(pd.DataFrame([r for _, _, rr in jobs for r in rr]).assign(dataset=ds), out_dir / f"amip_{ds}.csv")
            walls = {al: s["wall"] for al, s, _ in jobs}
        wpath = out_dir / f"wall_{ds}.json"
        allw = json.load(open(wpath)) if wpath.exists() else {}
        allw.update(walls); json.dump(allw, open(wpath, "w"), indent=1)
        print(f"[tier{a.tier}{'-scaling' if a.ns else ''}] {ds}: {time.time() - t0:.0f}s  "
              f"slowest={max(walls, key=walls.get)} ({max(walls.values()):.0f}s)", flush=True)


if __name__ == "__main__":
    main()
