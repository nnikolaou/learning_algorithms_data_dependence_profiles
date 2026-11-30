"""Run the regression version of the study (v0.15). Results go to results_reg/ (or $DDPROF_RESULTS_REG) in the
classification schema, so ddprof.profiles works on them unchanged.

  python scripts/run_regression.py --tier 1 --only lc stability replicability compression conditions unlearning
  python scripts/run_regression.py --tier 2 [--draws 64] [--ns 500 1000 2000] [--ss-seeds 1 2]
  python scripts/run_regression.py --tier 1 --only drift stream --datasets 564_fried~pc1 ...
"""
import argparse, os, sys, time, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ddprof import config as C, regression as RG
from ddprof.algorithms import PublicScaler

OUT = C.ROOT / os.environ.get("DDPROF_RESULTS_REG", "results_reg")


def upsert(df, path, keys=("algo",)):
    if path.exists():
        old = pd.read_csv(path)
        k = set(map(tuple, df[list(keys)].astype(str).values))
        old = old[[tuple(r) not in k for r in old[list(keys)].astype(str).values]]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def t1_job(algo, Xp, yp, Xt, yt, sc, only, ds, reps, grid, noise):
    out, t = {}, time.time()
    stream_only = algo in RG.STREAM_LEARNERS
    for k in only:
        if k == "stream":
            out[k] = RG.prequential(algo, ds); continue
        if stream_only:
            out[k] = []; continue
        if k == "lc":
            out[k] = RG.learning_curves(algo, Xp, yp, Xt, yt, sc, 0.0, reps, grid) + (RG.learning_curves(algo, Xp, yp, Xt, yt, sc, 0.2, reps, grid) if noise else [])
        elif k == "stability":
            out[k] = RG.stability(algo, Xp, yp, Xt, yt, sc)
        elif k == "replicability":
            out[k] = RG.replicability(algo, Xp, yp, Xt, yt, sc)
        elif k == "compression":
            out[k] = RG.compression(algo, Xp, yp, Xt, yt, sc)
        elif k == "conditions":
            out[k] = RG.conditions(algo, Xp, yp, Xt, yt, sc)
        elif k == "unlearning":
            out[k] = RG.unlearning(algo, Xp, yp, Xt, yt, sc, OUT / "raw" / f"ss_{ds}_{algo}.npz")
        elif k == "drift":
            out[k] = RG.temporal_drift(algo, ds)
    out["wall"] = time.time() - t
    return algo, out


def t2_job(algo, Xp, yp, Xt, yt, sc, ds, n, K, seed, save, with_amip):
    t = time.time()
    res = RG.run_supersample(algo, Xp, yp, Xt, yt, sc, n=n, K=K, seed=seed)
    summ, infl, mem = RG.summarise(res)
    summ.update(algo=algo, n=res["U"].shape[1], K=K, ss_seed=seed, fit_time_mean=float(res["times"].mean()))
    rows = RG.amip(algo, Xp, yp, Xt, yt, sc, res, infl) if with_amip else []
    if save:
        (OUT / "raw").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / "raw" / f"ss_{ds}_{algo}.npz", mem=mem, infl=infl, U=res["U"], pairs=res["pairs"], test_acc=res["test_acc"])
    summ["wall"] = time.time() - t
    return summ, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, required=True); ap.add_argument("--datasets", nargs="*"); ap.add_argument("--algos", nargs="*")
    ap.add_argument("--only", nargs="*", default=["lc", "stability", "replicability", "compression"])
    ap.add_argument("--draws", type=int, default=64); ap.add_argument("--ns", type=int, nargs="*"); ap.add_argument("--ss-seeds", type=int, nargs="*")
    ap.add_argument("--lc-reps", type=int, default=RG.LC_REPS); ap.add_argument("--lc-grid", type=int, nargs="*"); ap.add_argument("--no-noise", action="store_true")
    a = ap.parse_args()
    dss = a.datasets or RG.REG_DATASETS; algos = a.algos or RG.ALGORITHMS
    for ds in dss:
        t0 = time.time()
        if a.tier == 1 and set(a.only) <= {"drift", "stream"}:
            Xp = yp = Xt = yt = sc = None
        else:
            Xp, yp, Xt, yt = RG.load(ds); sc = PublicScaler().fit(Xp)
        if a.tier == 1:
            d = OUT / "tier1"; d.mkdir(parents=True, exist_ok=True)
            jobs = Parallel(n_jobs=C.N_JOBS)(delayed(t1_job)(al, Xp, yp, Xt, yt, sc, a.only, ds, a.lc_reps, a.lc_grid, not a.no_noise) for al in algos)
            for k in a.only:
                df = pd.DataFrame([r for _, o in jobs for r in o[k]])
                if len(df):
                    df.insert(0, "dataset", ds)
                    upsert(df, d / f"{k}_{ds}.csv", keys=("algo",) if k != "stream" else ("algo", "mode"))
            if "lc" in a.only:
                pd.DataFrame([dict(dataset=ds, rep=0, acc=0.0)]).to_csv(d / f"majority_{ds}.csv", index=False)
            walls = {al: o["wall"] for al, o in jobs}
        else:
            if a.ns:
                d = OUT / "tier2_scaling"; d.mkdir(parents=True, exist_ok=True)
                jobs = Parallel(n_jobs=C.N_JOBS)(delayed(t2_job)(al, Xp, yp, Xt, yt, sc, ds, n, a.draws, 0, False, False)
                                                 for n in a.ns if 2 * n <= len(yp) for al in algos)
                upsert(pd.DataFrame([s for s, _ in jobs]).assign(dataset=ds), d / f"summary_{ds}.csv", keys=("algo", "n"))
            elif a.ss_seeds:
                d = OUT / "tier2_multi"; d.mkdir(parents=True, exist_ok=True)
                jobs = Parallel(n_jobs=C.N_JOBS)(delayed(t2_job)(al, Xp, yp, Xt, yt, sc, ds, C.N0, a.draws, s, False, False)
                                                 for s in a.ss_seeds for al in algos)
                upsert(pd.DataFrame([s for s, _ in jobs]).assign(dataset=ds), d / f"summary_{ds}.csv", keys=("algo", "ss_seed"))
            else:
                d = OUT / "tier2"; d.mkdir(parents=True, exist_ok=True)
                jobs = Parallel(n_jobs=C.N_JOBS)(delayed(t2_job)(al, Xp, yp, Xt, yt, sc, ds, C.N0, a.draws, 0, True, True) for al in algos)
                upsert(pd.DataFrame([s for s, _ in jobs]).assign(dataset=ds), d / f"summary_{ds}.csv")
                upsert(pd.DataFrame([r for _, rr in jobs for r in rr]).assign(dataset=ds), d / f"amip_{ds}.csv")
            walls = {s["algo"]: s["wall"] for s, _ in jobs}
        print(f"[reg tier{a.tier}] {ds}: {time.time() - t0:.0f}s slowest={max(walls, key=walls.get)} ({max(walls.values()):.0f}s)", flush=True)


if __name__ == "__main__":
    main()
