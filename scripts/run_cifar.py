"""Run the CIFAR-10 dials (see ddprof/cifar.py). Results go to results_cifar/ (one file set per setting, resumable).
  python scripts/run_cifar.py                 # all settings
  python scripts/run_cifar.py --only CNN-w16  # some settings
  python scripts/run_cifar.py --fake --K 2    # smoke test without the data"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import cifar as CF

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--K", type=int, default=CF.K); ap.add_argument("--n0", type=int, default=CF.N0)
ap.add_argument("--grid", type=int, nargs="*", default=CF.LC_GRID); ap.add_argument("--reps", type=int, default=CF.LC_REPS)
ap.add_argument("--out", default="results_cifar")
a = ap.parse_args()
out = ROOT / a.out; (out / "raw").mkdir(parents=True, exist_ok=True)
Xp, yp, Xt, yt = CF.load(fake=a.fake)
for s in a.only or list(CF.SETTINGS):
    if (out / f"summary_{s}.json").exists():
        print("skip", s); continue
    t0 = time.time()
    res = CF.supersample(s, Xp, yp, Xt, yt, n=a.n0, K_=a.K)
    summ, mem_vec = CF.summarise(res)
    np.savez_compressed(out / "raw" / f"ss_{s}.npz", **{k: v for k, v in res.items()}, mem=mem_vec)
    lc = pd.DataFrame(CF.learning_curve(s, Xp, yp, Xt, yt, grid=a.grid, reps=a.reps)); lc.to_csv(out / f"lc_{s}.csv", index=False)
    un = pd.DataFrame(CF.unlearning(s, Xp, yp, Xt, yt, res, mem_vec)); un.to_csv(out / f"unl_{s}.csv", index=False)
    cfg = CF.SETTINGS[s]
    sigma = float(CF.calibrate_sigma(CF.BATCH / a.n0, CF.EPOCHS * round(a.n0 / CF.BATCH), cfg["eps"], CF.DELTA)) if cfg.get("eps") else 0.0
    summ.update(algo=s, sigma=sigma, wall=time.time() - t0, **{k: v for k, v in CF.SETTINGS[s].items() if k != "dp"})
    json.dump(summ, open(out / f"summary_{s}.json", "w"), indent=1, default=float)
    print(f"[cifar] {s}: {time.time() - t0:.0f}s test_acc={summ['test_acc']:.3f} mem={summ['mem_mean']:.3f} "
          f"lira={summ['lira_adv']:.3f}", flush=True)
