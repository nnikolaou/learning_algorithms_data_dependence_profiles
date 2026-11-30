"""Seed-only disagreement for the CIFAR-10 settings: the training set S of the unlearning experiment is fitted with
two different seeds, and the share of test predictions that differ is recorded. It is the reference against which
the unlearning cost (exact deletion with the same seed) is read. Output: results_cifar/seed_baseline.csv."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import cifar as CF

R = ROOT / "results_cifar"; Xp, yp, Xt, yt = CF.load(); rows = []
for f in sorted(glob.glob(str(R / "raw" / "ss_*.npz"))):
    s = Path(f).stem[3:]; d = np.load(f)
    n = d["U"].shape[1]; S = d["pairs"].ravel()[2 * np.arange(n) + d["U"][0]]
    p = [CF.predict(CF.fit(s, Xp[S], yp[S], seed=sd)[0], Xt).argmax(1) for sd in (3000, 3001)]
    rows.append(dict(algo=s, seed_disagree=float((p[0] != p[1]).mean()))); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "seed_baseline.csv", index=False)
