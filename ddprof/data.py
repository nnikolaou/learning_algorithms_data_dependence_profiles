"""Datasets: PMLB tasks (cached TSV), sklearn's WDBC, and a synthetic long-tailed task."""
import gzip
import urllib.request
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from . import config as C

PMLB_URL = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/{0}/{0}.tsv.gz"
PMLB = {"spambase", "phoneme", "magic", "twonorm", "ring", "churn", "banana",
        "adult", "kr_vs_kp", "coil2000", "clean2",      # v0.3 additions (categoricals are ordinal-coded in PMLB)
        "satimage", "optdigits", "waveform_40", "segmentation",   # v0.5 multi-class replication
        "hypothyroid", "dis", "tokyo1", "mushroom", "Hill_Valley_without_noise", "mnist"}   # v0.8


STREAM_URL = "https://raw.githubusercontent.com/scikit-multiflow/streaming-datasets/master/{0}.csv"
STREAM = {"elec", "airlines", "covtype", "sea_a", "agr_a",
          "weather", "sea_g", "agr_g"}             # v0.10: NOAA weather (real), gradual-drift SEA / AGRAWAL
# v0.10 covariate-shift streams: a PMLB task with rows ordered by its first principal component ("<name>~pc1")
SHIFT = {"magic~pc1", "adult~pc1", "phoneme~pc1", "spambase~pc1"}
STREAM |= SHIFT   # sea_a / agr_a: synthetic streams with abrupt drift (v0.8)  # time-ordered data (rows in stream order); covtype: lodgepole pine vs rest


def _stream(name):
    path = C.DATA_CACHE / f"{name}.csv.gz"
    if not path.exists():
        C.DATA_CACHE.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(STREAM_URL.format(name)).read()
        with gzip.open(path, "wb") as f:
            f.write(raw)
    df = pd.read_csv(path)
    y = df.iloc[:, -1].to_numpy()
    if name == "covtype":
        y = (y == 2).astype(int)
    return df.iloc[:, :-1].to_numpy(dtype=float), y


def _pmlb(name):
    path = C.DATA_CACHE / f"{name}.tsv.gz"
    if not path.exists():
        C.DATA_CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(PMLB_URL.format(name), path)
    df = pd.read_csv(path, sep="\t")
    y = df.pop("target").to_numpy()
    return df.to_numpy(dtype=float), y


def make_longtail(n=6000, d=10, n_clusters=300, zipf_a=1.3, seed=0):
    """Long-tailed mixture (in the spirit of Feldman 2020): many sub-populations with Zipf
    frequencies, each with its own random label. Rare sub-populations can only be classified
    correctly if their few training points are effectively memorised."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 4.0, size=(n_clusters, d))
    labels = rng.integers(0, 2, size=n_clusters)
    w = 1.0 / np.arange(1, n_clusters + 1) ** zipf_a
    w /= w.sum()
    z = rng.choice(n_clusters, size=n, p=w)
    X = centres[z] + rng.normal(0, 1.0, size=(n, d))
    return X, labels[z], z


def load(name):
    if name in PMLB:
        X, y = _pmlb(name)
    elif name == "mnist_oe":                       # v0.8: MNIST pixels, odd vs even digit (binary)
        X, y = _pmlb("mnist"); y = (y % 2).astype(int)
    elif name in SHIFT:
        X, y = load(name.split("~")[0])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        pc1 = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
        key = Z @ pc1 + 1e-6 * np.random.default_rng(0).normal(size=len(y))   # break ties reproducibly
        o = np.argsort(key)
        return X[o], y[o]
    elif name in STREAM:
        X, y = _stream(name)                      # chronological order is preserved
    elif name == "wdbc":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "longtail":
        X, y, _ = make_longtail()
    else:
        raise KeyError(name)
    y = pd.factorize(y, sort=True)[0].astype(int)
    return X.astype(float), y


def split(X, y, seed=C.SEED):
    """Fixed stratified test set; remaining points form the training pool (capped)."""
    n_test = min(C.TEST_MAX, int(0.3 * len(y)))
    Xp, Xt, yp, yt = train_test_split(X, y, test_size=n_test, stratify=y, random_state=seed)
    if len(yp) > C.POOL_MAX:
        Xp, _, yp, _ = train_test_split(Xp, yp, train_size=C.POOL_MAX, stratify=yp, random_state=seed)
    return Xp, yp, Xt, yt


def stratified_order(y, rng, min_per_class=2):
    """A random permutation of indices whose every prefix of length >= 2*min_per_class*K
    contains at least `min_per_class` examples of each class (needed at n=16)."""
    perm = rng.permutation(len(y))
    head = []
    for c in np.unique(y):
        head.extend(perm[y[perm] == c][:min_per_class].tolist())
    head_set = set(head)
    rest = [i for i in perm if i not in head_set]
    head = rng.permutation(head).tolist()
    return np.array(head + rest)


def sample(y, n, rng):
    return stratified_order(y, rng)[:n]


def describe(names):
    rows = []
    for nm in names:
        X, y = load(nm)
        Xp, yp, Xt, yt = split(X, y)
        rows.append(dict(dataset=nm, N=len(y), d=X.shape[1], minority=round(np.bincount(y).min() / len(y), 3),
                         pool=len(yp), test=len(yt)))
    return pd.DataFrame(rows)
