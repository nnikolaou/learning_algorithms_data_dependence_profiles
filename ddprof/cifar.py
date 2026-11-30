"""CIFAR-10 check of the two routes inside a convolutional network (CPU-only, PyTorch).

A small CNN (three 3x3 conv layers with c, 2c and 4c channels, max-pooling, global average pooling, optional dropout
before the linear output layer; no batch normalisation, so that DP-SGD applies unchanged) is trained with SGD with
momentum. We turn the dials of the tabular study:
  width        c in {8, 16, 32, 64}                         (capacity; wd = 0, no dropout)
  width + wd   the same widths with weight decay 5e-3       (capacity)
  dropout      p in {0.25, 0.5} at c = 32                   (per-example noise)
  DP-SGD       c = 16: clipped noise-free twin, eps = 8, 1   (privacy noise; Poisson sampling, clip 1, RDP accountant)
and measure, as in the tabular study, sample efficiency (N@90 on a learning curve), memorisation, f-CMI and
loss-based CMI, the LiRA membership advantage (all from one supersample experiment with fresh randomness per model)
and the unlearning cost (exact deletion of the most memorised and of random training examples, same seed).

Data: CIFAR-10 (python version) in data_cache/cifar10/ (cifar-10-python.tar.gz or the extracted
cifar-10-batches-py/). A pool of 20000 training images and 2000 test images; per-channel standardisation with pool
("public") statistics."""
import os, pickle, tarfile, time
from pathlib import Path
import numpy as np

from . import config as C
from . import tier2 as T2
from .dpsgd import calibrate_sigma

ROOT = C.DATA_CACHE / "cifar10"
POOL, NTEST = 20000, 2000
N0, K = 500, 32                       # supersample: n0 pairs, K selections (fresh randomness per model)
LC_GRID, LC_REPS = [125, 250, 500, 1000, 2000], 2
EPOCHS, BATCH, LR, MOM = 60, 64, 0.05, 0.9   # long enough for the wider nets to fit most of their sample
DP_LR, DP_MOM, CLIP, DELTA = 0.5, 0.0, 1.0, 1e-5   # DP-SGD (and its noise-free twin): plain SGD, as in the tabular DP-MLP

SETTINGS = {}
for c in (8, 16, 32, 64):
    SETTINGS[f"CNN-w{c}"] = dict(c=c)
    SETTINGS[f"CNN-w{c}-wd"] = dict(c=c, wd=5e-3)
for p in (0.25, 0.5):
    SETTINGS[f"CNN-w32-p{p:g}"] = dict(c=32, p=p)
SETTINGS["CNN-w16-clip"] = dict(c=16, dp=True, eps=None)
SETTINGS["CNN-w16-dp8"] = dict(c=16, dp=True, eps=8.0)
SETTINGS["CNN-w16-dp1"] = dict(c=16, dp=True, eps=1.0)


# ------------------------------------------------------------------ data
def _batches():
    d = ROOT / "cifar-10-batches-py"
    if not d.exists():
        tgz = ROOT / "cifar-10-python.tar.gz"
        if not tgz.exists():
            raise FileNotFoundError(f"put cifar-10-python.tar.gz (or cifar-10-batches-py/) in {ROOT}")
        with tarfile.open(tgz) as t:
            t.extractall(ROOT, filter="data")
    def load(name):
        with open(d / name, "rb") as f:
            b = pickle.load(f, encoding="bytes")
        return b[b"data"].reshape(-1, 3, 32, 32), np.array(b[b"labels"])
    tr = [load(f"data_batch_{i}") for i in range(1, 6)]
    Xtr, ytr = np.concatenate([a for a, _ in tr]), np.concatenate([b for _, b in tr])
    Xte, yte = load("test_batch")
    return Xtr, ytr, Xte, yte


def load(seed=C.SEED, fake=False):
    if fake:                                            # smoke test without the data
        rng = np.random.default_rng(0)
        Xtr, ytr = rng.integers(0, 255, (POOL, 3, 32, 32), dtype=np.uint8), rng.integers(0, 10, POOL)
        Xte, yte = rng.integers(0, 255, (NTEST, 3, 32, 32), dtype=np.uint8), rng.integers(0, 10, NTEST)
    else:
        Xtr, ytr, Xte, yte = _batches()
    rng = np.random.default_rng([seed, 31])
    p = rng.permutation(len(ytr))[:POOL]; t = rng.permutation(len(yte))[:NTEST]
    Xp, yp, Xt, yt = Xtr[p].astype(np.float32) / 255, ytr[p], Xte[t].astype(np.float32) / 255, yte[t]
    mu, sd = Xp.mean(axis=(0, 2, 3), keepdims=True), Xp.std(axis=(0, 2, 3), keepdims=True)
    return (Xp - mu) / sd, yp, (Xt - mu) / sd, yt


# ------------------------------------------------------------------ model and training
def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("DDPROF_TORCH_THREADS", "2")))
    return torch


def make_model(c, p=0.0):
    torch = _torch(); nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(3, c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c, 2 * c, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(2 * c, 4 * c, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Dropout(p), nn.Linear(4 * c, 10))


def fit(setting, X, y, seed):
    """Train one model. Returns the model (in eval mode) and, for DP-SGD, the noise multiplier."""
    torch = _torch()
    cfg = SETTINGS[setting]
    torch.manual_seed(seed); g = np.random.default_rng([seed, 77])
    m = make_model(cfg["c"], cfg.get("p", 0.0))
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    n = len(y)
    if not cfg.get("dp"):
        opt = torch.optim.SGD(m.parameters(), lr=LR, momentum=MOM, weight_decay=cfg.get("wd", 0.0))
        m.train()
        for _ in range(EPOCHS):
            for b in np.array_split(g.permutation(n), max(1, n // BATCH)):
                opt.zero_grad()
                torch.nn.functional.cross_entropy(m(Xt[b]), yt[b]).backward()
                opt.step()
        m.eval()
        return m, 0.0
    # DP-SGD: Poisson sampling, per-example clipping, Gaussian noise (sigma calibrated with the RDP accountant)
    from torch.func import functional_call, vmap, grad
    q = BATCH / n; steps = EPOCHS * int(round(1 / q))
    sigma = 0.0 if cfg["eps"] is None else float(calibrate_sigma(q, steps, cfg["eps"], DELTA))
    params = {k: v.detach() for k, v in m.named_parameters()}
    def loss1(p_, x, t):
        out = functional_call(m, p_, (x[None],))
        return torch.nn.functional.cross_entropy(out, t[None])
    pgrad = vmap(grad(loss1), in_dims=(None, 0, 0))
    opt = torch.optim.SGD(m.parameters(), lr=DP_LR, momentum=DP_MOM)
    m.train()
    for _ in range(steps):
        b = np.flatnonzero(g.random(n) < q)
        params = {k: v.detach() for k, v in m.named_parameters()}
        if len(b):
            gs = pgrad(params, Xt[b], yt[b])
            norms = torch.sqrt(sum((v.reshape(len(b), -1) ** 2).sum(1) for v in gs.values()))
            scale = torch.clamp(CLIP / (norms + 1e-12), max=1.0)
            summed = {k: (v * scale.view(-1, *[1] * (v.dim() - 1))).sum(0) for k, v in gs.items()}
        else:
            summed = {k: torch.zeros_like(v) for k, v in params.items()}
        opt.zero_grad()
        for k, p_ in m.named_parameters():
            noise = torch.normal(0.0, sigma * CLIP, size=p_.shape) if sigma > 0 else 0.0
            p_.grad = (summed[k] + noise) / (q * n)
        opt.step()
    m.eval()
    return m, sigma


def predict(m, X, bs=1000):
    torch = _torch()
    with torch.no_grad():
        P = np.concatenate([torch.softmax(m(torch.from_numpy(X[i:i + bs])), 1).numpy() for i in range(0, len(X), bs)])
    return P


# ------------------------------------------------------------------ measures
def supersample(setting, Xp, yp, Xt, yt, n=N0, K_=K, seed=0):
    pairs = T2.build_supersample(yp, n, seed); flat = pairs.ravel()
    rng = np.random.default_rng([seed, 4001]); U = rng.integers(0, 2, size=(K_, n))
    Xs, ys = Xp[flat], yp[flat]
    preds = np.zeros((K_, 2 * n), np.int16); scores = np.zeros((K_, 2 * n))
    test_acc, train_acc, times = np.zeros(K_), np.zeros(K_), np.zeros(K_)
    for k in range(K_):
        sel = 2 * np.arange(n) + U[k]
        t0 = time.perf_counter(); m, _ = fit(setting, Xs[sel], ys[sel], seed=1000 + k); times[k] = time.perf_counter() - t0
        P = predict(m, Xs); preds[k] = P.argmax(1); scores[k] = P[np.arange(2 * n), ys]
        test_acc[k] = (predict(m, Xt).argmax(1) == yt).mean(); train_acc[k] = (preds[k][sel] == ys[sel]).mean()
    return dict(pairs=pairs, U=U, preds=preds, scores=scores, ys=ys, test_acc=test_acc, train_acc=train_acc, times=times)


def summarise(res):
    out = dict(test_acc=float(res["test_acc"].mean()), train_acc=float(res["train_acc"].mean()),
               fit_time=float(res["times"].mean()))
    out.update(T2._fcmi(res)); out.update(T2.ecmi(res))
    mem, _, mem_vec = T2.memorisation(res); out.update(mem)
    out.update(T2.lira(res))
    return out, mem_vec


def learning_curve(setting, Xp, yp, Xt, yt, grid=LC_GRID, reps=LC_REPS):
    rows = []
    for n in grid:
        for r in range(reps):
            idx = np.random.default_rng([n, r, 55]).permutation(len(yp))[:n]
            m, _ = fit(setting, Xp[idx], yp[idx], seed=2000 + r)
            rows.append(dict(algo=setting, n=n, rep=r, acc=float((predict(m, Xt).argmax(1) == yt).mean())))
    return rows


def unlearning(setting, Xp, yp, Xt, yt, res, mem_vec, n_mem=10, n_rand=5, seed=0):
    n = res["U"].shape[1]; pos = 2 * np.arange(n) + res["U"][0]; S = res["pairs"].ravel()[pos]
    m0, _ = fit(setting, Xp[S], yp[S], seed=3000); p0 = predict(m0, Xt).argmax(1)
    rng = np.random.default_rng([seed, 9000]); rows = []
    for kind, idx in (("memorised", np.argsort(-mem_vec[pos])[:n_mem]), ("random", rng.choice(n, n_rand, replace=False))):
        for j in idx:
            keep = np.delete(np.arange(n), j)
            m1, _ = fit(setting, Xp[S[keep]], yp[S[keep]], seed=3000)
            xj = Xp[S[j]][None]
            rows.append(dict(algo=setting, kind=kind, mem=float(mem_vec[pos][j]),
                             disagree=float((p0 != predict(m1, Xt).argmax(1)).mean()),
                             self_change=bool(predict(m0, xj).argmax(1)[0] != predict(m1, xj).argmax(1)[0])))
    return rows
