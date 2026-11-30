"""Tier-1 (cheap) measures, run for every (dataset, algorithm).

Family 0  learning curves (clean and label-noisy)          -> N@90, AULC, effective sample loss
Family 1  replace-one hypothesis stability                  -> test prediction flip rate
Family 2  replicability / churn / global stability          -> disagreement under shared randomness
Family 5  empirical sample compression                      -> k*/n and a compression bound
"""
import time
import numpy as np
from . import config as C
from .algorithms import make, fit_safe, PublicScaler
from .data import stratified_order, sample


def _fit(name, X, y, seed, scaler):
    t = time.perf_counter()
    m, failed = fit_safe(make(name, seed, scaler), X, y)
    return m, time.perf_counter() - t, failed


def flip_labels(y, rate, rng):
    y = y.copy()
    k = rng.random(len(y)) < rate
    K = int(y.max()) + 1
    if K <= 2:
        y[k] = 1 - y[k]
    else:                                  # v0.5: multi-class symmetric noise (uniform over the other classes)
        y[k] = (y[k] + rng.integers(1, K, k.sum())) % K
    return y


# ------------------------------------------------------------------ family 0
def learning_curves(name, Xp, yp, Xt, yt, scaler, noise=0.0, grid=None, reps=C.LC_REPS, seed=0):
    grid = [n for n in (grid or C.LC_GRID) if n <= len(yp)]
    rows = []
    for r in range(reps):
        rng = np.random.default_rng([seed, r, int(noise * 100)])
        order = stratified_order(yp, rng)
        ynoisy = flip_labels(yp, noise, rng) if noise > 0 else yp
        for n in grid:
            idx = order[:n]
            m, dt, failed = _fit(name, Xp[idx], ynoisy[idx], r, scaler)
            rows.append(dict(algo=name, n=n, rep=r, noise=noise, acc=float((m.predict(Xt) == yt).mean()),
                             fit_time=dt, failed=failed, n_cfg=getattr(m, "n_configs_", np.nan)))
    return rows


# ------------------------------------------------------------------ family 1
def replace_one_stability(name, Xp, yp, Xt, yt, scaler, n0=C.N0, seed=0):
    rows = []
    per_base = C.STAB_PROBES // C.STAB_BASES
    for b in range(C.STAB_BASES):
        rng = np.random.default_rng([seed, 1000 + b])
        order = stratified_order(yp, rng)
        S, rest = order[:n0], order[n0:]
        m0, _, _ = _fit(name, Xp[S], yp[S], 0, scaler)
        p0 = m0.predict(Xt)
        a0 = (p0 == yt).mean()
        for j in range(per_base):
            S2 = S.copy()
            S2[rng.integers(n0)] = rest[rng.integers(len(rest))]
            m1, dt, _ = _fit(name, Xp[S2], yp[S2], 0, scaler)   # same internal randomness
            p1 = m1.predict(Xt)
            rows.append(dict(algo=name, base=b, probe=j, flip=float((p0 != p1).mean()),
                             dacc=float(abs((p1 == yt).mean() - a0)), fit_time=dt))
    return rows


# ------------------------------------------------------------------ family 2
def replicability(name, Xp, yp, Xt, yt, scaler, n0=C.N0, R=C.REP_SAMPLES, seed=0):
    preds_shared, preds_indep, preds_seed = [], [], []
    for r in range(R):
        idx = sample(yp, n0, np.random.default_rng([seed, 2000 + r]))
        preds_shared.append(_fit(name, Xp[idx], yp[idx], 0, scaler)[0].predict(Xt))
        preds_indep.append(_fit(name, Xp[idx], yp[idx], r + 1, scaler)[0].predict(Xt))
    idx0 = sample(yp, n0, np.random.default_rng([seed, 2000]))
    for r in range(R):
        preds_seed.append(_fit(name, Xp[idx0], yp[idx0], 100 + r, scaler)[0].predict(Xt))

    def agree(P):
        P = np.array(P)
        a = [(P[i] == P[j]).mean() for i in range(len(P)) for j in range(i + 1, len(P))]
        exact = [float(np.array_equal(P[i], P[j])) for i in range(len(P)) for j in range(i + 1, len(P))]
        return float(np.mean(a)), float(np.mean(exact))

    def modal_freq(P):
        P = np.array(P)
        return float(np.mean([np.bincount(col).max() / len(col) for col in P.T]))   # modal-prediction frequency

    a_sh, ex_sh = agree(preds_shared)
    a_in, _ = agree(preds_indep)
    a_sd, _ = agree(preds_seed)
    return [dict(algo=name, agree_shared=a_sh, exact_shared=ex_sh, agree_indep=a_in, agree_seed_only=a_sd,
                 global_stability=modal_freq(preds_shared))]


# ------------------------------------------------------------------ family 5
def compression(name, Xp, yp, Xt, yt, scaler, n0=C.N0, seed=0, taus=(0.90, 0.95, 0.99), head=0.95, delta=0.05):
    """Greedy empirical compression. Grow a subset K of the training sample S (|S| = n0) until the
    model retrained on K, h_K = A(K), reproduces the full model's predictions on S at rate >= tau.
    Each round adds training points where h_K and the full model disagree (random points if none),
    batch = max(2, 5% of n0). The stopping rule uses training data only, so (K, h_K) is a genuine
    sample-compression scheme and the agnostic compression bound (union over subsets and over k)
        L_D(h_K) <= err_{S\\K}(h_K) + sqrt((k ln(e n/k) + ln(n/delta)) / (2 (n-k)))
    applies (cf. Littlestone & Warmuth 1986; Graepel et al. 2005). Test agreement is a diagnostic.
    Reported: k*(tau)/n0 for each tau (headline tau = `head`), bound and test error of h_K at `head`."""
    rng = np.random.default_rng([seed, 3000])
    S = sample(yp, n0, rng)
    XS, yS = Xp[S], yp[S]
    full, _, _ = _fit(name, XS, yS, 0, scaler)
    pt, ptrain = full.predict(Xt), full.predict(XS)
    K = list(stratified_order(yS, rng)[:8])   # >= kNN k
    batch = max(2, int(0.05 * n0))
    out = dict(algo=name, full_test_err=float((pt != yt).mean()))
    pending = list(taus)
    while pending:
        mK, _, _ = _fit(name, XS[K], yS[K], 0, scaler)
        tr_agree = (mK.predict(XS) == ptrain).mean()
        while pending and (tr_agree >= pending[0] or len(K) >= n0):
            tau = pending.pop(0); k = len(K)
            inK = np.zeros(n0, bool); inK[K] = True
            out[f"ratio_{int(tau * 100)}"] = k / n0
            out[f"test_agree_{int(tau * 100)}"] = float((mK.predict(Xt) == pt).mean())
            if tau == head:
                err_rest = float((mK.predict(XS[~inK]) != yS[~inK]).mean()) if k < n0 else np.nan
                bound = err_rest + np.sqrt((k * np.log(np.e * n0 / k) + np.log(n0 / delta)) / (2 * (n0 - k))) if k < n0 else np.nan
                out.update(k=k, ratio=k / n0, hK_test_err=float((mK.predict(Xt) != yt).mean()), hK_rest_err=err_rest,
                           comp_bound=float(min(bound, 1.0)) if bound == bound else 1.0)
        if not pending:
            break
        inK = np.zeros(n0, bool); inK[K] = True
        dis = np.where((mK.predict(XS) != ptrain) & ~inK)[0]
        cand = dis if len(dis) else np.where(~inK)[0]
        K.extend(rng.choice(cand, size=min(batch, len(cand)), replace=False).tolist())
    est = getattr(full, "best_estimator_", full)
    est = est[-1] if hasattr(est, "steps") else est
    out["native_ratio"] = len(est.support_) / n0 if hasattr(est, "support_") else np.nan
    return [out]


# ------------------------------------------------------------------ margin bounds (RQ4)
def margin(name, Xp, yp, Xt, yt, scaler, n0=C.N0, seed=0):
    """Rademacher margin bound (see bounds.py) at n = n0 (same base sample as the compression
    measure) and at the largest learning-curve size; NaN for learners without a normalisable score."""
    from .bounds import margin_bound
    rows = []
    for n in sorted({n0, max(g for g in C.LC_GRID if g <= len(yp))}):
        S = sample(yp, n, np.random.default_rng([seed, 3000]))
        m, _, _ = _fit(name, Xp[S], yp[S], 0, scaler)
        out = dict(algo=name, n=n, test_err=float((m.predict(Xt) != yt).mean()))
        out.update(margin_bound(name, m, Xp[S], yp[S]))
        rows.append(out)
    return rows


# ------------------------------------------------------------------ v0.3 data-condition scenarios
def _condition_data(cond, Xp, yp, Xt, yt, rng):
    """Return (Xp', Xt', sampler) for a data condition. `sampler(n, rng)` draws training indices."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler as SS
    default = lambda n, r: sample(yp, n, r)
    if cond == "irrelevant":
        k = max(10, Xp.shape[1])
        Xp2 = np.hstack([Xp, rng.normal(size=(len(Xp), k))]); Xt2 = np.hstack([Xt, rng.normal(size=(len(Xt), k))])
        return Xp2, Xt2, default
    if cond == "missing":
        Xp2, Xt2 = Xp.copy(), Xt.copy()
        Xp2[rng.random(Xp.shape) < C.MISSING_RATE] = np.nan; Xt2[rng.random(Xt.shape) < C.MISSING_RATE] = np.nan
        return Xp2, Xt2, default
    if cond == "imbalance":
        mino = np.argmin(np.bincount(yp))
        def samp(n, r):
            pool_min = np.where(yp == mino)[0]
            k = min(max(2, int(round(C.IMBALANCE_MINORITY * n))), len(pool_min))   # capped if the data are rarer (v0.8)
            a = r.choice(pool_min, size=k, replace=False)
            b = r.choice(np.where(yp != mino)[0], size=n - k, replace=False)
            return r.permutation(np.r_[a, b])
        return Xp, Xt, samp
    if cond == "selection":
        z = PCA(1).fit_transform(SS().fit_transform(Xp))[:, 0]
        z = (z - z.mean()) / z.std()
        w = 1 / (1 + np.exp(C.SELECTION_STRENGTH * z))
        def samp(n, r):
            for _ in range(20):
                idx = r.choice(len(yp), size=n, replace=False, p=w / w.sum())
                if np.bincount(yp[idx], minlength=2).min() >= 2:
                    return idx
            return sample(yp, n, r)
        return Xp, Xt, samp
    raise KeyError(cond)


def conditions(name, Xp, yp, Xt, yt, scaler, seed=0, reps=None):
    """Test accuracy under each data condition at n in {128, n_eval} (n_eval = second-largest
    learning-curve size). Missing values are mean-imputed inside the learner (imputer fitted on the
    training sample). Effective sample loss is computed later against the clean learning curve."""
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    reps = reps or C.COND_REPS
    grid = [n for n in C.LC_GRID if n <= len(yp)]
    sizes = sorted({min(128, grid[-2]), grid[-2]})
    rows = []
    for ci, cond in enumerate(C.CONDITIONS):
        rng0 = np.random.default_rng([seed, 6000 + ci])
        Xp2, Xt2, samp = _condition_data(cond, Xp, yp, Xt, yt, rng0)
        from sklearn.preprocessing import StandardScaler as SS
        sc2 = PublicScaler().fit(Xp2) if cond in ("irrelevant", "missing") else scaler   # public pool scaler (NaN-aware)
        for r in range(reps):
            rng = np.random.default_rng([seed, 6100 + ci, r])
            for n in sizes:
                idx = samp(n, rng)
                t = time.perf_counter()
                base = make(name, r, sc2)
                if cond == "missing":
                    from .algorithms import Imputed
                    base = Imputed(base)
                m, failed = fit_safe(base, Xp2[idx], yp[idx])
                dt = time.perf_counter() - t
                rows.append(dict(algo=name, cond=cond, n=n, rep=r, acc=float((m.predict(Xt2) == yt).mean()),
                                 fit_time=dt, failed=failed))
    return rows


# ------------------------------------------------------------------ v0.4 temporal drift
def temporal_drift(name, ds, seed=0):
    """Time-ordered datasets only. Past window = first DRIFT_PAST of the stream, future window = last
    DRIFT_FUTURE. Models are trained on n points sampled from the past window (excluding an i.i.d.
    held-out past test set of 1000) and evaluated on that i.i.d. test set and on the future window
    (subsampled to 2000). drift loss = acc_iid - acc_future. The DP learners' public scaler is
    fitted on the past pool."""
    from sklearn.preprocessing import StandardScaler as SS
    from . import data as D
    if ds not in D.STREAM:
        return []
    X, y = D.load(ds)
    N = len(y); a, b = int(C.DRIFT_PAST * N), int((1 - C.DRIFT_FUTURE) * N)
    rng0 = np.random.default_rng([seed, 7000])
    past = rng0.permutation(a)
    te_iid, pool = past[:1000], past[1000:1000 + C.POOL_MAX]
    fut = rng0.choice(np.arange(b, N), size=min(2000, N - b), replace=False)
    Xp, yp = X[pool], y[pool]
    sc = PublicScaler().fit(Xp)
    rows = []
    recent_all = np.setdiff1d(np.arange(a), te_iid)          # past window in stream order, test excluded
    for r in range(C.DRIFT_REPS):
        rng = np.random.default_rng([seed, 7100, r])
        for n in C.DRIFT_SIZES:
            for mode in ("random", "recent"):                  # v0.5: most recent n past points
                if mode == "random":
                    idx = sample(yp, n, rng); Xs, ys = Xp[idx], yp[idx]
                else:
                    idx = recent_all[-n:]; Xs, ys = X[idx], y[idx]
                    if r > 0:                                  # deterministic window: one replicate is enough
                        continue
                m, _, failed = _fit(name, Xs, ys, r, sc)
                rows.append(dict(algo=name, n=n, rep=r, mode=mode,
                                 acc_iid=float((m.predict(X[te_iid]) == y[te_iid]).mean()),
                                 acc_future=float((m.predict(X[fut]) == y[fut]).mean()), failed=failed))
    return rows


# ------------------------------------------------------------------ v0.6 same-seed rerun disagreement
def rerun(name, Xp, yp, Xt, yt, scaler, n0=C.N0, seed=0, R=5):
    """Fit R times on the SAME sample with the SAME seed; pairwise test disagreement. Zero for any
    deterministic learner; positive only if something outside (data, seed) drives the output, e.g.
    a wall-clock stopping rule in budgeted random search."""
    idx = sample(yp, n0, np.random.default_rng([seed, 9000]))
    P = [_fit(name, Xp[idx], yp[idx], 0, scaler)[0].predict(Xt) for _ in range(R)]
    d = [float((P[i] != P[j]).mean()) for i in range(R) for j in range(i + 1, R)]
    return [dict(algo=name, rerun_disagree=float(np.mean(d)), rerun_max=float(np.max(d)))]


# ------------------------------------------------------------------ v0.6 prequential comparison under drift
STREAM_LEARNERS = ["HT", "HAT", "ARF"]
WINDOWS = [256, 4096]          # v0.10: extra retraining windows in the prequential comparison


def _river(name, seed):
    from river import tree, forest
    if name == "HT":
        return tree.HoeffdingTreeClassifier()
    if name == "HAT":
        return tree.HoeffdingAdaptiveTreeClassifier(seed=seed)
    if name == "ARF":
        return forest.ARFClassifier(n_models=10, seed=seed)
    raise KeyError(name)


def prequential(name, ds, warm=1024, seg=5000, every=500, seed=0):
    """Stream datasets only. Warm-up = the last `warm` points of the past window (first DRIFT_PAST);
    test segment = `seg` contiguous points starting at the future window. Batch learners: 'frozen'
    (trained once on the warm-up) and 'retrain' (refit every `every` points on the last `warm` labelled
    points). River learners: learn the warm-up one by one, then test-then-train. Returns prequential
    accuracy overall and per chunk of `every` points."""
    from sklearn.preprocessing import StandardScaler as SS
    from . import data as D
    if ds not in D.STREAM:
        return []
    X, y = D.load(ds)
    N = len(y); a, b = int(C.DRIFT_PAST * N), int((1 - C.DRIFT_FUTURE) * N)
    W = np.arange(a - warm, a); S = np.arange(b, min(N, b + seg))
    rows = []
    if name in STREAM_LEARNERS:
        m = _river(name, seed)
        cols = [f"x{j}" for j in range(X.shape[1])]
        for i in W:
            m.learn_one(dict(zip(cols, X[i])), int(y[i]))
        correct = []
        t0 = time.perf_counter()
        for i in S:
            xi = dict(zip(cols, X[i]))
            p = m.predict_one(xi)
            correct.append(int(p == y[i])); m.learn_one(xi, int(y[i]))
        modes = {"stream": np.array(correct)}
        dt = time.perf_counter() - t0
    else:
        sc = PublicScaler().fit(X[W])
        m, _, _ = _fit(name, X[W], y[W], 0, sc)
        frozen = (m.predict(X[S]) == y[S]).astype(int)
        corr = np.zeros(len(S), int)
        t0 = time.perf_counter()
        hist = list(W)
        for c0 in range(0, len(S), every):
            chunk = S[c0:c0 + every]
            corr[c0:c0 + len(chunk)] = (m.predict(X[chunk]) == y[chunk])
            hist.extend(chunk.tolist()); win = np.array(hist[-warm:])
            sc = PublicScaler().fit(X[win]); m, _, _ = _fit(name, X[win], y[win], 0, sc)
        dt = time.perf_counter() - t0
        modes = {"frozen": frozen, "retrain": corr}
        # v0.10: other sliding-window sizes (same refit frequency); 'retrain' above is the 1024-point window
        for wsz in WINDOWS:
            base = np.arange(max(0, a - wsz), a)
            sc = PublicScaler().fit(X[base]); m, _, _ = _fit(name, X[base], y[base], 0, sc)
            cw = np.zeros(len(S), int); hist = list(base)
            for c0 in range(0, len(S), every):
                chunk = S[c0:c0 + every]
                cw[c0:c0 + len(chunk)] = (m.predict(X[chunk]) == y[chunk])
                hist.extend(chunk.tolist()); win = np.array(hist[-wsz:])
                sc = PublicScaler().fit(X[win]); m, _, _ = _fit(name, X[win], y[win], 0, sc)
            modes[f"retrain{wsz}"] = cw
    for mode, c in modes.items():
        chunks = [float(c[i:i + every].mean()) for i in range(0, len(c), every)]
        rows.append(dict(algo=name, mode=mode, acc=float(c.mean()), chunk_min=min(chunks), time=dt,
                         chunks=";".join(f"{v:.3f}" for v in chunks)))
    return rows


# ------------------------------------------------------------------ v0.13 unlearning cost
UNL_RANDOM, UNL_MEM = 10, 10


def unlearning(name, Xp, yp, Xt, yt, scaler, ds, seed=0):
    """Cost of honouring a deletion request ('unlearning cost' axis).

    The training set S (n0 points) is the first selection of the learner's tier-2 supersample, whose per-point
    memorisation scores are therefore known. For UNL_RANDOM uniformly chosen points and for the UNL_MEM most
    memorised points j of S, the model is retrained on S minus {j} with the same internal randomness (exact
    unlearning) and compared with the original model f_S, i.e. with a model that simply ignores the request.
    Recorded per deletion: test-prediction disagreement (how far 'doing nothing' is from exact unlearning),
    whether nothing changes at all on the test set (a free deletion), and whether the model's own prediction on
    the deleted point changes (the point is actually forgotten)."""
    path = C.RAW / f"ss_{ds}_{name}.npz"
    if not path.exists():
        return []
    d = np.load(path)
    pairs, U, mem = d["pairs"], d["U"], d["mem"]
    n = pairs.shape[0]
    pos = 2 * np.arange(n) + U[0]                     # supersample positions of the first training selection
    S = pairs.ravel()[pos]
    m0, _, _ = _fit(name, Xp[S], yp[S], 0, scaler)
    p0, a0 = m0.predict(Xt), None
    rng = np.random.default_rng([seed, 9000])
    rand = rng.choice(n, UNL_RANDOM, replace=False)
    top = np.argsort(-mem[pos])[:UNL_MEM]
    rows = []
    for kind, idx in (("random", rand), ("memorised", top)):
        for j in idx:
            keep = np.delete(np.arange(n), j)
            m1, dt, _ = _fit(name, Xp[S[keep]], yp[S[keep]], 0, scaler)
            p1 = m1.predict(Xt)
            xj = Xp[S[j]][None, :]
            rows.append(dict(algo=name, kind=kind, j=int(S[j]), mem=float(mem[pos][j]),
                             disagree=float((p0 != p1).mean()), free=bool((p0 == p1).all()),
                             self_change=bool(m0.predict(xj)[0] != m1.predict(xj)[0]),
                             was_correct=bool(m0.predict(xj)[0] == yp[S[j]]), fit_time=dt))
    return rows
