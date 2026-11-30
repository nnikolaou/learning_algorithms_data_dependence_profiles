"""Tier-2 (expensive) measures from a single supersample experiment per (dataset, algorithm).

Supersample (Steinke & Zakynthinou 2020): 2n points arranged in n pairs; for each of K draws a
selection vector U in {0,1}^n picks one point per pair as the training set. Since v0.2 each draw
uses FRESH internal randomness (seed = draw index), so the quantities below refer to the randomised
algorithm, as in their definitions (with a fixed seed a DP mechanism is not private). From the K fitted
models we estimate
  Family 3  functional CMI  (Harutyunyan et al. 2021): sum_i I(f(Z_i0), f(Z_i1); U_i)  + bound
  Family 4  membership inference (loss/confidence threshold attack): AUC and audited eps lower bound
  Family 6  memorisation  (Feldman & Zhang 2020): mem_j = P(correct_j | j in) - P(correct_j | j out)
            and per-point influence on test accuracy
  Family 7  finite-sample robustness (Broderick et al.): smallest fraction of the most positively
            influential training points whose removal lowers test accuracy by >= delta
"""
import time
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score
from . import config as C
from .algorithms import make, fit_safe, true_label_score
from .data import stratified_order


def build_supersample(yp, n, seed):
    rng = np.random.default_rng([seed, 4000])
    idx = stratified_order(yp, rng)[:2 * n]
    idx = rng.permutation(idx)
    return idx.reshape(n, 2)            # pair i = (idx[i,0], idx[i,1])


def run_supersample(name, Xp, yp, Xt, yt, scaler, n=C.N0, K=C.SS_DRAWS, seed=0):
    n = min(n, len(yp) // 2)
    pairs = build_supersample(yp, n, seed)
    flat = pairs.ravel()                       # 2n supersample indices; position 2i+u
    rng = np.random.default_rng([seed, 4001])
    U = rng.integers(0, 2, size=(K, n))
    preds = np.zeros((K, 2 * n), np.int8)
    scores = np.zeros((K, 2 * n))
    test_acc = np.zeros(K); train_acc = np.zeros(K); times = np.zeros(K)
    Xs, ys = Xp[flat], yp[flat]
    for k in range(K):
        sel = 2 * np.arange(n) + U[k]
        t = time.perf_counter()
        m, _ = fit_safe(make(name, k if C.TIER2_FRESH_SEEDS else 0, scaler), Xs[sel], ys[sel])   # fresh randomness (v0.2)
        times[k] = time.perf_counter() - t
        preds[k] = m.predict(Xs)
        scores[k] = true_label_score(m, Xs, ys)
        test_acc[k] = (m.predict(Xt) == yt).mean()
        train_acc[k] = (preds[k][sel] == ys[sel]).mean()
    return dict(pairs=pairs, U=U, preds=preds, scores=scores, ys=ys, test_acc=test_acc,
                train_acc=train_acc, times=times)


# ------------------------------------------------------------------ estimators
def _mi_plugin(u, f, n_f):
    """Plug-in MI (nats) between binary u and categorical f in {0..n_f-1}, Miller-Madow corrected."""
    K = len(u)
    joint = np.zeros((2, n_f))
    np.add.at(joint, (u, f), 1)
    pj = joint / K
    pu, pf = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    nz = pj > 0
    mi = float((pj[nz] * np.log(pj[nz] / (pu @ pf)[nz])).sum())
    # Miller-Madow: H_mm = H + (m-1)/(2K) per entropy; I = H(U)+H(F)-H(U,F)
    m_u, m_f, m_uf = (pu > 0).sum(), (pf > 0).sum(), nz.sum()
    mi -= (m_uf - m_u - m_f + 1) / (2 * K)
    return max(mi, 0.0)


def _mi_raw(u, f, n_f):
    """Uncorrected plug-in MI (nats)."""
    K = len(u)
    joint = np.zeros((2, n_f)); np.add.at(joint, (u, f), 1)
    pj = joint / K; pu, pf = pj.sum(1, keepdims=True), pj.sum(0, keepdims=True)
    nz = pj > 0
    return float((pj[nz] * np.log(pj[nz] / (pu @ pf)[nz])).sum())


def ecmi(res):
    """v0.9: loss-based (evaluated) CMI, I(U_i; (l(z_i0), l(z_i1))) with 0-1 losses (Hellstrom & Durisi 2022).
    By data processing it lower-bounds f-CMI, it still bounds the 0-1 generalisation gap, and with only 4 joint
    outcomes the Miller-Madow plug-in is nearly unbiased for any number of classes."""
    U, P, ys = res["U"], res["preds"], res["ys"]
    n = U.shape[1]
    L = (P != ys[None, :]).astype(int)
    I = np.array([_mi_plugin(U[:, i], 2 * L[:, 2 * i] + L[:, 2 * i + 1], 4) for i in range(n)])
    return dict(ecmi_mean=float(I.mean()), ecmi_bound=min(float(np.mean(np.sqrt(2 * I))), 1.0))


def fcmi(res):
    out = _fcmi(res)
    if "ys" in res:
        out.update(ecmi(res))
    return out


def _fcmi(res):
    U, P = res["U"], res["preds"]
    n = U.shape[1]
    Kc = int(max(P.max(), res["ys"].max())) + 1            # v0.5: multi-class (Kc^2 joint outcomes per pair)
    if Kc <= 2:
        I = np.array([_mi_plugin(U[:, i], Kc * P[:, 2 * i] + P[:, 2 * i + 1], Kc * Kc) for i in range(n)])
    else:
        # v0.7: with up to Kc^2 joint outcomes and K draws the plug-in MI is biased upwards for near-random
        # predictors (Miller-Madow is not enough). Subtract the mean plug-in MI under permuted selection
        # bits (same marginals, no dependence) and floor at zero.
        rng = np.random.default_rng(12345)
        I = []
        for i in range(n):
            f = Kc * P[:, 2 * i] + P[:, 2 * i + 1]
            raw = _mi_raw(U[:, i], f, Kc * Kc)
            null = np.mean([_mi_raw(rng.permutation(U[:, i]), f, Kc * Kc) for _ in range(20)])
            I.append(raw - null)
        I = np.array(I)
        # mean is reported unfloored-then-floored (approximately unbiased); the bound uses per-pair floors (conservative)
        bound = float(np.mean(np.sqrt(2 * np.clip(I, 0, None))))
        gap = float(np.mean(res["train_acc"] - res["test_acc"]))
        m_ = max(float(I.mean()), 0.0)
        return dict(fcmi_mean=m_, fcmi_sum=m_ * n, fcmi_bound=min(bound, 1.0), gen_gap=gap)
    bound = float(np.mean(np.sqrt(2 * I)))     # |E gen| <= (1/n) sum_i sqrt(2 I_i), 0-1 loss
    gap = float(np.mean(res["train_acc"] - res["test_acc"]))
    return dict(fcmi_mean=float(I.mean()), fcmi_sum=float(I.sum()), fcmi_bound=min(bound, 1.0), gen_gap=gap)


def membership(res):
    U, S = res["U"], res["scores"]
    K, n = U.shape
    member = np.zeros_like(S, bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    aucs = [roc_auc_score(member[k], S[k]) if np.ptp(S[k]) > 0 else 0.5 for k in range(K)]
    # audited epsilon lower bound: choose threshold on half A, evaluate on half B (Clopper-Pearson 95%)
    A, B = np.arange(K) % 2 == 0, np.arange(K) % 2 == 1
    sA, mA, sB, mB = S[A].ravel(), member[A].ravel(), S[B].ravel(), member[B].ravel()
    best_t, best = None, -np.inf
    for t in np.unique(np.quantile(sA, np.linspace(0.5, 0.995, 60))):
        tpr = (sA[mA] >= t).mean(); fpr = (sA[~mA] >= t).mean()
        if fpr > 0 and tpr > 0 and np.log(tpr / fpr) > best:
            best, best_t = np.log(tpr / fpr), t
    eps_lb = 0.0
    if best_t is not None:
        tp, P_ = int((sB[mB] >= best_t).sum()), int(mB.sum())
        fp, N_ = int((sB[~mB] >= best_t).sum()), int((~mB).sum())
        tpr_lo = beta.ppf(0.025, tp, P_ - tp + 1) if tp > 0 else 0.0
        fpr_hi = beta.ppf(0.975, fp + 1, N_ - fp)
        if tpr_lo > 0:
            eps_lb = max(0.0, float(np.log(tpr_lo / fpr_hi)))
    return dict(mia_auc=float(np.mean(aucs)), mia_adv=float(np.mean(aucs) - 0.5), eps_lb=eps_lb)


def lira(res, fpr_target=0.01):
    """Likelihood-ratio membership attack (Carlini et al. 2022, 'online' variant) using the
    supersample's own shadow models: for point j and target draw k, fit Gaussians to the logit
    true-label confidence of j over the OTHER draws where j was in / out, and score
    Lambda = log N(s; mu_in, sd_in) - log N(s; mu_out, sd_out). No extra training is needed.
    Returns AUC, TPR at 1% FPR and an audited epsilon lower bound (split-half, Clopper-Pearson)."""
    U, S = res["U"], res["scores"]
    K, n = U.shape
    member = np.zeros_like(S, bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    p = np.clip(S, 1e-6, 1 - 1e-6)
    L = np.log(p) - np.log1p(-p)
    s1_in, s2_in, c_in = (L * member).sum(0), (L ** 2 * member).sum(0), member.sum(0)
    s1_out, s2_out, c_out = (L * ~member).sum(0), (L ** 2 * ~member).sum(0), (~member).sum(0)
    Lam = np.zeros_like(L)
    for k in range(K):
        m = member[k]
        ci, co = c_in - m, c_out - ~m                                  # leave draw k out
        mi = (s1_in - m * L[k]) / np.maximum(ci, 1); mo = (s1_out - ~m * L[k]) / np.maximum(co, 1)
        vi = (s2_in - m * L[k] ** 2) / np.maximum(ci, 1) - mi ** 2
        vo = (s2_out - ~m * L[k] ** 2) / np.maximum(co, 1) - mo ** 2
        si, so = np.sqrt(np.maximum(vi, 0) + 0.01), np.sqrt(np.maximum(vo, 0) + 0.01)
        Lam[k] = (-0.5 * ((L[k] - mi) / si) ** 2 - np.log(si)) - (-0.5 * ((L[k] - mo) / so) ** 2 - np.log(so))
    aucs = [roc_auc_score(member[k], Lam[k]) if np.ptp(Lam[k]) > 0 else 0.5 for k in range(K)]
    flat_l, flat_m = Lam.ravel(), member.ravel()
    thr = np.quantile(flat_l[~flat_m], 1 - fpr_target)
    tpr_at = float((flat_l[flat_m] > thr).mean())
    A, B = np.arange(K) % 2 == 0, np.arange(K) % 2 == 1
    sA, mA, sB, mB = Lam[A].ravel(), member[A].ravel(), Lam[B].ravel(), member[B].ravel()
    best_t, best = None, -np.inf
    for t in np.unique(np.quantile(sA[~mA], np.linspace(0.5, 0.999, 80))):
        tpr = (sA[mA] > t).mean(); fpr = (sA[~mA] > t).mean()
        if fpr > 0 and tpr > 0 and np.log(tpr / fpr) > best:
            best, best_t = np.log(tpr / fpr), t
    eps_lb = 0.0
    if best_t is not None:
        tp, P_ = int((sB[mB] > best_t).sum()), int(mB.sum())
        fp, N_ = int((sB[~mB] > best_t).sum()), int((~mB).sum())
        tpr_lo = beta.ppf(0.025, tp, P_ - tp + 1) if tp > 0 else 0.0
        fpr_hi = beta.ppf(0.975, fp + 1, N_ - fp)
        if tpr_lo > 0:
            eps_lb = max(0.0, float(np.log(tpr_lo / fpr_hi)))
    return dict(lira_auc=float(np.mean(aucs)), lira_adv=float(np.mean(aucs) - 0.5), lira_tpr_at_1fpr=tpr_at,
                lira_eps_lb=eps_lb)


def memorisation(res):
    U, P, ys = res["U"], res["preds"], res["ys"]
    K, n = U.shape
    member = np.zeros(P.shape, bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    correct = P == ys[None, :]
    ta = res["test_acc"][:, None]
    with np.errstate(invalid="ignore"):
        acc_in = (correct & member).sum(0) / member.sum(0)
        acc_out = (correct & ~member).sum(0) / (~member).sum(0)
        infl = (ta * member).sum(0) / member.sum(0) - (ta * ~member).sum(0) / (~member).sum(0)
    mem = np.nan_to_num(acc_in - acc_out)
    pos = np.clip(mem, 0, None)
    srt = np.sort(pos)[::-1]
    top = max(1, int(0.05 * len(srt)))
    share = float(srt[:top].sum() / srt.sum()) if srt.sum() > 0 else np.nan
    g = np.sort(pos); cum = np.cumsum(g)
    gini = float(1 - 2 * np.sum(cum) / (len(g) * cum[-1]) + 1 / len(g)) if cum[-1] > 0 else np.nan
    return dict(mem_mean=float(mem.mean()), mem_top5_share=share, mem_gini=gini,
                frac_mem_gt_0p5=float((mem > 0.5).mean())), np.nan_to_num(infl), mem


def amip(name, Xp, yp, Xt, yt, scaler, res, infl, seed=0):
    """Drop the most positively influential members of draw 0's training set; retrain."""
    n = res["U"].shape[1]
    flat = res["pairs"].ravel()
    sel = 2 * np.arange(n) + res["U"][0]
    S = flat[sel]
    order = np.argsort(-infl[sel])
    base, _ = fit_safe(make(name, 0, scaler), Xp[S], yp[S])
    a0 = (base.predict(Xt) == yt).mean()
    rows, rng = [], np.random.default_rng([seed, 5000])
    for f in C.AMIP_FRACS:
        m = max(1, int(round(f * n)))
        keep = np.sort(order[m:])
        mdl, _ = fit_safe(make(name, 0, scaler), Xp[S[keep]], yp[S[keep]])
        drop_inf = a0 - (mdl.predict(Xt) == yt).mean()
        dr = []
        for r in range(C.AMIP_RANDOM_REPS):
            keep_r = rng.permutation(n)[m:]
            mr, _ = fit_safe(make(name, 0, scaler), Xp[S[keep_r]], yp[S[keep_r]])
            dr.append(a0 - (mr.predict(Xt) == yt).mean())
        rows.append(dict(algo=name, frac=f, m=m, drop_influential=float(drop_inf), drop_random=float(np.mean(dr))))
    hit = [r["frac"] for r in rows if r["drop_influential"] >= C.AMIP_DELTA]
    min_frac = min(hit) if hit else 2 * max(C.AMIP_FRACS)      # censored value
    return rows, dict(amip_min_frac=min_frac, amip_censored=not hit)
