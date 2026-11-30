"""Margin (Rademacher) generalisation bounds for learners with a normalisable real-valued score.

For a score g with |g| <= 1 drawn from a class G with empirical Rademacher complexity R_n(G),
with probability >= 1 - delta, simultaneously for all margins rho in (0, 1]
(Mohri, Rostamizadeh & Talwalkar, Foundations of ML, Thm 5.9 / Cor 5.11-style):
    err(h) <= emp_rho(g) + (4/rho) R_n(G) + sqrt(log log2(2/rho) / n) + sqrt(log(2/delta) / (2n)),
where emp_rho is the fraction of training points with y*g(x) < rho (labels in {-1,+1}).

* Linear models (LR, LDA, DP-LR): g(x) = (w.x + b) / (||(w,b)|| r), r = max_i ||(x_i, 1)|| on the
  (transformed) training sample. For ||w|| <= 1, ||x|| <= 1: R_n <= 1/sqrt(n).
  (Using the sample radius r is the usual data-dependent shortcut; it is not a strict union bound over r.)
* AdaBoost: g = sum_t a_t h_t / sum_t |a_t| lies in the convex hull of decision stumps, whose
  Rademacher complexity equals that of the stumps; by Massart's lemma with at most 2 d (n+1) distinct
  stump labellings of the sample, R_n <= sqrt(2 ln(2 d (n+1)) / n).
"""
import numpy as np
from sklearn.pipeline import Pipeline

RHOS = np.geomspace(1e-3, 1.0, 60)


def _best_bound(margins, Rn, n, delta=0.05):
    best = (np.inf, np.nan)
    for rho in RHOS:
        b = (np.mean(margins < rho) + 4 * Rn / rho + np.sqrt(np.log(max(np.log2(2 / rho), 1.0001)) / n)
             + np.sqrt(np.log(2 / delta) / (2 * n)))
        if b < best[0]:
            best = (b, rho)
    return best


def margin_bound(name, model, X, y, delta=0.05):
    """Return dict(margin_bound, margin_rho, margin_emp_err) or NaNs if not applicable."""
    base = name.split("@")[0]
    if len(np.unique(y)) > 2:                       # bounds implemented for binary classification only
        return dict(margin_bound=np.nan, margin_rho=np.nan, margin_emp_err=np.nan)
    est = getattr(model, "best_estimator_", model)
    ys = 2 * y - 1
    n = len(y)
    try:
        if base in ("LR", "LDA") or base.startswith("DP-LR"):
            if isinstance(est, Pipeline):
                Z = est[:-1].transform(X); lin = est[-1]
                w, b = lin.coef_.ravel(), float(np.ravel(lin.intercept_)[0])
                Z1 = np.hstack([Z, np.ones((n, 1))]); wb = np.r_[w, b]
            else:                                   # DPLogReg: intercept is an appended feature
                Z1 = est._prep(X); wb = est.coef_
            r = np.linalg.norm(Z1, axis=1).max()
            g = (Z1 @ wb) / (np.linalg.norm(wb) * r)
            Rn = 1 / np.sqrt(n)
        elif base == "AdaBoost":
            a = est.estimator_weights_[: len(est.estimators_)]
            H = np.array([2 * h.predict(X) - 1 for h in est.estimators_])     # labels {0,1} -> {-1,1}
            g = (a @ H) / np.abs(a).sum()
            d = X.shape[1]
            Rn = np.sqrt(2 * np.log(2 * d * (n + 1)) / n)
        else:
            return dict(margin_bound=np.nan, margin_rho=np.nan, margin_emp_err=np.nan)
    except Exception:
        return dict(margin_bound=np.nan, margin_rho=np.nan, margin_emp_err=np.nan)
    m = ys * g
    b, rho = _best_bound(m, Rn, n, delta)
    return dict(margin_bound=float(min(b, 1.0)), margin_rho=float(rho), margin_emp_err=float(np.mean(m <= 0)),
                margin_raw=float(b))
