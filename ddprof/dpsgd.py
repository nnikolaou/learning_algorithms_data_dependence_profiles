"""DP-SGD for a one-hidden-layer MLP in numpy (no deep-learning framework needed on CPU).

Abadi et al. (2016): Poisson-subsampled minibatches (rate q), per-example gradient clipping to
L2 norm C, Gaussian noise N(0, sigma^2 C^2) added to the summed clipped gradients, division by the
expected batch size q n. Privacy accounting uses the Renyi-DP bound for the sampled Gaussian
mechanism at integer orders (Mironov, Talwar & Zhang 2019):
    A_alpha = sum_{k=0}^{alpha} C(alpha,k) (1-q)^{alpha-k} q^k exp((k^2 - k) / (2 sigma^2)),
    RDP(alpha) = T log(A_alpha) / (alpha - 1),   eps = min_alpha RDP(alpha) + log(1/delta)/(alpha-1).
sigma is calibrated by bisection to the target (eps, delta). With noise=False the same code gives a
non-private clipped-SGD twin ("SGD-MLP"), isolating the effect of the privacy noise.
Features are standardised with a public scaler (as for DP-LR); binary labels only.
"""
import functools
import numpy as np
from scipy.special import gammaln, logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin

ORDERS = np.arange(2, 257)


def rdp_eps(q, sigma, steps, delta):
    if q >= 1.0:                                  # full batch: plain Gaussian mechanism
        rdp = ORDERS / (2 * sigma ** 2)
    else:
        rdp = []
        for a in ORDERS:                          # (vectorised over k; ~2 ms per call)
            k = np.arange(a + 1)
            logterms = (gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1) + (a - k) * np.log1p(-q)
                        + k * np.log(q) + (k ** 2 - k) / (2 * sigma ** 2))
            rdp.append(logsumexp(logterms) / (a - 1))
        rdp = np.array(rdp)
    return float(np.min(steps * rdp + np.log(1 / delta) / (ORDERS - 1)))


@functools.lru_cache(maxsize=4096)
def calibrate_sigma(q, steps, eps, delta, lo=0.3, hi=200.0):
    if rdp_eps(q, hi, steps, delta) > eps:
        return hi
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if rdp_eps(q, mid, steps, delta) > eps:
            lo = mid
        else:
            hi = mid
    return hi


class DPSGDMLP(BaseEstimator, ClassifierMixin):
    def __init__(self, epsilon=1.0, delta=1e-5, hidden=32, epochs=30, batch=32, lr=0.5, clip=1.0,
                 noise=True, scaler=None, random_state=None, noise_std=None, dropout=0.0, wd=0.0):
        self.dropout, self.wd = dropout, wd   # v0.14: hidden-unit dropout rate and L2 weight decay (binary path)
        self.epsilon, self.delta, self.hidden, self.epochs, self.batch = epsilon, delta, hidden, epochs, batch
        self.lr, self.clip, self.noise, self.scaler, self.random_state = lr, clip, noise, scaler, random_state
        self.noise_std = noise_std   # v0.8: fixed absolute gradient-noise std (no clipping/accounting => NOT private)

    def _z(self, X):
        return self.scaler.transform(X) if self.scaler is not None else X

    def fit(self, X, y):
        Z = self._z(X); n, d = Z.shape
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        q = min(1.0, self.batch / n)
        steps = int(np.ceil(self.epochs / q))
        if self.noise_std is not None:
            self.sigma_, self._std = np.nan, float(self.noise_std)
        else:
            self.sigma_ = calibrate_sigma(q, steps, self.epsilon, self.delta) if self.noise else 0.0
            self._std = self.sigma_ * self.clip
        if len(self.classes_) > 2:
            return self._fit_softmax(Z, np.searchsorted(self.classes_, y), rng, q, steps)
        self.multi_ = False
        H = self.hidden
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, H)); b1 = np.zeros(H)
        w2 = rng.normal(0, 1 / np.sqrt(H), H); b2 = 0.0
        C, denom = self.clip, q * n
        sig_norm, noise_norm, P = [], [], d * H + 2 * H + 1
        v_samp, v_inj = [], []                      # v0.11: sampling variance of the summed gradient vs injected variance
        r_num, r_den = [], []                       # v0.11: risk-weighted (Fisher) versions
        drop_dev, drop_sig = [], []                 # v0.14: dropout-induced gradient deviation vs unmasked gradient
        for _ in range(steps):
            idx = np.where(rng.random(n) < q)[0] if q < 1 else np.arange(n)
            g = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
            if len(idx):
                Xb, yb = Z[idx], y[idx]
                h = np.tanh(Xb @ W1 + b1)
                if self.dropout > 0:                                    # v0.14: per-example dropout mask on hidden units
                    mask = (rng.random(h.shape) >= self.dropout) / (1 - self.dropout)
                    # dropout noise-to-signal: masked vs unmasked summed gradient (same minibatch)
                    pf = 1 / (1 + np.exp(-np.clip(h @ w2 + b2, -30, 30))); dzf = pf - yb
                    dpf = (dzf[:, None] * w2[None, :]) * (1 - h ** 2)
                    gfull = np.concatenate([(Xb.T @ dpf).ravel(), dpf.sum(0), (dzf[:, None] * h).sum(0), [dzf.sum()]])
                else:
                    mask = 1.0
                hd = h * mask
                p = 1 / (1 + np.exp(-np.clip(hd @ w2 + b2, -30, 30)))
                dz = p - yb                                             # (B,)
                gw2 = dz[:, None] * hd; gb2 = dz
                dpre = (dz[:, None] * w2[None, :]) * (1 - h ** 2) * mask  # (B,H)
                gW1 = Xb[:, :, None] * dpre[:, None, :]                 # (B,d,H)
                gb1 = dpre
                nrm = np.sqrt((gW1 ** 2).sum((1, 2)) + (gb1 ** 2).sum(1) + (gw2 ** 2).sum(1) + gb2 ** 2)
                f = np.minimum(1.0, C / np.maximum(nrm, 1e-12))
                g = [(gW1 * f[:, None, None]).sum(0), (gb1 * f[:, None]).sum(0), (gw2 * f[:, None]).sum(0),
                     float((gb2 * f).sum())]
                if len(idx) > 1:                    # sum_i ||g_i - mean||^2 over the (clipped) per-example gradients
                    sq = (nrm * f) ** 2
                    tot = sum(float(np.sum(np.square(gi))) for gi in g)
                    v_samp.append(float(sq.sum() - tot / len(idx)))
                    v_inj.append(self._std ** 2 * P if self.noise else 0.0)
                    Gf = np.hstack([(gW1 * f[:, None, None]).reshape(len(idx), -1), gb1 * f[:, None], gw2 * f[:, None], (gb2 * f)[:, None]])
                    Gm = Gf @ Gf.T                  # Gram matrix of per-example gradients
                    # injected vs sampling covariance, both weighted by the empirical Fisher F = Gf^T Gf / B:
                    # tr(F std^2 I) / tr(F . B F) = std^2 tr(G) / ||G||_F^2
                    r_num.append((self._std ** 2 if self.noise else 0.0) * float(np.trace(Gm)))
                    r_den.append(float(np.sum(Gm ** 2)))
            if self.dropout > 0 and len(idx):
                gm = np.concatenate([g[0].ravel(), g[1], g[2], [g[3]]])
                drop_dev.append(float(np.linalg.norm(gm - gfull))); drop_sig.append(float(np.linalg.norm(gfull)))
            sig_norm.append(np.sqrt(sum(float(np.sum(np.square(gi))) for gi in g)))
            noise_norm.append(self._std * np.sqrt(P) if self.noise else 0.0)
            if self.noise:
                g = [g[0] + rng.normal(0, self._std, W1.shape), g[1] + rng.normal(0, self._std, H),
                     g[2] + rng.normal(0, self._std, H), g[3] + rng.normal(0, self._std)]
            W1 -= self.lr * (g[0] / denom + self.wd * W1); b1 -= self.lr * g[1] / denom
            w2 -= self.lr * (g[2] / denom + self.wd * w2); b2 -= self.lr * g[3] / denom
        self.W1_, self.b1_, self.w2_, self.b2_ = W1, b1, w2, b2
        self.steps_ = steps
        # v0.9: noise-to-signal ratio = E||gradient noise|| / E||summed (clipped) gradient|| over all steps
        self.noise_to_signal_ = float(np.mean(noise_norm) / max(np.mean(sig_norm), 1e-12))
        # v0.11: predicted sample-size inflation. Injected noise acts like extra minibatch sampling noise, so SGD
        # needs (1 + V_inj / V_samp) times as many examples for the same gradient information.
        self.pred_inflation_ = float(1 + np.mean(v_inj) / max(np.mean(v_samp), 1e-12)) if v_samp else np.nan
        self.pred_inflation_risk_ = float(1 + np.mean(r_num) / max(np.mean(r_den), 1e-12)) if r_den else np.nan
        if drop_sig:                                # v0.14: dropout is a noise mechanism too; its NSR replaces the (zero) injected one
            self.noise_to_signal_ = float(np.mean(drop_dev) / max(np.mean(drop_sig), 1e-12))
        return self

    def _fit_softmax(self, Z, yi, rng, q, steps):
        """v0.5+: K-class softmax output; same clipping / sampling / noise / accounting (whole model)."""
        n, d = Z.shape; H, K = self.hidden, len(self.classes_)
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, H)); b1 = np.zeros(H)
        W2 = rng.normal(0, 1 / np.sqrt(H), (H, K)); b2 = np.zeros(K)
        C, denom = self.clip, q * n
        Y = np.eye(K)[yi]
        for _ in range(steps):
            idx = np.where(rng.random(n) < q)[0] if q < 1 else np.arange(n)
            g = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), np.zeros_like(b2)]
            if len(idx):
                Xb, Yb = Z[idx], Y[idx]
                h = np.tanh(Xb @ W1 + b1)
                o = h @ W2 + b2; o -= o.max(1, keepdims=True)
                p = np.exp(o); p /= p.sum(1, keepdims=True)
                dz = p - Yb                                              # (B,K)
                gW2 = h[:, :, None] * dz[:, None, :]; gb2 = dz
                dpre = (dz @ W2.T) * (1 - h ** 2)
                gW1 = Xb[:, :, None] * dpre[:, None, :]; gb1 = dpre
                nrm = np.sqrt((gW1 ** 2).sum((1, 2)) + (gb1 ** 2).sum(1) + (gW2 ** 2).sum((1, 2)) + (gb2 ** 2).sum(1))
                f = np.minimum(1.0, C / np.maximum(nrm, 1e-12))
                g = [(gW1 * f[:, None, None]).sum(0), (gb1 * f[:, None]).sum(0), (gW2 * f[:, None, None]).sum(0),
                     (gb2 * f[:, None]).sum(0)]
            if self.noise:
                g = [gi + rng.normal(0, self._std, gi.shape) for gi in g]
            W1 -= self.lr * g[0] / denom; b1 -= self.lr * g[1] / denom
            W2 -= self.lr * g[2] / denom; b2 -= self.lr * g[3] / denom
        self.W1_, self.b1_, self.W2_, self.b2_, self.multi_, self.steps_ = W1, b1, W2, b2, True, steps
        return self

    def decision_function(self, X):
        h = np.tanh(self._z(X) @ self.W1_ + self.b1_)
        if getattr(self, "multi_", False):
            return h @ self.W2_ + self.b2_
        return h @ self.w2_ + self.b2_

    def predict_proba(self, X):
        f = self.decision_function(X)
        if getattr(self, "multi_", False):
            e = np.exp(f - f.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
        p = 1 / (1 + np.exp(-np.clip(f, -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        f = self.decision_function(X)
        if getattr(self, "multi_", False):
            return self.classes_[np.argmax(f, 1)]
        return self.classes_[(f > 0).astype(int)]
