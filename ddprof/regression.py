"""v0.15: regression version of the whole study.

Every proxy has a regression analogue, expressed in units of the target's standard deviation (targets are
standardised with public pool statistics, so sigma_y = 1). Results are written in the SAME schema as the
classification study ('acc' columns hold R^2 scores, 'flip' holds mean absolute prediction change, etc.), so that
ddprof.profiles.headline_table and the rank/profile machinery work unchanged on results_reg/.

  (all squared errors are capped at 4 sigma_y^2, see CAP)
  SE    N@90 on the R^2 learning curve (gain over the mean predictor, whose R^2 is 0)
  STAB  replace-one: mean |f_S(x) - f_S'(x)| over test points
  REP   RMS difference of test predictions between models trained on independent samples (shared seed)
  COMP  k*/n of a retrained subset reproducing >= 95% of training predictions within 0.1 sigma_y
  NOISE effective sample loss under 20% label corruption (targets replaced by permuted targets)
  CMI   loss-based CMI of the thresholded squared error (loss > median loss of the experiment)
  MIA   likelihood-ratio membership attack on exp(-squared error)
  MEM   E[squared error | out] - E[squared error | in], per example
  FRAG  R^2 lost when the most influential examples are dropped
  UNL   mean |f_S - f_{S minus j}| on test points after exact deletion (most memorised / random j)
"""
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge, BayesianRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import roc_auc_score

from . import config as C
from . import data as D
from .algorithms import PublicScaler
from .dpsgd import calibrate_sigma
from . import tier2 as T2

# ------------------------------------------------------------------ data
REG_DATASETS = ["197_cpu_act", "201_pol", "215_2dplanes", "218_house_8L", "225_puma8NH", "227_cpu_small",
                "294_satellite_image", "344_mv", "503_wind", "537_houses", "564_fried", "529_pollen", "longtail_reg"]
REG_STREAMS = ["537_houses~pc1", "564_fried~pc1", "225_puma8NH~pc1", "197_cpu_act~pc1", "friedman_abrupt", "friedman_gradual"]


def make_longtail_reg(n=6000, d=10, n_clusters=300, zipf_a=1.3, seed=0):
    """Regression version of the long-tailed task: Zipf-distributed sub-populations, each with its own random
    target level; rare sub-populations can only be predicted well if their few training points are memorised."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 4.0, size=(n_clusters, d)); levels = rng.normal(0, 1, n_clusters)
    w = 1.0 / np.arange(1, n_clusters + 1) ** zipf_a; w /= w.sum()
    z = rng.choice(n_clusters, size=n, p=w)
    return centres[z] + rng.normal(0, 1.0, size=(n, d)), levels[z] + rng.normal(0, 0.1, n)


def _friedman_stream(kind, N=40000, seed=0):
    """Friedman #1 with drift: the roles of features 0-4 and 5-9 swap at mid-stream (abrupt) or over the middle
    20% of the stream (gradual)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (N, 10))
    f = lambda Z: 10 * np.sin(np.pi * Z[:, 0] * Z[:, 1]) + 20 * (Z[:, 2] - 0.5) ** 2 + 10 * Z[:, 3] + 5 * Z[:, 4]
    y1, y2 = f(X[:, :5]), f(X[:, 5:])
    t = np.arange(N) / N
    w = (t > 0.5).astype(float) if kind == "abrupt" else np.clip((t - 0.4) / 0.2, 0, 1)
    use2 = rng.random(N) < w
    return X, np.where(use2, y2, y1) + rng.normal(0, 1, N)


def load_raw(name):
    if name == "longtail_reg":
        return make_longtail_reg()
    if name.startswith("friedman_"):
        return _friedman_stream(name.split("_")[1])
    from . import real_streams as RS
    if name in RS.REAL_STREAMS:
        return RS.load(name)
    if name.endswith("~pc1"):
        X, y = load_raw(name.split("~")[0])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
        pc1 = np.linalg.svd(Z - Z.mean(0), full_matrices=False)[2][0]
        o = np.argsort(Z @ pc1 + 1e-6 * np.random.default_rng(0).normal(size=len(y)))
        return X[o], y[o]
    X, y = D._pmlb(name)
    return X.astype(float), y.astype(float)


def split(X, y, seed=C.SEED):
    rng = np.random.default_rng(seed)
    o = rng.permutation(len(y))
    nt = min(C.TEST_MAX, int(0.3 * len(y)))
    te, pool = o[:nt], o[nt:nt + C.POOL_MAX]
    mu, sd = y[pool].mean(), y[pool].std() + 1e-12          # public target statistics -> sigma_y = 1
    return X[pool], (y[pool] - mu) / sd, X[te], (y[te] - mu) / sd


def load(name):
    X, y = load_raw(name)
    return split(X, y)


def sample(n_pool, n, rng):
    return rng.permutation(n_pool)[:n]


CAP = 4.0          # squared errors are capped at 4 sigma_y^2 (|error| <= 2 sigma_y) so that a few wild predictions of
                   # very noisy learners cannot dominate means; R^2 is computed with the same capped loss.


def r2(y, p):
    return float(1 - np.mean(np.minimum((y - p) ** 2, CAP)) / max(np.var(y), 1e-12))


# ------------------------------------------------------------------ learners
class _PublicPrep:
    """Public standardisation, rows clipped to unit norm (with intercept), targets clipped to [-B, B] and scaled by 1/B."""
    B = 3.0

    def _x(self, X):
        Z = self.scaler.transform(np.nan_to_num(X)) if self.scaler is not None else X
        Z = np.hstack([np.clip(Z, -5, 5), np.ones((len(Z), 1))])
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1.0)

    def _y(self, y):
        return np.clip(y, -self.B, self.B) / self.B


class DPSSPRidge(BaseEstimator, RegressorMixin, _PublicPrep):
    """(epsilon, delta)-DP ridge regression by sufficient-statistics perturbation (Gaussian mechanism on X'X and X'y;
    rows clipped to unit norm, targets to [-1, 1], replace-one L2 sensitivity sqrt(8)). epsilon >= 1e8 = no noise."""

    def __init__(self, epsilon=1.0, delta=1e-5, lam=0.01, scaler=None, random_state=None):
        self.epsilon, self.delta, self.lam, self.scaler, self.random_state = epsilon, delta, lam, scaler, random_state

    def fit(self, X, y):
        Z, t = self._x(X), self._y(y); n, d = Z.shape
        rng = np.random.default_rng(self.random_state)
        A, b = Z.T @ Z, Z.T @ t
        sig = 0.0 if self.epsilon >= 1e8 else np.sqrt(8) * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        E = rng.normal(0, sig, (d, d)); E = (E + E.T) / np.sqrt(2)
        e = rng.normal(0, sig, d)
        reg = self.lam * n + sig * np.sqrt(d)                  # keeps the noisy system well-posed
        self.w_ = np.linalg.solve(A + E + reg * np.eye(d), b + e)
        w0 = np.linalg.solve(A + reg * np.eye(d), b)
        self.noise_to_signal_ = float(np.linalg.norm(self.w_ - w0) / max(np.linalg.norm(w0), 1e-12))
        # predicted sample-size inflation: noise variance of w vs estimation variance (OLS sandwich, residual variance)
        res = t - Z @ w0; s2 = float(np.mean(res ** 2))
        Hi = np.linalg.inv(A + reg * np.eye(d))
        trcov = s2 * float(np.trace(Hi @ A @ Hi))
        if sig > 0:
            nd = []
            for _ in range(20):
                E_ = rng.normal(0, sig, (d, d)); E_ = (E_ + E_.T) / np.sqrt(2)
                nd.append(np.linalg.solve(A + E_ + reg * np.eye(d), b + rng.normal(0, sig, d)) - w0)
            self.pred_inflation_ = float(1 + np.mean([np.sum(v ** 2) for v in nd]) / max(trcov, 1e-12))
        else:
            self.pred_inflation_ = 1.0
        return self

    def predict(self, X):
        return self.B * (self._x(X) @ self.w_)


class LabelLaplaceRidge(BaseEstimator, RegressorMixin, _PublicPrep):
    """Ridge regression on labels privatised by the Laplace mechanism (targets clipped to [-1, 1], sensitivity 2;
    label-DP with epsilon_label; features NOT protected). The regression analogue of RR-LR."""

    def __init__(self, epsilon_label=1.0, random_state=None):
        self.epsilon_label, self.random_state = epsilon_label, random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        t = np.clip(y, -self.B, self.B) / self.B
        tn = t + rng.laplace(0, 2 / self.epsilon_label, len(t))
        self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, tn)
        # predicted inflation: label noise variance relative to residual variance
        res_var = max(float(np.var(t - make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, t).predict(X))), 1e-3)
        self.pred_inflation_ = float(1 + 2 * (2 / self.epsilon_label) ** 2 / res_var)
        self.noise_to_signal_ = float(np.sqrt(2) * (2 / self.epsilon_label) / max(np.std(t), 1e-12))
        return self

    def predict(self, X):
        return self.B * self.model_.predict(X)


class DPRFReg(BaseEstimator, RegressorMixin, _PublicPrep):
    """epsilon-DP random regression forest: data-independent random trees on publicly quantile-mapped features;
    each leaf stores a Laplace-noised count and a Laplace-noised sum of clipped targets (budget split equally
    between counts and sums and over trees)."""

    def __init__(self, epsilon=1.0, n_trees=10, max_depth=5, scaler=None, random_state=None):
        self.epsilon, self.n_trees, self.max_depth, self.scaler, self.random_state = epsilon, n_trees, max_depth, scaler, random_state

    def _z(self, X):
        qt = getattr(self.scaler, "qt_", None)
        return qt.transform(np.nan_to_num(X)) if qt is not None else X

    def _leaf(self, Z, t):
        node = np.zeros(len(Z), int)
        for _ in range(self.depth_):
            f, th = self.feat_[t][node], self.thr_[t][node]
            node = 2 * node + 1 + (Z[np.arange(len(Z)), f] > th)
        return node - (2 ** self.depth_ - 1)

    def fit(self, X, y):
        Z = self._z(X); n, d = Z.shape; t = self._y(y)
        rng = np.random.default_rng(self.random_state)
        self.depth_ = int(max(1, min(self.max_depth, np.floor(np.log2(max(n, 2) / 8)))))
        n_int, n_leaf = 2 ** self.depth_ - 1, 2 ** self.depth_
        scale = 2 * 2 * self.n_trees / self.epsilon
        self.feat_, self.thr_, self.val_ = [], [], []
        for k in range(self.n_trees):
            self.feat_.append(rng.integers(0, d, n_int)); self.thr_.append(rng.uniform(0.2, 0.8, n_int))
            leaf = self._leaf(Z, k)
            c = np.bincount(leaf, minlength=n_leaf).astype(float) + rng.laplace(0, scale, n_leaf)
            s = np.bincount(leaf, weights=t, minlength=n_leaf) + rng.laplace(0, scale, n_leaf)
            self.val_.append(np.clip(s / (np.maximum(c, 0.0) + scale / 2), -1, 1))   # shrink towards the (public) mean 0
        return self

    def predict(self, X):
        Z = self._z(X)
        return self.B * np.mean([self.val_[k][self._leaf(Z, k)] for k in range(self.n_trees)], 0)


class SGDMLPReg(BaseEstimator, RegressorMixin):
    """One-hidden-layer tanh MLP for regression (squared loss) trained by Poisson-subsampled minibatch SGD, with
    optional per-example clipping and Gaussian gradient noise (DP-SGD when calibrated), dropout and weight decay.
    Records the noise-to-signal ratio of training (injected noise, or dropout-induced gradient deviation)."""

    def __init__(self, epsilon=1.0, delta=1e-5, hidden=32, epochs=30, batch=32, lr=0.1, clip=1.0, noise=True,
                 noise_std=None, dropout=0.0, wd=0.0, scaler=None, random_state=None):
        self.epsilon, self.delta, self.hidden, self.epochs, self.batch, self.lr = epsilon, delta, hidden, epochs, batch, lr
        self.clip, self.noise, self.noise_std, self.dropout, self.wd = clip, noise, noise_std, dropout, wd
        self.scaler, self.random_state = scaler, random_state

    def _z(self, X):
        Z = self.scaler.transform(np.nan_to_num(X)) if self.scaler is not None else X
        return np.clip(Z, -5, 5)

    def fit(self, X, y):
        Z = self._z(X); n, d = Z.shape; t = np.clip(y, -5, 5)
        rng = np.random.default_rng(self.random_state)
        q = min(1.0, self.batch / n); steps = int(np.ceil(self.epochs / q))
        if self.noise_std is not None:
            std = float(self.noise_std)
        else:
            std = calibrate_sigma(q, steps, self.epsilon, self.delta) * self.clip if self.noise else 0.0
        H = self.hidden
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, H)); b1 = np.zeros(H); w2 = rng.normal(0, 1 / np.sqrt(H), H); b2 = 0.0
        denom = q * n; P = d * H + 2 * H + 1
        sig, noi, ddev, dsig = [], [], [], []
        for _ in range(steps):
            idx = np.where(rng.random(n) < q)[0] if q < 1 else np.arange(n)
            g = [np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(w2), 0.0]
            if len(idx):
                Xb, yb = Z[idx], t[idx]
                h = np.tanh(Xb @ W1 + b1)
                if self.dropout > 0:
                    mask = (rng.random(h.shape) >= self.dropout) / (1 - self.dropout)
                    dzf = h @ w2 + b2 - yb; dpf = (dzf[:, None] * w2[None, :]) * (1 - h ** 2)
                    gfull = np.concatenate([(Xb.T @ dpf).ravel(), dpf.sum(0), (dzf[:, None] * h).sum(0), [dzf.sum()]])
                else:
                    mask = 1.0
                hd = h * mask
                dz = hd @ w2 + b2 - yb
                gw2 = dz[:, None] * hd; gb2 = dz
                dpre = (dz[:, None] * w2[None, :]) * (1 - h ** 2) * mask
                gW1 = Xb[:, :, None] * dpre[:, None, :]; gb1 = dpre
                if np.isfinite(self.clip):
                    nrm = np.sqrt((gW1 ** 2).sum((1, 2)) + (gb1 ** 2).sum(1) + (gw2 ** 2).sum(1) + gb2 ** 2)
                    f = np.minimum(1.0, self.clip / np.maximum(nrm, 1e-12))
                else:
                    f = np.ones(len(idx))
                g = [(gW1 * f[:, None, None]).sum(0), (gb1 * f[:, None]).sum(0), (gw2 * f[:, None]).sum(0), float((gb2 * f).sum())]
                if self.dropout > 0:
                    gm = np.concatenate([g[0].ravel(), g[1], g[2], [g[3]]])
                    ddev.append(float(np.linalg.norm(gm - gfull))); dsig.append(float(np.linalg.norm(gfull)))
            sig.append(np.sqrt(sum(float(np.sum(np.square(gi))) for gi in g))); noi.append(std * np.sqrt(P))
            if std > 0:
                g = [g[0] + rng.normal(0, std, W1.shape), g[1] + rng.normal(0, std, H), g[2] + rng.normal(0, std, H), g[3] + rng.normal(0, std)]
            W1 -= self.lr * (g[0] / denom + self.wd * W1); b1 -= self.lr * g[1] / denom
            w2 -= self.lr * (g[2] / denom + self.wd * w2); b2 -= self.lr * g[3] / denom
            if not np.all(np.isfinite(w2)):
                W1, b1, w2, b2 = np.nan_to_num(W1), np.nan_to_num(b1), np.zeros(H), 0.0
        self.W1_, self.b1_, self.w2_, self.b2_ = W1, b1, w2, b2
        self.noise_to_signal_ = float(np.mean(ddev) / max(np.mean(dsig), 1e-12)) if dsig else float(np.mean(noi) / max(np.mean(sig), 1e-12))
        return self

    def predict(self, X):
        return np.clip(np.tanh(self._z(X) @ self.W1_ + self.b1_) @ self.w2_ + self.b2_, -10, 10)


GRIDS = {"Ridge": {"ridge__alpha": [0.01, 0.1, 1, 10]}, "kNN": {"kneighborsregressor__n_neighbors": [1, 3, 5, 15]},
         "SVR": {"svr__C": [0.1, 1, 10, 100]}, "CART": {"max_depth": [2, 4, 8, None]},
         "RF": {"max_features": [0.2, 0.5, 0.8, 1.0]}, "ET": {"max_features": [0.2, 0.5, 0.8, 1.0]},
         "GBT": {"learning_rate": [0.03, 0.1, 0.3, 1.0]}, "AdaBoost": {"learning_rate": [0.1, 0.3, 1.0, 3.0]},
         "MLP": {"mlpregressor__alpha": [1e-5, 1e-3, 1e-1, 1.0]}}
SPACES = {"Ridge": {"ridge__alpha": np.logspace(-3, 2, 50)}, "kNN": {"kneighborsregressor__n_neighbors": list(range(1, 31))},
          "SVR": {"svr__C": np.logspace(-2, 3, 50), "svr__gamma": ["scale", 0.01, 0.1, 1.0]},
          "CART": {"max_depth": [1, 2, 3, 4, 6, 8, 12, None], "min_samples_leaf": [1, 2, 5, 10]},
          "RF": {"max_features": [0.1, 0.3, 0.5, 0.7, 1.0], "min_samples_leaf": [1, 2, 5]},
          "ET": {"max_features": [0.1, 0.3, 0.5, 0.7, 1.0], "min_samples_leaf": [1, 2, 5]},
          "GBT": {"learning_rate": np.logspace(-2, 0, 20), "max_depth": [2, 3, 4, 6]},
          "AdaBoost": {"learning_rate": np.logspace(-1.5, 0.5, 20), "loss": ["linear", "square", "exponential"]},
          "MLP": {"mlpregressor__alpha": np.logspace(-5, 0, 30), "mlpregressor__learning_rate_init": [1e-3, 3e-3, 1e-2]}}
ORDINARY = ["OLS", "Ridge", "BayesRidge", "kNN", "SVR", "CART", "RF", "ET", "GBT", "AdaBoost", "MLP", "SGD-MLP"]
PRIVATE = ["DP-SSP(e=1)", "DP-SSP(e=8)", "DP-MLP(e=1)", "DP-MLP(e=8)", "DP-RF(e=1)", "DP-RF(e=8)"]
NOISE = ["LapLabel-Ridge", "Noisy-MLP"]
ALGORITHMS = ORDINARY + PRIVATE + NOISE
FAMILY = {**{a: "ordinary" for a in ORDINARY}, **{a: "private" for a in PRIVATE}, **{a: "noise" for a in NOISE}}


def make(name, seed=0, scaler=None):
    s = seed
    if name.endswith("@tuned") or name.endswith("@rsn8"):
        base, how = name.split("@")
        est = make(base, seed, scaler)
        if how == "tuned":
            return GridSearchCV(est, GRIDS[base], cv=3, scoring="r2", n_jobs=1, error_score="raise")
        return RandomizedSearchCV(est, SPACES[base], n_iter=8, cv=3, scoring="r2", n_jobs=1, random_state=s, error_score="raise")
    if name == "OLS":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "BayesRidge":
        return make_pipeline(StandardScaler(), BayesianRidge())
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5))
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR())
    if name == "CART":
        return DecisionTreeRegressor(random_state=s)
    if name.startswith("CART-d"):
        dd = name[6:]
        return DecisionTreeRegressor(max_depth=None if dd == "inf" else int(dd), random_state=s)
    if name == "RF":
        return RandomForestRegressor(n_estimators=100, random_state=s, n_jobs=1)
    if name == "ET":
        return ExtraTreesRegressor(n_estimators=100, random_state=s, n_jobs=1)
    if name == "GBT":
        return GradientBoostingRegressor(random_state=s)
    if name == "AdaBoost":
        return AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=3), n_estimators=50, random_state=s)
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=500, random_state=s))
    if name == "SGD-MLP":
        return SGDMLPReg(noise=False, scaler=scaler, random_state=s)
    if name.startswith("DP-MLP"):
        return SGDMLPReg(epsilon=float(name.split("e=")[1].rstrip(")")), scaler=scaler, random_state=s)
    if name.startswith("DP-SSP"):
        return DPSSPRidge(epsilon=float(name.split("e=")[1].rstrip(")")), scaler=scaler, random_state=s)
    if name.startswith("DP-RF"):
        return DPRFReg(epsilon=float(name.split("e=")[1].rstrip(")")), scaler=scaler, random_state=s)
    if name == "LapLabel-Ridge":
        return LabelLaplaceRidge(epsilon_label=1.0, random_state=s)
    if name == "Noisy-MLP" or name.startswith("Noisy-MLP(s="):
        std = 1.0 if name == "Noisy-MLP" else float(name.split("s=")[1].rstrip(")"))
        return SGDMLPReg(noise=std > 0, clip=np.inf, noise_std=std if std > 0 else None, scaler=scaler, random_state=s)
    if name.startswith("MLP-h"):
        H = int(name[5:].split("-")[0]); wd = 1e-2 if name.endswith("-wd") else 0.0
        # learning rate scaled down for very wide layers (the summed-gradient update grows with H; at H = 512 and
        # lr = 0.1 plain SGD on squared loss diverges)
        return SGDMLPReg(noise=False, clip=np.inf, hidden=H, wd=wd, epochs=60, lr=0.1 * min(1.0, 128 / H), scaler=scaler, random_state=s)
    if name.startswith("MLP-p"):
        return SGDMLPReg(noise=False, clip=np.inf, hidden=128, dropout=float(name[5:]), epochs=60, scaler=scaler, random_state=s)
    raise KeyError(name)


def fit(name, X, y, seed, scaler):
    t = time.perf_counter()
    try:
        m = make(name, seed, scaler).fit(X, y); failed = False
    except Exception:
        m = DummyRegressor().fit(np.nan_to_num(X), y); failed = True
    return m, time.perf_counter() - t, failed


def pred(m, X):
    return np.nan_to_num(np.asarray(m.predict(X), float))


# ------------------------------------------------------------------ tier 1
LC_GRID, LC_REPS = [16, 32, 64, 128, 256, 512, 1024, 2048], 3


def learning_curves(name, Xp, yp, Xt, yt, sc, noise=0.0, reps=LC_REPS, grid=None, seed=0):
    rows = []
    for n in [n for n in (grid or LC_GRID) if n <= len(yp)]:
        for r in range(reps):
            rng = np.random.default_rng([seed, n, r, int(noise * 100)])
            idx = sample(len(yp), n, rng); yy = yp[idx].copy()
            if noise > 0:
                k = rng.random(n) < noise
                yy[k] = rng.permutation(yp)[:k.sum()]
            m, dt, failed = fit(name, Xp[idx], yy, r, sc)
            rows.append(dict(algo=name, n=n, rep=r, noise=noise, acc=r2(yt, pred(m, Xt)), fit_time=dt, failed=failed))
    return rows


def stability(name, Xp, yp, Xt, yt, sc, n0=C.N0, seed=0, probes=None):
    rows = []; probes = probes or C.STAB_PROBES
    for b in range(C.STAB_BASES):
        rng = np.random.default_rng([seed, 1000 + b]); o = rng.permutation(len(yp)); S, rest = o[:n0], o[n0:]
        m0, _, _ = fit(name, Xp[S], yp[S], 0, sc); p0 = pred(m0, Xt); a0 = r2(yt, p0)
        for j in range(probes // C.STAB_BASES):
            S2 = S.copy(); S2[rng.integers(n0)] = rest[rng.integers(len(rest))]
            m1, dt, _ = fit(name, Xp[S2], yp[S2], 0, sc); p1 = pred(m1, Xt)
            rows.append(dict(algo=name, base=b, probe=j, flip=float(np.mean(np.abs(p0 - p1))), dacc=abs(r2(yt, p1) - a0), fit_time=dt))
    return rows


def replicability(name, Xp, yp, Xt, yt, sc, n0=C.N0, R=C.REP_SAMPLES, seed=0):
    sh, ind, sd = [], [], []
    for r in range(R):
        idx = sample(len(yp), n0, np.random.default_rng([seed, 2000 + r]))
        sh.append(pred(fit(name, Xp[idx], yp[idx], 0, sc)[0], Xt)); ind.append(pred(fit(name, Xp[idx], yp[idx], r + 1, sc)[0], Xt))
    idx0 = sample(len(yp), n0, np.random.default_rng([seed, 2000]))
    for r in range(R):
        sd.append(pred(fit(name, Xp[idx0], yp[idx0], 100 + r, sc)[0], Xt))
    rms = lambda P: float(np.mean([np.sqrt(np.mean((P[i] - P[j]) ** 2)) for i in range(len(P)) for j in range(i + 1, len(P))]))
    return [dict(algo=name, agree_shared=1 - rms(sh), agree_indep=1 - rms(ind), agree_seed_only=1 - rms(sd),
                 exact_shared=0.0, global_stability=np.nan)]


def compression(name, Xp, yp, Xt, yt, sc, n0=C.N0, seed=0, tol=0.1, head=0.95):
    rng = np.random.default_rng([seed, 3000]); S = sample(len(yp), n0, rng)
    XS, yS = Xp[S], yp[S]
    full, _, _ = fit(name, XS, yS, 0, sc); ptr, pt = pred(full, XS), pred(full, Xt)
    K = list(rng.permutation(n0)[:8]); batch = max(2, int(0.05 * n0))
    while True:
        mK, _, _ = fit(name, XS[K], yS[K], 0, sc); pk = pred(mK, XS)
        agree = np.abs(pk - ptr) <= tol
        if agree.mean() >= head or len(K) >= n0:
            break
        inK = np.zeros(n0, bool); inK[K] = True
        cand = np.where(~agree & ~inK)[0]; cand = cand if len(cand) else np.where(~inK)[0]
        K.extend(rng.choice(cand, size=min(batch, len(cand)), replace=False).tolist())
    return [dict(algo=name, k=len(K), ratio=len(K) / n0, full_test_err=1 - r2(yt, pt), hK_test_err=1 - r2(yt, pred(mK, Xt)),
                 test_agree_95=float((np.abs(pred(mK, Xt) - pt) <= tol).mean()), comp_bound=np.nan, native_ratio=np.nan)]


def unlearning(name, Xp, yp, Xt, yt, sc, raw_path, seed=0, n_rand=10, n_mem=10, tol=0.1):
    if not raw_path.exists():
        return []
    d = np.load(raw_path); pairs, U, mem = d["pairs"], d["U"], d["mem"]; n = pairs.shape[0]
    pos = 2 * np.arange(n) + U[0]; S = pairs.ravel()[pos]
    m0, _, _ = fit(name, Xp[S], yp[S], 0, sc); p0 = pred(m0, Xt)
    rng = np.random.default_rng([seed, 9000])
    rows = []
    for kind, idx in (("random", rng.choice(n, n_rand, replace=False)), ("memorised", np.argsort(-mem[pos])[:n_mem])):
        for j in idx:
            keep = np.delete(np.arange(n), j)
            m1, dt, _ = fit(name, Xp[S[keep]], yp[S[keep]], 0, sc); p1 = pred(m1, Xt)
            xj = Xp[S[j]][None, :]
            rows.append(dict(algo=name, kind=kind, j=int(S[j]), mem=float(mem[pos][j]), disagree=float(np.mean(np.abs(p0 - p1))),
                             free=bool(np.max(np.abs(p0 - p1)) < 1e-9), self_change=bool(abs(pred(m0, xj)[0] - pred(m1, xj)[0]) > tol),
                             was_correct=bool(abs(pred(m0, xj)[0] - yp[S[j]]) <= tol), fit_time=dt))
    return rows


CONDITIONS = ["label_noise", "irrelevant", "missing", "selection"]


def conditions(name, Xp, yp, Xt, yt, sc, seed=0, reps=2, n=512):
    from sklearn.impute import SimpleImputer
    rows = []
    for ci, cond in enumerate(CONDITIONS):
        rng0 = np.random.default_rng([seed, 6000 + ci])
        Xp2, Xt2 = Xp, Xt
        if cond == "irrelevant":
            Xp2 = np.hstack([Xp, rng0.normal(size=(len(Xp), 2 * Xp.shape[1]))]); Xt2 = np.hstack([Xt, rng0.normal(size=(len(Xt), 2 * Xt.shape[1]))])
        if cond == "missing":
            Xp2 = np.where(rng0.random(Xp.shape) < 0.2, np.nan, Xp)
        sc2 = PublicScaler().fit(np.where(np.isnan(Xp2), np.nanmean(Xp2, 0), Xp2)) if cond in ("irrelevant", "missing") else sc
        for r in range(reps):
            rng = np.random.default_rng([seed, 6100 + ci, r])
            if cond == "selection":       # biased sample: inclusion probability rises with the first principal direction
                z = (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-12); s = z @ np.linalg.svd(z - z.mean(0), full_matrices=False)[2][0]
                p = 1 / (1 + np.exp(-2 * (s - np.median(s)) / (s.std() + 1e-12))); idx = rng.choice(len(yp), n, replace=False, p=p / p.sum())
            else:
                idx = sample(len(yp), n, rng)
            yy = yp[idx].copy()
            if cond == "label_noise":
                k = rng.random(n) < 0.2; yy[k] = rng.permutation(yp)[:k.sum()]
            X_tr = Xp2[idx]
            if cond == "missing":
                imp = SimpleImputer().fit(X_tr); X_tr = imp.transform(X_tr); X_te = Xt2
            else:
                X_te = Xt2
            m, dt, failed = fit(name, X_tr, yy, r, sc2)
            rows.append(dict(algo=name, cond=cond, n=n, rep=r, acc=r2(yt, pred(m, X_te)), fit_time=dt, failed=failed))
    return rows


DRIFT_SIZES, WINDOWS = [128, 1024], [256, 1024, 4096]


def temporal_drift(name, ds, seed=0):
    X, y = load_raw(ds); mu, sd = y.mean(), y.std() + 1e-12; y = (y - mu) / sd
    N = len(y); a, b = int(0.6 * N), int(0.8 * N)
    rng0 = np.random.default_rng([seed, 7000]); past = rng0.permutation(a)
    te_iid, pool = past[:1000], past[1000:1000 + C.POOL_MAX]
    fut = rng0.choice(np.arange(b, N), size=min(2000, N - b), replace=False)
    sc = PublicScaler().fit(X[pool]); rows = []
    recent_all = np.setdiff1d(np.arange(a), te_iid)
    for r in range(3):
        rng = np.random.default_rng([seed, 7100, r])
        for n in DRIFT_SIZES:
            for mode in ("random", "recent"):
                if mode == "recent" and r > 0:
                    continue
                idx = pool[sample(len(pool), n, rng)] if mode == "random" else recent_all[-n:]
                m, _, failed = fit(name, X[idx], y[idx], r, sc)
                rows.append(dict(algo=name, n=n, rep=r, mode=mode, acc_iid=r2(y[te_iid], pred(m, X[te_iid])),
                                 acc_future=r2(y[fut], pred(m, X[fut])), failed=failed))
    return rows


STREAM_LEARNERS = ["HTR", "HATR", "ARFR"]


def prequential(name, ds, warm=1024, seg=5000, every=500):
    X, y = load_raw(ds); mu, sd = y.mean(), y.std() + 1e-12; y = (y - mu) / sd
    N = len(y); a, b = int(0.6 * N), int(0.8 * N)
    S = np.arange(b, min(N, b + seg)); rows = []
    sq = lambda p, t: np.minimum((p - t) ** 2, CAP)
    if name in STREAM_LEARNERS:
        from river import tree, forest
        m = {"HTR": tree.HoeffdingTreeRegressor(), "HATR": tree.HoeffdingAdaptiveTreeRegressor(seed=0),
             "ARFR": forest.ARFRegressor(n_models=10, seed=0)}[name]
        cols = [f"x{j}" for j in range(X.shape[1])]
        for i in range(a - warm, a):
            m.learn_one(dict(zip(cols, X[i])), float(y[i]))
        err = []
        for i in S:
            xi = dict(zip(cols, X[i])); p = m.predict_one(xi) or 0.0
            err.append(sq(p, y[i])); m.learn_one(xi, float(y[i]))
        modes = {"stream": np.array(err)}
    else:
        base = np.arange(a - warm, a); sc = PublicScaler().fit(X[base])
        m0, _, _ = fit(name, X[base], y[base], 0, sc); modes = {"frozen": sq(pred(m0, X[S]), y[S])}
        for wsz, lab in [(256, "retrain256"), (1024, "retrain"), (4096, "retrain4096")]:
            hist = list(np.arange(max(0, a - wsz), a)); w = np.array(hist[-wsz:]); sc = PublicScaler().fit(X[w])
            m, _, _ = fit(name, X[w], y[w], 0, sc); e = np.zeros(len(S))
            for c0 in range(0, len(S), every):
                ch = S[c0:c0 + every]; e[c0:c0 + len(ch)] = sq(pred(m, X[ch]), y[ch])
                hist.extend(ch.tolist()); w = np.array(hist[-wsz:]); sc = PublicScaler().fit(X[w]); m, _, _ = fit(name, X[w], y[w], 0, sc)
            modes[lab] = e
    vy = max(np.var(y[S]), 1e-12)
    for mode, e in modes.items():
        rows.append(dict(algo=name, mode=mode, acc=float(1 - np.mean(e) / vy)))   # prequential R^2
    return rows


# ------------------------------------------------------------------ tier 2
def run_supersample(name, Xp, yp, Xt, yt, sc, n=C.N0, K=64, seed=0):
    n = min(n, len(yp) // 2)
    rng = np.random.default_rng([seed, 4000]); pairs = rng.permutation(len(yp))[:2 * n].reshape(n, 2)
    flat = pairs.ravel(); U = np.random.default_rng([seed, 4001]).integers(0, 2, size=(K, n))
    preds = np.zeros((K, 2 * n)); test_r2 = np.zeros(K); times = np.zeros(K)
    Xs, ys = Xp[flat], yp[flat]
    for k in range(K):
        sel = 2 * np.arange(n) + U[k]
        t = time.perf_counter(); m, _, _ = fit(name, Xs[sel], ys[sel], k, sc); times[k] = time.perf_counter() - t
        preds[k] = pred(m, Xs); test_r2[k] = r2(yt, pred(m, Xt))
    return dict(pairs=pairs, U=U, preds=preds, ys=ys, test_acc=test_r2, times=times)


def summarise(res):
    U, P, ys = res["U"], res["preds"], res["ys"]; K, n = U.shape
    L = np.minimum((P - ys[None, :]) ** 2, CAP)
    member = np.zeros(P.shape, bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    # loss-based CMI of the thresholded loss (loss > median loss of the experiment)
    thr = float(np.median(L)); Lb = (L > thr).astype(int)
    I = np.array([T2._mi_plugin(U[:, i], 2 * Lb[:, 2 * i] + Lb[:, 2 * i + 1], 4) for i in range(n)])
    gap = float(np.mean([Lb[k][~member[k]].mean() - Lb[k][member[k]].mean() for k in range(K)]))
    with np.errstate(invalid="ignore"):
        l_in = (L * member).sum(0) / member.sum(0); l_out = (L * ~member).sum(0) / (~member).sum(0)
        ta = res["test_acc"][:, None]
        infl = (ta * member).sum(0) / member.sum(0) - (ta * ~member).sum(0) / (~member).sum(0)
    mem = np.nan_to_num(l_out - l_in)
    r = dict(scores=np.exp(-np.clip(L, 0, 30)), U=U)
    out = dict(fcmi_mean=float(I.mean()), fcmi_sum=float(I.sum()), fcmi_bound=min(float(np.mean(np.sqrt(2 * I))), 1.0),
               gen_gap=gap, ecmi_mean=float(I.mean()), mem_mean=float(mem.mean()), mem_median=float(np.median(mem)),
               train_r2=float(np.mean([1 - L[k][member[k]].mean() for k in range(K)])))
    out.update(T2.membership(r)); out.update(T2.lira(r))
    return out, np.nan_to_num(infl), mem


def amip(name, Xp, yp, Xt, yt, sc, res, infl, fracs=C.AMIP_FRACS):
    n = res["U"].shape[1]; S = res["pairs"].ravel()[2 * np.arange(n) + res["U"][0]]
    order = np.argsort(-infl[2 * np.arange(n) + res["U"][0]])
    a0 = r2(yt, pred(fit(name, Xp[S], yp[S], 0, sc)[0], Xt)); rows = []; rng = np.random.default_rng(5000)
    for f in fracs:
        m = max(1, int(round(f * n))); keep = np.sort(order[m:]); kr = rng.permutation(n)[m:]
        rows.append(dict(algo=name, frac=f, m=m, drop_influential=a0 - r2(yt, pred(fit(name, Xp[S[keep]], yp[S[keep]], 0, sc)[0], Xt)),
                         drop_random=a0 - r2(yt, pred(fit(name, Xp[S[kr]], yp[S[kr]], 0, sc)[0], Xt))))
    return rows
