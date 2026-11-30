"""Learner registry. Iteration 0.1 uses library defaults ("defaults-only" scenario) with three
documented exceptions: LDA uses Ledoit-Wolf shrinkage (plain LDA is singular for n < d),
MLP uses a fixed architecture/regularisation, and DP-LR is our own implementation."""
import warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FAMILY = {"NB": "generative", "LDA": "generative", "LR": "linear", "kNN": "instance", "SVM": "kernel",
          "CART": "tree", "RF": "bagging", "ET": "bagging", "GBT": "boosting", "MLP": "neural",
          "DP-LR(e=1)": "private", "DP-LR(e=8)": "private", "Majority": "baseline",
          "AdaBoost": "boosting", "C-1NN": "instance",
          "SGD-MLP": "neural", "DP-MLP(e=1)": "private", "DP-MLP(e=8)": "private",
          "DP-RF(e=1)": "private", "DP-RF(e=8)": "private", "RR-LR": "noise", "Noisy-MLP": "noise"}

# Tuning grids for the "@tuned" scenario (first entry = default configuration). Keys use pipeline
# step names where the learner is wrapped in a StandardScaler pipeline.
GRIDS = {
    "NB": [{}, {"var_smoothing": 1e-6}, {"var_smoothing": 1e-3}, {"var_smoothing": 1e-1}],
    "LDA": [{}, {"lineardiscriminantanalysis__shrinkage": 0.1}, {"lineardiscriminantanalysis__shrinkage": 0.5},
            {"lineardiscriminantanalysis__shrinkage": 0.9}],
    "LR": [{}, {"logisticregression__C": 0.01}, {"logisticregression__C": 0.1}, {"logisticregression__C": 10.0}],
    "kNN": [{}, {"kneighborsclassifier__n_neighbors": 1}, {"kneighborsclassifier__n_neighbors": 15},
            {"kneighborsclassifier__n_neighbors": 31}],
    "SVM": [{}, {"svc__C": 0.1}, {"svc__C": 10.0}, {"svc__C": 100.0}],
    "CART": [{}, {"min_samples_leaf": 5}, {"min_samples_leaf": 20}, {"max_depth": 4}],
    "RF": [{}, {"min_samples_leaf": 5}, {"max_features": 0.5}, {"max_features": 0.5, "min_samples_leaf": 5}],
    "ET": [{}, {"min_samples_leaf": 5}, {"max_features": 0.5}, {"max_features": 0.5, "min_samples_leaf": 5}],
    "GBT": [{}, {"max_depth": 2}, {"learning_rate": 0.03}, {"subsample": 0.5}],
    "MLP": [{}, {"mlpclassifier__alpha": 1e-4}, {"mlpclassifier__alpha": 0.1}, {"mlpclassifier__alpha": 10.0}],
    "AdaBoost": [{}, {"n_estimators": 50}, {"n_estimators": 300}, {"learning_rate": 0.3}],
    "SGD-MLP": [{}, {"lr": 0.1}, {"epochs": 60}, {"hidden": 8}],                  # v0.4
}


class Tuned:
    """A_tuned: choose a configuration from GRIDS[name] by stratified 3-fold CV accuracy on the
    training sample itself (validation data is counted against n), then refit on all of it.
    Ties go to the earliest (default-first) configuration; the CV split uses the model seed
    (shared internal randomness). Falls back to the default if a class has < 3 examples."""

    def __init__(self, name, seed=0, public_scaler=None, folds=3):
        self.name, self.seed, self.public_scaler, self.folds = name, seed, public_scaler, folds

    def _make(self, cfg):
        return make_default(self.name, self.seed, self.public_scaler).set_params(**cfg)

    def fit(self, X, y):
        grid = GRIDS[self.name]
        self.best_idx_ = 0
        if np.bincount(y).min() >= self.folds:
            cv = StratifiedKFold(self.folds, shuffle=True, random_state=self.seed)
            scores = []
            for cfg in grid:
                acc = []
                for tr, va in cv.split(X, y):
                    try:
                        acc.append((self._make(cfg).fit(X[tr], y[tr]).predict(X[va]) == y[va]).mean())
                    except Exception:
                        acc.append(np.nan)
                scores.append(np.mean(acc) if not np.isnan(acc).any() else -np.inf)
            self.cv_scores_ = scores
            self.best_idx_ = int(np.argmax(scores))
        self.best_estimator_ = self._make(grid[self.best_idx_]).fit(X, y)
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)

    def __getattr__(self, attr):                 # delegate predict_proba / decision_function
        if attr.startswith("_") or attr in ("best_estimator_", "best_idx_", "cv_scores_", "classes_"):
            raise AttributeError(attr)
        return getattr(self.best_estimator_, attr)


def _lu(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# v0.5: continuous search spaces for budgeted random search (keys as in GRIDS)
SPACES = {
    "NB": lambda r, n, d: {"var_smoothing": _lu(r, 1e-10, 1.0)},
    "LDA": lambda r, n, d: {"lineardiscriminantanalysis__shrinkage": float(r.uniform(0, 1))},
    "LR": lambda r, n, d: {"logisticregression__C": _lu(r, 1e-3, 1e3)},
    "kNN": lambda r, n, d: {"kneighborsclassifier__n_neighbors": int(min(max(1, round(_lu(r, 1, 50))), max(1, int(n * 2 / 3) - 1)))},
    "SVM": lambda r, n, d: {"svc__C": _lu(r, 1e-2, 1e3), "svc__gamma": _lu(r, 1e-2, 10) / d},
    "CART": lambda r, n, d: {"max_depth": [None, 2, 3, 4, 6, 8, 12, 20][r.integers(8)], "min_samples_leaf": int(round(_lu(r, 1, 50)))},
    "RF": lambda r, n, d: {"max_features": float(r.uniform(0.1, 1)), "min_samples_leaf": int(round(_lu(r, 1, 20)))},
    "ET": lambda r, n, d: {"max_features": float(r.uniform(0.1, 1)), "min_samples_leaf": int(round(_lu(r, 1, 20)))},
    "GBT": lambda r, n, d: {"learning_rate": _lu(r, 0.01, 1.0), "max_depth": int(r.integers(1, 7)),
                            "n_estimators": int(r.integers(50, 301)), "subsample": float(r.uniform(0.5, 1))},
    "AdaBoost": lambda r, n, d: {"n_estimators": int(r.integers(25, 401)), "learning_rate": _lu(r, 0.05, 2.0)},
    "MLP": lambda r, n, d: {"mlpclassifier__alpha": _lu(r, 1e-5, 10), "mlpclassifier__hidden_layer_sizes": [(16,), (32,), (64, 64), (128,)][r.integers(4)]},
    "SGD-MLP": lambda r, n, d: {"lr": _lu(r, 0.05, 2.0), "epochs": int(r.integers(10, 81)), "hidden": [8, 16, 32, 64][r.integers(4)]},
}


class BudgetRandomSearch(Tuned):
    """A_rs(b): seeded random search (default configuration first, then draws from SPACES[name]),
    each configuration scored by stratified 3-fold CV on the training sample; stops starting new
    configurations once `budget` CPU-seconds (wall clock, one core) have been spent, then refits the
    best one. Because the stopping rule depends on elapsed time, the number of configurations
    evaluated (n_configs_) can differ between runs: compute is matched, the search is not."""

    def __init__(self, name, budget=1.0, seed=0, public_scaler=None, folds=3, max_configs=200):
        super().__init__(name, seed, public_scaler, folds)
        self.budget, self.max_configs = budget, max_configs

    def fit(self, X, y):
        import time as _t
        t0 = _t.perf_counter()
        rng = np.random.default_rng([self.seed, 8000])
        cfgs, scores = [{}], []
        self.best_cfg_ = {}
        if np.bincount(y).min() >= self.folds:
            cv = list(StratifiedKFold(self.folds, shuffle=True, random_state=self.seed).split(X, y))
            while len(scores) < self.max_configs:
                cfg = cfgs[len(scores)]
                acc = []
                for tr, va in cv:
                    try:
                        acc.append((self._make(cfg).fit(X[tr], y[tr]).predict(X[va]) == y[va]).mean())
                    except Exception:
                        acc.append(np.nan)
                scores.append(np.mean(acc) if not np.isnan(acc).any() else -np.inf)
                if _t.perf_counter() - t0 >= self.budget:
                    break
                cfgs.append(SPACES[self.name](rng, len(y) * (self.folds - 1) / self.folds, X.shape[1]))
            self.best_cfg_ = cfgs[int(np.argmax(scores))]
        self.n_configs_ = max(1, len(scores))
        self.best_idx_ = int(np.argmax(scores)) if scores else 0
        self.best_estimator_ = self._make(self.best_cfg_).fit(X, y)
        self.classes_ = self.best_estimator_.classes_
        return self

    def __getattr__(self, attr):
        if attr.startswith("_") or attr in ("best_estimator_", "best_idx_", "cv_scores_", "classes_", "n_configs_", "best_cfg_"):
            raise AttributeError(attr)
        return getattr(self.best_estimator_, attr)


class PublicScaler(StandardScaler):
    """The 'public' feature statistics given to private learners (v0.8): a StandardScaler plus a
    per-feature quantile map (fitted on the whole training pool, members and non-members alike)."""

    def fit(self, X, y=None):
        super().fit(X)
        from sklearn.preprocessing import QuantileTransformer
        Xn = np.where(np.isnan(X), np.nanmean(X, 0), X) if np.isnan(X).any() else X
        self.qt_ = QuantileTransformer(n_quantiles=min(200, len(X)), subsample=10000, random_state=0).fit(Xn)
        return self


class DPRandomForest(BaseEstimator, ClassifierMixin):
    """epsilon-DP random decision forest (in the spirit of Jagannathan, Pillaipakkamnatt & Wright 2012):
    tree structure (split features and thresholds) is drawn independently of the data on publicly
    quantile-transformed features (thresholds uniform in [0.2, 0.8]); leaves store class counts with Laplace noise of
    scale 2T/epsilon (replace-one L1 sensitivity 2 per tree, sequential composition over T trees).
    Prediction sums the noisy leaf counts over trees."""

    def __init__(self, epsilon=1.0, n_trees=10, max_depth=5, scaler=None, random_state=None):
        self.epsilon, self.n_trees, self.max_depth, self.scaler, self.random_state = epsilon, n_trees, max_depth, scaler, random_state

    def _z(self, X):
        # public quantile map to [0, 1] (falls back to clipped standardisation if unavailable)
        qt = getattr(self.scaler, "qt_", None)
        if qt is not None:
            return qt.transform(np.nan_to_num(X))
        Z = self.scaler.transform(X) if self.scaler is not None else X
        return (np.clip(np.nan_to_num(Z), -3, 3) + 3) / 6

    def _leaf(self, Z, t):
        node = np.zeros(len(Z), int)
        for _ in range(self.depth_):
            f, th = self.feat_[t][node], self.thr_[t][node]
            node = 2 * node + 1 + (Z[np.arange(len(Z)), f] > th)
        return node - (2 ** self.depth_ - 1)

    def fit(self, X, y):
        Z = self._z(X); n, d = Z.shape
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y); K = len(self.classes_); yi = np.searchsorted(self.classes_, y)
        self.depth_ = int(max(1, min(self.max_depth, np.floor(np.log2(max(n, 2) / 8)))))
        n_int, n_leaf = 2 ** self.depth_ - 1, 2 ** self.depth_
        self.feat_, self.thr_, self.counts_ = [], [], []
        for t in range(self.n_trees):
            self.feat_.append(rng.integers(0, d, n_int)); self.thr_.append(rng.uniform(0.2, 0.8, n_int))
            leaf = self._leaf(Z, t)
            c = np.zeros((n_leaf, K)); np.add.at(c, (leaf, yi), 1)
            self.counts_.append(c + rng.laplace(0, 2 * self.n_trees / self.epsilon, c.shape))
        return self

    def predict_proba(self, X):
        Z = self._z(X)
        # average of per-tree leaf class frequencies (noisy counts clipped at 0)
        P = 0
        for t in range(self.n_trees):
            c = np.clip(self.counts_[t][self._leaf(Z, t)], 0, None) + 1e-3
            P = P + c / c.sum(1, keepdims=True)
        return P / self.n_trees

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


class LabelRRLogReg(BaseEstimator, ClassifierMixin):
    """Logistic regression trained on labels privatised by K-ary randomised response (label-DP with
    epsilon_label; features are NOT protected). A non-DP 'noise' learner: label noise injected on purpose."""

    def __init__(self, epsilon_label=1.0, random_state=None):
        self.epsilon_label, self.random_state = epsilon_label, random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y); K = len(self.classes_); yi = np.searchsorted(self.classes_, y)
        if K < 2:                                        # degenerate single-class sample: constant predictor
            self.model_ = DummyClassifier(strategy="most_frequent").fit(X, y)
            return self
        keep = np.exp(self.epsilon_label) / (np.exp(self.epsilon_label) + K - 1)
        flip = rng.random(len(y)) > keep
        self.flip_prob_ = 1 - keep              # v0.10; binary effective-sample factor = (1 - 2 * flip_prob_)^2
        # v0.11: predicted sample-size inflation (K-ary RR shrinks the label signal by keep - (1-keep)/(K-1))
        self.pred_inflation_ = self.pred_inflation_risk_ = float(1 / (keep - (1 - keep) / (K - 1)) ** 2)
        yi = yi.copy(); yi[flip] = (yi[flip] + rng.integers(1, K, flip.sum())) % K
        if len(np.unique(yi)) < 2:
            self.model_ = DummyClassifier(strategy="most_frequent").fit(X, self.classes_[yi])
            return self
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, self.classes_[yi])
        return self

    def predict_proba(self, X):
        P = self.model_.predict_proba(X)
        out = np.zeros((len(X), len(self.classes_)))
        out[:, np.searchsorted(self.classes_, self.model_.classes_)] = P
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]


class CondensedNN(BaseEstimator, ClassifierMixin):
    """Hart's (1968) condensed nearest neighbour: a consistent 1-NN prototype subset found by
    repeated passes (random order) adding every point the current prototypes misclassify.
    The prototype set is a native sample-compression set (support_)."""

    def __init__(self, random_state=None, max_passes=10):
        self.random_state, self.max_passes = random_state, max_passes

    def fit(self, X, y):
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(y))
        store = [order[0]]
        for _ in range(self.max_passes):
            changed = False
            for i in order:
                P = Z[store]
                j = store[int(np.argmin(((P - Z[i]) ** 2).sum(1)))]
                if y[j] != y[i]:
                    store.append(i); changed = True
            if not changed:
                break
        self.support_ = np.array(sorted(set(store)))
        self.P_, self.py_ = Z[self.support_], y[self.support_]
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Z = self.scaler_.transform(X)
        d = (Z ** 2).sum(1)[:, None] - 2 * Z @ self.P_.T + (self.P_ ** 2).sum(1)[None, :]
        return self.py_[np.argmin(d, 1)]

    def predict_proba(self, X):
        p = self.predict(X)
        return (p[:, None] == self.classes_[None, :]).astype(float)


class DPLogReg(BaseEstimator, ClassifierMixin):
    """epsilon-DP L2-regularised logistic regression by output perturbation
    (Chaudhuri, Monteleoni & Sarwate 2011, Alg. 1).

    Features are standardised with a *public* scaler (fitted once on the whole training pool,
    which contains members and non-members symmetrically), row norms are clipped to 1 after
    appending a constant intercept feature, and the minimiser of
        (1/n) sum_i logloss_i + (lam/2) ||w||^2
    (L2-sensitivity 2/(n*lam)) is released with noise b, ||b|| ~ Gamma(d, 2/(n*lam*eps)),
    uniform direction. Multi-class (v0.7): one-vs-rest with epsilon/K per class.
    """

    def __init__(self, epsilon=1.0, lam=0.01, scaler=None, random_state=None):
        self.epsilon, self.lam, self.scaler, self.random_state = epsilon, lam, scaler, random_state

    def _prep(self, X):
        Z = self.scaler.transform(X) if self.scaler is not None else X
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        nrm = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.maximum(nrm, 1.0)

    def _release(self, Z, yb, eps, rng):
        n, d = Z.shape
        lr = LogisticRegression(C=1.0 / (n * self.lam), fit_intercept=False, max_iter=2000)
        lr.fit(Z, yb)
        w = lr.coef_.ravel()
        direction = rng.normal(size=d)
        direction /= np.linalg.norm(direction)
        radius = rng.gamma(shape=d, scale=2.0 / (n * self.lam * eps))
        self._nsr = getattr(self, "_nsr", []) + [radius / max(np.linalg.norm(w), 1e-12)]   # v0.10: ||b|| / ||w||
        # v0.11: predicted sample-size inflation = 1 + E||b||^2 / tr Cov(w_hat), with the sandwich estimate
        # Cov(w_hat) ~ H^-1 S H^-1 / n (H: Hessian of the regularised loss, S: covariance of per-example gradients)
        p_ = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        Hm = (Z * (p_ * (1 - p_))[:, None]).T @ Z / n + self.lam * np.eye(d)
        G = Z * (p_ - yb)[:, None] + self.lam * w[None, :]
        Hi = np.linalg.inv(Hm)
        trcov = float(np.trace(Hi @ np.cov(G.T) @ Hi)) / n
        eb2 = d * (d + 1) * (2.0 / (n * self.lam * eps)) ** 2
        self._infl = getattr(self, "_infl", []) + [1 + eb2 / max(trcov, 1e-12)]
        # risk-weighted: excess risk of the perturbation E[b'Hb] = E||b||^2 tr(H)/d vs estimation tr(H Cov) = tr(S H^-1)/n
        rcov = float(np.trace(np.cov(G.T) @ Hi)) / n
        self._infl_r = getattr(self, "_infl_r", []) + [1 + eb2 / d * float(np.trace(Hm)) / max(rcov, 1e-12)]
        return w + radius * direction

    def fit(self, X, y):
        Z = self._prep(X)
        self.classes_ = np.unique(y)
        rng = np.random.default_rng(self.random_state)
        self._nsr, self._infl, self._infl_r = [], [], []
        if len(self.classes_) > 2:
            # v0.7: one-vs-rest with the budget split equally over the K binary releases
            # (basic sequential composition => the K-tuple is epsilon-DP).
            K = len(self.classes_)
            self.coef_ = np.array([self._release(Z, (y == c).astype(int), self.epsilon / K, rng) for c in self.classes_])
            self.multi_ = True
            return self
        self.multi_ = False
        self.coef_ = self._release(Z, y, self.epsilon, rng)
        self.noise_to_signal_ = float(np.mean(self._nsr))
        self.pred_inflation_ = float(np.mean(self._infl))
        self.pred_inflation_risk_ = float(np.mean(self._infl_r))
        return self

    def decision_function(self, X):
        Z = self._prep(X)
        return Z @ self.coef_.T if getattr(self, "multi_", False) else Z @ self.coef_

    def predict_proba(self, X):
        f = self.decision_function(X)
        if getattr(self, "multi_", False):
            e = np.exp(f - f.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
        p = 1.0 / (1.0 + np.exp(-np.clip(f, -50, 50)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        f = self.decision_function(X)
        if getattr(self, "multi_", False):
            return self.classes_[np.argmax(f, 1)]
        return self.classes_[(f > 0).astype(int)]


def make(name, seed=0, public_scaler=None):
    """name may carry a scenario suffix, e.g. 'LR@tuned'. Learners without a grid (DP-LR, whose
    tuning would consume privacy budget, and C-1NN, which has no hyperparameter) are untuned."""
    base, _, scen = name.partition("@")
    if scen == "tuned" and base in GRIDS:
        return Tuned(base, seed, public_scaler)
    if scen.startswith("rsn") and base in SPACES:         # v0.6: 'GBT@rsn8' = random search, exactly 8 configs
        return BudgetRandomSearch(base, 1e9, seed, public_scaler, max_configs=int(scen[3:]))
    if scen.startswith("rs") and base in SPACES:          # e.g. 'GBT@rs3' = random search, 3 s budget
        return BudgetRandomSearch(base, float(scen[2:]), seed, public_scaler)
    return make_default(base, seed, public_scaler)


def make_default(name, seed=0, public_scaler=None):
    s = seed
    if name == "Majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "NB":
        return GaussianNB()
    if name == "LDA":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if name == "kNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=1.0, kernel="rbf", gamma="scale", random_state=s))
    if name == "CART":
        return DecisionTreeClassifier(random_state=s)
    if name.startswith("CART-d"):                         # v0.8 capacity dial, e.g. 'CART-d3', 'CART-dinf'
        dd = name[6:]
        return DecisionTreeClassifier(max_depth=None if dd == "inf" else int(dd), random_state=s)
    if name.startswith("DP-RF"):
        eps = float(name.split("e=")[1].rstrip(")"))
        return DPRandomForest(epsilon=eps, scaler=public_scaler, random_state=s)
    if name == "RR-LR":
        return LabelRRLogReg(epsilon_label=1.0, random_state=s)
    if name.startswith("MLP-h") or name.startswith("MLP-p"):
        # v0.14 dials (numpy one-hidden-layer MLP, plain SGD, no clipping, no injected noise, 60 epochs):
        #   width dial  'MLP-h<H>' (no weight decay) and 'MLP-h<H>-wd' (weight decay 1e-2);
        #   dropout dial 'MLP-p<rate>' (width 128)
        from .dpsgd import DPSGDMLP
        if name.startswith("MLP-h"):
            H = int(name[5:].split("-")[0]); wd = 1e-2 if name.endswith("-wd") else 0.0
            return DPSGDMLP(noise=False, clip=np.inf, hidden=H, wd=wd, epochs=60, scaler=public_scaler, random_state=s)
        return DPSGDMLP(noise=False, clip=np.inf, hidden=128, dropout=float(name[5:]), epochs=60, scaler=public_scaler, random_state=s)
    if name == "Noisy-MLP" or name.startswith("Noisy-MLP(s="):
        from .dpsgd import DPSGDMLP          # v0.9 dial: Noisy-MLP(s=x) = unclipped gradient noise of std x (not private)
        std = 1.0 if name == "Noisy-MLP" else float(name.split("s=")[1].rstrip(")"))
        return DPSGDMLP(noise=std > 0, clip=np.inf, noise_std=std, scaler=public_scaler, random_state=s)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=1)
    if name == "ET":
        return ExtraTreesClassifier(n_estimators=100, random_state=s, n_jobs=1)
    if name == "GBT":
        return GradientBoostingClassifier(random_state=s)
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3,
                                                             max_iter=500, random_state=s))
    if name == "AdaBoost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=100, random_state=s)
    if name == "C-1NN":
        return CondensedNN(random_state=s)
    if name == "SGD-MLP" or name.startswith("DP-MLP"):
        from .dpsgd import DPSGDMLP
        if name == "SGD-MLP":
            return DPSGDMLP(noise=False, scaler=public_scaler, random_state=s)
        eps = float(name.split("e=")[1].rstrip(")"))
        return DPSGDMLP(epsilon=eps, scaler=public_scaler, random_state=s)
    if name.startswith("DP-LR"):
        eps = float(name.split("e=")[1].rstrip(")"))
        return DPLogReg(epsilon=eps, scaler=public_scaler, random_state=s)
    raise KeyError(name)


class Imputed:
    """Mean-impute (fitted on the training sample), then delegate to the wrapped learner. Learners
    using a public scaler (DP-LR, DP-MLP) see imputed features scaled by the clean-pool scaler."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        from sklearn.impute import SimpleImputer
        self.imp_ = SimpleImputer(strategy="mean", keep_empty_features=True).fit(X)
        self.model.fit(self.imp_.transform(X), y)
        self.classes_ = self.model.classes_
        return self

    def predict(self, X):
        return self.model.predict(self.imp_.transform(X))


def fit_safe(model, X, y):
    """Fit; if a learner cannot fit (e.g. degenerate tiny sample), fall back to majority."""
    if len(np.unique(y)) < 2:              # single-class sample (rare datasets, v0.8): constant predictor
        return DummyClassifier(strategy="most_frequent").fit(np.nan_to_num(X), y), True
    try:
        return model.fit(X, y), False
    except Exception:
        return DummyClassifier(strategy="most_frequent").fit(np.nan_to_num(X), y), True


def true_label_score(model, X, y):
    """Confidence assigned to the true label (used as membership-inference score and loss)."""
    if hasattr(model, "predict_proba"):
        try:
            P = model.predict_proba(X)
            cls = list(model.classes_)
            idx = np.array([cls.index(v) if v in cls else -1 for v in y])
            out = np.where(idx >= 0, P[np.arange(len(y)), np.maximum(idx, 0)], 0.0)
            return out
        except Exception:
            pass
    f = model.decision_function(X)
    if f.ndim == 2:                                   # multi-class: softmax of decision scores
        e = np.exp(f - f.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
        return e[np.arange(len(y)), y]
    return 1.0 / (1.0 + np.exp(-np.clip(f * (2 * y - 1), -50, 50)))
