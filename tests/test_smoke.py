"""Fast correctness checks for estimators (run: python -m pytest -q tests)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.preprocessing import StandardScaler
from ddprof import data, tier2, profiles
from ddprof.algorithms import make, DPLogReg


def test_stratified_order_has_all_classes():
    y = np.r_[np.zeros(95, int), np.ones(5, int)]
    o = data.stratified_order(y, np.random.default_rng(0))
    assert set(y[o[:4]]) == {0, 1} and len(set(o)) == 100


def test_mi_plugin_zero_for_independent_and_high_for_copy():
    rng = np.random.default_rng(0)
    u = rng.integers(0, 2, 4000)
    assert tier2._mi_plugin(u, rng.integers(0, 4, 4000), 4) < 0.01
    assert abs(tier2._mi_plugin(u, 2 * u, 4) - np.log(2)) < 0.01


def test_dp_noise_shrinks_with_epsilon():
    X, y = data.load("wdbc")
    sc = StandardScaler().fit(X)
    w = lambda e: np.std([DPLogReg(epsilon=e, scaler=sc, random_state=s).fit(X[:200], y[:200]).coef_ for s in range(20)], 0).mean()
    assert w(0.5) > w(50)


def test_memorisation_detects_lookup_table():
    """A 1-NN on random labels memorises: mem close to 0.5 on average."""
    rng = np.random.default_rng(0)
    n, K = 50, 40
    ys = rng.integers(0, 2, 2 * n)
    U = rng.integers(0, 2, (K, n))
    P = np.zeros((K, 2 * n), np.int8)
    for k in range(K):
        sel = 2 * np.arange(n) + U[k]
        P[k] = rng.integers(0, 2, 2 * n); P[k, sel] = ys[sel]
    res = dict(U=U, preds=P, ys=ys, test_acc=np.full(K, 0.5))
    s, _, _ = tier2.memorisation(res)
    assert 0.35 < s["mem_mean"] < 0.65


def test_loginterp():
    ns = np.array([16, 32, 64.]); acc = np.array([0.5, 0.7, 0.9])
    assert abs(profiles._loginterp_n(ns, acc, 0.8) - np.sqrt(32 * 64)) < 1e-6


def test_all_algorithms_fit():
    X, y = data.load("wdbc"); sc = StandardScaler().fit(X)
    from ddprof import config as C
    for a in C.ALGORITHMS:
        m = make(a, 0, sc).fit(X[:40], y[:40]); assert m.predict(X[:5]).shape == (5,)


def test_condensed_nn_is_consistent_on_training_set():
    from ddprof.algorithms import CondensedNN
    X, y = data.load("wdbc")
    m = CondensedNN(random_state=0).fit(X[:150], y[:150])
    assert (m.predict(X[:150]) == y[:150]).mean() == 1.0 and len(m.support_) < 150


def test_tuned_wrapper_picks_valid_config_and_delegates():
    X, y = data.load("wdbc"); sc = StandardScaler().fit(X)
    m = make("SVM@tuned", 0, sc).fit(X[:120], y[:120])
    assert 0 <= m.best_idx_ < 4 and not hasattr(m, "predict_proba") and hasattr(m, "decision_function")
    assert make("DP-LR(e=1)@tuned", 0, sc).__class__.__name__ == "DPLogReg"   # DP-LR is never tuned


def test_lira_beats_chance_on_memoriser_and_not_on_constant():
    rng = np.random.default_rng(1)
    n, K = 60, 48
    U = rng.integers(0, 2, (K, n)); ys = rng.integers(0, 2, 2 * n)
    member = np.zeros((K, 2 * n), bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    leak = dict(U=U, scores=np.where(member, 0.95, 0.6) + rng.normal(0, 0.02, member.shape))
    flat = dict(U=U, scores=0.7 + rng.normal(0, 0.02, member.shape))
    assert tier2.lira(leak)["lira_auc"] > 0.95 and abs(tier2.lira(flat)["lira_auc"] - 0.5) < 0.05


def test_rdp_accountant_matches_tf_privacy_reference():
    from ddprof.dpsgd import rdp_eps
    q = 256 / 60000                                   # TF-Privacy MNIST tutorial: sigma 1.1, 60 epochs -> eps ~ 3.0
    assert abs(rdp_eps(q, 1.1, int(60 / q), 1e-5) - 3.0) < 0.1


def test_dpsgd_noise_calibrated_and_twin_is_noiseless():
    from ddprof.dpsgd import DPSGDMLP, rdp_eps
    X, y = data.load("wdbc"); sc = StandardScaler().fit(X)
    m = DPSGDMLP(epsilon=1.0, scaler=sc, random_state=0, epochs=5).fit(X[:200], y[:200])
    assert rdp_eps(32 / 200, m.sigma_, m.steps_, 1e-5) <= 1.0 + 1e-6
    assert DPSGDMLP(noise=False, scaler=sc, random_state=0, epochs=5).fit(X[:200], y[:200]).sigma_ == 0.0


def test_conditions_produce_expected_shapes():
    from ddprof.tier1 import _condition_data
    from ddprof import config as C
    X, y = data.load("wdbc"); rng = np.random.default_rng(0)
    Xi, Xti, _ = _condition_data("irrelevant", X[:300], y[:300], X[300:], y[300:], rng)
    assert Xi.shape[1] == X.shape[1] + max(10, X.shape[1])
    Xm, _, _ = _condition_data("missing", X[:300], y[:300], X[300:], y[300:], rng)
    assert abs(np.isnan(Xm).mean() - C.MISSING_RATE) < 0.02
    _, _, samp = _condition_data("imbalance", X[:300], y[:300], X[300:], y[300:], rng)
    idx = samp(100, rng); assert abs(np.bincount(y[idx]).min() - 10) <= 1


def test_temporal_drift_only_for_stream_datasets():
    from ddprof.tier1 import temporal_drift
    assert temporal_drift("LR", "wdbc") == []
    X, y = data.load("elec")
    assert len(y) == 45312 and X.shape[1] == 6          # chronological order preserved, target removed


def test_budget_random_search_respects_budget_roughly():
    import time
    X, y = data.load("wdbc"); sc = StandardScaler().fit(X)
    t = time.perf_counter(); m = make("LR@rs0.2", 0, sc).fit(X[:150], y[:150]); dt = time.perf_counter() - t
    assert m.n_configs_ >= 2 and dt < 2.0


def test_multiclass_paths():
    from ddprof.tier1 import flip_labels
    rng = np.random.default_rng(0); y = rng.integers(0, 5, 2000)
    z = flip_labels(y, 0.3, rng); assert abs((z != y).mean() - 0.3) < 0.04 and z.max() <= 4
    # f-CMI with 3 classes: a perfect memoriser has MI ~ log 2 per pair
    K, n = 64, 20
    U = rng.integers(0, 2, (K, n)); ys = rng.integers(0, 3, 2 * n)
    P = np.tile(((ys + 1) % 3).astype(np.int8), (K, 1))
    for k in range(K):
        sel = 2 * np.arange(n) + U[k]; P[k, sel] = ys[sel]
    res = dict(U=U, preds=P, ys=ys, train_acc=np.ones(K), test_acc=np.zeros(K))
    assert tier2.fcmi(res)["fcmi_mean"] > 0.6


def test_softmax_dpsgd_and_rerun():
    from ddprof.dpsgd import DPSGDMLP
    from ddprof.tier1 import rerun
    X, y = data.load("segmentation"); sc = StandardScaler().fit(X)
    m = DPSGDMLP(epsilon=8, scaler=sc, random_state=0, epochs=5).fit(X[:300], y[:300])
    P_ = m.predict_proba(X[:10]); assert P_.shape == (10, 7) and np.allclose(P_.sum(1), 1)
    Xb, yb = data.load("wdbc"); scb = StandardScaler().fit(Xb)
    r = rerun("LR", Xb[:300], yb[:300], Xb[300:], yb[300:], scb, n0=100)[0]
    assert r["rerun_disagree"] == 0.0


def test_multiclass_dplr_and_corrected_fcmi():
    X, y = data.load("segmentation"); sc = StandardScaler().fit(X)
    m = make("DP-LR(e=8)", 0, sc).fit(X[:400], y[:400])
    assert m.coef_.shape[0] == 7 and m.predict(X[:5]).shape == (5,)
    rng = np.random.default_rng(0); K, n = 128, 100
    U = rng.integers(0, 2, (K, n))
    res = dict(U=U, preds=rng.integers(0, 7, (K, 2 * n)).astype(np.int8), ys=rng.integers(0, 7, 2 * n),
               train_acc=np.zeros(K), test_acc=np.zeros(K))
    assert tier2.fcmi(res)["fcmi_mean"] < 0.02          # near zero for a random 7-class predictor


def test_dprf_rrlr_noisymlp_and_single_class_guard():
    from ddprof.algorithms import fit_safe
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)); y = (X[:, 0] + 0.3 * rng.normal(size=300) > 0).astype(int)
    sc = StandardScaler().fit(X)
    for name in ["DP-RF(e=8)", "RR-LR", "Noisy-MLP"]:
        m = make(name, seed=0, public_scaler=sc)
        m, _ = fit_safe(m, X, y)
        acc = (m.predict(X) == y).mean()
        assert acc > 0.6, (name, acc)
    # DP-RF predictions must change with fresh randomness (it is a randomised mechanism)
    a = fit_safe(make("DP-RF(e=1)", seed=1, public_scaler=sc), X, y)[0].predict(X)
    b = fit_safe(make("DP-RF(e=1)", seed=2, public_scaler=sc), X, y)[0].predict(X)
    assert (a != b).mean() > 0
    # single-class training sample -> constant predictor, no crash
    m, fallback = fit_safe(make("LR", seed=0), X[:20], np.zeros(20, int))
    assert fallback and set(m.predict(X)) == {0}


def test_ecmi_matches_fcmi_on_binary_and_noise_dial():
    rng = np.random.default_rng(1)
    K, n = 64, 50
    U = rng.integers(0, 2, (K, n)); ys = rng.integers(0, 2, 2 * n)
    member = np.zeros((K, 2 * n), bool)
    for k in range(K):
        member[k, 2 * np.arange(n) + U[k]] = True
    corr = rng.random((K, 2 * n)) < np.where(member, 0.95, 0.75)
    P_ = np.where(corr, ys[None, :], 1 - ys[None, :])
    r = tier2.fcmi(dict(U=U, preds=P_, ys=ys, train_acc=np.ones(K), test_acc=np.zeros(K)))
    assert abs(r["fcmi_mean"] - r["ecmi_mean"]) < 1e-9 and r["ecmi_mean"] > 0.01
    X = rng.normal(size=(200, 5)); y = (X[:, 0] > 0).astype(int)
    sc = StandardScaler().fit(X)
    nsr = [make(f"Noisy-MLP(s={s})", seed=0, public_scaler=sc).fit(X, y).noise_to_signal_ for s in (0, 4, 64)]
    assert nsr[0] == 0 and nsr[0] < nsr[1] < nsr[2]


def test_shift_streams_and_nsr_analogues():
    X, y = data.load("phoneme~pc1")
    X0, _ = data.load("phoneme")
    assert X.shape == X0.shape and abs(y[:500].mean() - y[-500:].mean()) > 0.2      # ordered => shift
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(200, 4)); ys = (Xs[:, 0] > 0).astype(int); sc = StandardScaler().fit(Xs)
    a = make("DP-LR(e=0.5)", seed=0, public_scaler=sc).fit(Xs, ys).noise_to_signal_
    b = make("DP-LR(e=8)", seed=0, public_scaler=sc).fit(Xs, ys).noise_to_signal_
    assert a > b > 0
    assert abs(make("RR-LR", seed=0).fit(Xs, ys).flip_prob_ - 1 / (1 + np.e)) < 1e-12


def test_singleton_psi_and_predicted_inflation():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from lower_bound_check import psi
    assert abs(psi(1.0, 2) - 0.5 * np.log(2)) < 1e-12 and abs(psi(1.0, 5) - 0.8 * np.log(2)) < 1e-12
    assert psi(0.5, 2) < 1e-12 and psi(0.6, 2) < psi(0.8, 2)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(256, 4)); y = (X[:, 0] > 0).astype(int); sc = StandardScaler().fit(X)
    lo = make("DP-LR(e=8)", seed=0, public_scaler=sc).fit(X, y).pred_inflation_
    hi = make("DP-LR(e=0.5)", seed=0, public_scaler=sc).fit(X, y).pred_inflation_
    assert 1 <= lo < hi
    assert abs(make("RR-LR", seed=0).fit(X, y).pred_inflation_ - 1 / (1 - 2 / (1 + np.e)) ** 2) < 1e-9


def test_unlearning_cost(tmp_path, monkeypatch):
    from ddprof import tier1, config as C
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 4)); y = (X[:, 0] > 0).astype(int); sc = StandardScaler().fit(X)
    n = 40
    pairs = np.arange(2 * n).reshape(n, 2); U = rng.integers(0, 2, (4, n)); mem = rng.random(2 * n)
    monkeypatch.setattr(C, "RAW", tmp_path)
    np.savez(tmp_path / "ss_toy_LR.npz", pairs=pairs, U=U, mem=mem)
    rows = tier1.unlearning("LR", X, y, X[200:], y[200:], sc, "toy")
    assert len(rows) == tier1.UNL_RANDOM + tier1.UNL_MEM
    assert all(0 <= r["disagree"] <= 1 for r in rows) and {r["kind"] for r in rows} == {"random", "memorised"}
    assert tier1.unlearning("LR", X, y, X, y, sc, "missing") == []


def test_neural_dials():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5)); y = (X[:, 0] + X[:, 1] > 0).astype(int); sc = StandardScaler().fit(X)
    m0 = make("MLP-p0", seed=0, public_scaler=sc).fit(X, y)
    m5 = make("MLP-p0.5", seed=0, public_scaler=sc).fit(X, y)
    assert m0.noise_to_signal_ == 0 and m5.noise_to_signal_ > 0
    a = make("MLP-h8", seed=0, public_scaler=sc).fit(X, y); b = make("MLP-h8-wd", seed=0, public_scaler=sc).fit(X, y)
    assert np.linalg.norm(b.W1_) < np.linalg.norm(a.W1_)
    assert (a.predict(X) == y).mean() > 0.8


def test_regression_module():
    from ddprof import regression as RG
    from ddprof.algorithms import PublicScaler
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 5)); y = X[:, 0] + 0.5 * X[:, 1] + 0.1 * rng.normal(size=600)
    Xp, yp, Xt, yt = X[:400], (y[:400] - y[:400].mean()) / y[:400].std(), X[400:], (y[400:] - y[:400].mean()) / y[:400].std()
    sc = PublicScaler().fit(Xp)
    for a in ["Ridge", "CART", "DP-SSP(e=8)", "DP-RF(e=8)", "LapLabel-Ridge", "SGD-MLP", "MLP-p0.5"]:
        m, _, failed = RG.fit(a, Xp[:200], yp[:200], 0, sc)
        assert not failed and np.isfinite(RG.pred(m, Xt)).all()
    assert RG.r2(yt, RG.pred(RG.fit("Ridge", Xp, yp, 0, sc)[0], Xt)) > 0.9
    res = RG.run_supersample("Ridge", Xp, yp, Xt, yt, sc, n=50, K=8)
    s, infl, mem = RG.summarise(res)
    assert 0 <= s["fcmi_mean"] <= np.log(2) + 1e-9 and len(mem) == 100
    st = RG.stability("Ridge", Xp, yp, Xt, yt, sc, n0=50, probes=2)
    assert all(r["flip"] >= 0 for r in st)


def test_real_streams_loaders():
    from ddprof import real_streams as RS
    for k in RS.available():
        X, y = RS.load(k)
        assert len(X) == len(y) > 1000 and np.isfinite(X).all() and np.isfinite(y).all()
