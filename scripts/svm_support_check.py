"""Check of a remark on SVMs and unlearning: which training examples of a soft-margin RBF-SVM are memorised, and
what does deleting them do? For the training set S of every dataset (the first selection of the SVM's tier-2
supersample, as in the unlearning experiment), each example is classed as a non-support vector, a margin support
vector (0 < alpha < C), a bounded support vector that is correctly classified, or a misclassified (bounded) support
vector. We report memorisation scores per class, the classes of the 10 most memorised examples, and, for up to 10
examples per class, the effect of exact deletion: test-prediction disagreement and whether the example's own
prediction changes. Output: results/svm_support_check.csv and _summary.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from ddprof import config as C, data
from ddprof.algorithms import PublicScaler
from ddprof.tier1 import _fit


def svc_of(m):
    return m.named_steps["svc"] if hasattr(m, "named_steps") else m


rows = []
for path in sorted(C.RAW.glob("ss_*_SVM.npz")):
    ds = path.name[3:-8]
    d = np.load(path); pairs, U, mem = d["pairs"], d["U"], d["mem"]
    X, y = data.load(ds); Xp, yp, Xt, yt = data.split(X, y); sc = PublicScaler().fit(Xp)
    n = pairs.shape[0]; pos = 2 * np.arange(n) + U[0]; S = pairs.ravel()[pos]; ms = mem[pos]
    m0, _, _ = _fit("SVM", Xp[S], yp[S], 0, sc); svc = svc_of(m0)
    alpha = np.zeros(n); alpha[svc.support_] = np.abs(svc.dual_coef_).max(axis=0)
    correct = m0.predict(Xp[S]) == yp[S]; Cc = svc.C
    cls = np.where(alpha == 0, "non-SV", np.where(~correct, "misclassified SV",
                   np.where(alpha < Cc * (1 - 1e-6), "margin SV", "bounded correct SV")))
    top = set(np.argsort(-ms)[:10])
    p0 = m0.predict(Xt); rng = np.random.default_rng(0)
    for c in ["non-SV", "margin SV", "bounded correct SV", "misclassified SV"]:
        idx = np.flatnonzero(cls == c)
        for j in idx:
            r = dict(dataset=ds, cls=c, mem=float(ms[j]), top10=j in top)
            rows.append(r)
        for j in rng.permutation(idx)[:10]:
            keep = np.delete(np.arange(n), j)
            m1, _, _ = _fit("SVM", Xp[S[keep]], yp[S[keep]], 0, sc)
            xj = Xp[S[j]][None, :]
            rows.append(dict(dataset=ds, cls=c, mem=float(ms[j]), deleted=True,
                             disagree=float((p0 != m1.predict(Xt)).mean()),
                             self_change=bool(m0.predict(xj)[0] != m1.predict(xj)[0])))
    print(ds, dict(pd.Series(cls).value_counts()), flush=True)
D = pd.DataFrame(rows); D.to_csv(C.RESULTS / "svm_support_check.csv", index=False)
A = D[D.deleted.isna()] if "deleted" in D else D; B = D[D.deleted == True]
summ = A.groupby("cls").agg(share=("mem", lambda s: len(s) / len(A)), mem_median=("mem", "median"), mem_mean=("mem", "mean"),
                           top10_share=("top10", lambda s: s.sum() / A.top10.sum()))
summ = summ.join(B.groupby("cls").agg(unl=("disagree", "mean"), self_change=("self_change", "mean"), n_del=("disagree", "size")))
summ.to_csv(C.RESULTS / "svm_support_check_summary.csv"); print(summ.round(4).to_string())

# macros for the paper (footnote in the unlearning section)
k = {"non-SV": "Non", "margin SV": "Margin", "bounded correct SV": "Bounded", "misclassified SV": "Mis"}
with open(C.TABLES / "macros_svm.tex", "w") as f:
    f.write("\\newcommand{\\RSvmNDatasets}{%d}\n" % D.dataset.nunique())
    for c, r in summ.iterrows():
        f.write(f"\\newcommand{{\\RSvm{k[c]}Mem}}{{{r.mem_mean:.2f}}}\n")
        f.write(f"\\newcommand{{\\RSvm{k[c]}Top}}{{{100 * r.top10_share:.0f}}}\n")
        f.write(f"\\newcommand{{\\RSvm{k[c]}Unl}}{{{100 * r.unl:.2f}}}\n")
        f.write(f"\\newcommand{{\\RSvm{k[c]}Self}}{{{100 * r.self_change:.0f}}}\n")
        f.write(f"\\newcommand{{\\RSvm{k[c]}Share}}{{{100 * r.share:.0f}}}\n")
