"""Recompute the intermediates needed for the slide figures.

Replays analyze.main() exactly (same seed, same order of random draws), so the
numbers match results.json. Run from DSC291/code:  python slide_figs/compute.py
"""
import os, sys, time
import numpy as np
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze as A

ROOT = os.path.dirname(os.path.dirname(HERE))
CACHE = os.path.join(HERE, "cache")
os.makedirs(CACHE, exist_ok=True)
t0 = time.time()

rng = np.random.default_rng(A.SEED)
pred = np.load(os.path.join(ROOT, "final_project_predictions.npy")).astype(float)
with np.load(os.path.join(ROOT, "Final_Project", "final_cohort_indices.npz")) as z:
    idx = {k: z[k] for k in ["A", "B", "C", "Target"]}
S = {k: pred[0, i] for k, i in idx.items()}
E = {k: pred[1, i] for k, i in idx.items()}

# calibration (as in analyze.main)
pooled = np.concatenate([E["A"], E["B"], E["C"]])
cal = []
for e0 in A.CAL_LINES:
    r = A.fit_peak(pooled, e0)
    if r is None:
        continue
    n_, mu_, sig_ = r["p"][:3]
    dn, dmu, dsig = r["err"][:3]
    if n_ > 5 * dn and 1.0 < sig_ < 29 and abs(mu_ - e0) < 24 and dmu < 3 and r["chi2"] / r["ndf"] < 6:
        cal.append((e0, mu_, max(dmu, 0.1), sig_, max(dsig, 0.1)))
cal = np.array(cal)
pos = np.polyfit(cal[:, 0], cal[:, 1], 1, w=1 / cal[:, 2])
wid = np.polyfit(cal[:, 0], cal[:, 3] ** 2, 1, w=1 / (2 * cal[:, 3] * cal[:, 4]))
mu_s = float(np.polyval(pos, A.Q_BB))
sig_s = float(np.sqrt(max(np.polyval(wid, A.Q_BB), 1.0)))

# threshold from the 1592 keV peak in A
thr_grid = np.unique(np.quantile(S["A"], np.linspace(0.01, 0.97, 97)))
tpr = np.array([A.peak_efficiency(S["A"], E["A"], A.DEP, t)[0] for t in thr_grid])
ok = np.where(tpr >= A.TARGET_TPR)[0]
thr = float(thr_grid[ok[-1] if len(ok) else 0])
eff_s, eff_err = A.peak_efficiency(S["A"], E["A"], A.DEP, thr)
passed = {k: S[k] > thr for k in idx}

edges = np.arange(A.FIT_LO, A.FIT_HI + A.BIN / 2, A.BIN)
T = np.array([np.histogram(E[k][passed[k]], edges)[0] / len(E[k]) for k in "ABC"])
sh = np.diff(norm.cdf(edges, mu_s, sig_s))
n = np.histogram(E["Target"][passed["Target"]], edges)[0]
m = A.Model(T, sh, eff_s, eff_err)
aux = (A.PRIOR_A[0], A.PRIOR_B[0], eff_s)
best, f0 = m.fit(n, aux)
mu = np.maximum(m.expected(best), 1e-12)
J = np.stack([m.T[0], m.T[1], m.T[2], best[4] * m.s, best[3] * m.s])
F = (J / mu) @ J.T + np.diag([1 / A.PRIOR_A[1] ** 2, 1 / A.PRIOR_B[1] ** 2, 0, 0, 1 / m.des ** 2])
cov = np.linalg.pinv(F)

# replay goodness-of-fit draws (300 Poisson arrays on 20 keV groups)
group = lambda v: np.add.reduceat(v, np.arange(0, len(v), 4))
gT = np.array([group(t) for t in m.T])
mk = group(mu)[gT.sum(0) > 0]
for _ in range(300):
    rng.poisson(mk)

ul = m.upper_limit(n, aux)
q0 = 2 * (m.fit(n, aux, fixed_s=0.0)[1] - f0)
grid = np.linspace(0, 16, 97)
prof = np.array([2 * (m.fit(n, aux, fixed_s=s)[1] - f0) for s in grid])

# background-only toys: replay the draws, limits are computed later in chunks
bkg, _ = m.fit(n, aux, fixed_s=0.0)
bkg[4] = eff_s
mu_b = m.expected(bkg)
toy_n, toy_aux = [], []
for _ in range(1000):
    toy_n.append(rng.poisson(mu_b))
    toy_aux.append((rng.normal(bkg[0], A.PRIOR_A[1]), rng.normal(bkg[1], A.PRIOR_B[1]), rng.normal(bkg[4], m.des)))

chain = m.mcmc(n, aux, best, cov, rng)
acc = float(np.mean(np.any(np.diff(chain, axis=0) != 0, axis=1)))

inj = []
for s in [0, 10, 25, 50, 100]:
    truth = bkg.copy()
    truth[3] = s
    r = m.toys(truth, 200, rng)
    inj.append((s, r.mean(), r.std()))

np.savez(os.path.join(CACHE, "state.npz"), T=T, sh=sh, n=n, eff_s=eff_s, eff_err=eff_err, best=best,
         ul=ul, q0=q0, grid=grid, prof=prof, toy_n=np.array(toy_n), toy_aux=np.array(toy_aux),
         chain=chain, acc=acc, inj=np.array(inj))
print(dict(best_s=best[3], ul=ul, Z=np.sqrt(q0), bayes_ul=np.quantile(chain[:, 3], 0.9),
           bayes_med=np.median(chain[:, 3]), acc=acc, inj=[round(x[1], 4) for x in inj],
           secs=round(time.time() - t0, 1)))
