"""DSC291 final: MJD data release NLDBD analysis.

Usage: python analyze.py final_project_predictions.npy final_cohort_indices.npz [outdir]
Frequentist binned profile likelihood, with a Bayesian cross-check.
90% CL upper limit follows the lecture convention: chi2_min + 2.71 (2*dNLL = 2.71).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, curve_fit, minimize
from scipy.stats import norm

SEED = 291
Q_BB = 2039.0
DEP, SEP = 1592.5, 2103.5
CAL_LINES = [238.6, 583.2, 727.3, 860.6, 911.2, 969.0, 1460.8, 1592.5, 1764.5, 2103.5, 2614.5]
TARGET_TPR = 0.90                 # threshold is fixed on sample A only
FIT_LO, FIT_HI, BIN = 100.0, 2800.0, 5.0     # bin ~2 sigma of the resolution at 2039 keV
WIDE = 10.0
PRIOR_A, PRIOR_B = (1350.0, 100.0), (770.0, 270.0)
Z90 = norm.ppf(0.95)              # 90% CL limit as in the lecture: chi2_min + 2.71, sqrt(2.71) = 1.645
                                  # (was norm.ppf(0.90), i.e. 2*dNLL = 1.64, a one-sided 90% limit)
NAMES = ["A", "B", "C", "NLDBD"]


# ---------- peak fitting ----------
def peak_model(x, n, mu, sig, b0, b1, bw):
    return n * bw * norm.pdf(x, mu, sig) + b0 + b1 * (x - mu)


def fit_peak(e, e0, half=45.0, bw=2.0, mu=None, sig=None):
    """Gaussian + linear background. If mu/sig are given they are held fixed."""
    edges = np.arange(e0 - half, e0 + half + bw, bw)
    y = np.histogram(e, edges)[0].astype(float)
    x = 0.5 * (edges[1:] + edges[:-1])
    if y.sum() < 30:
        return None
    err = np.sqrt(np.maximum(y, 1))
    try:
        if mu is None:
            p0 = [max(y.sum() - np.median(y) * len(y), 20), x[np.argmax(np.convolve(y, np.ones(5), "same"))], 6, np.median(y), 0]
            lo = [0, e0 - 25, 0.8, 0, -np.inf]
            hi = [1e6, e0 + 25, 30, np.inf, np.inf]
            p0 = np.clip(p0, lo, hi)
            p, c = curve_fit(lambda x, *q: peak_model(x, *q, bw), x, y, p0=p0, sigma=err,
                             absolute_sigma=True, bounds=(lo, hi), maxfev=20000)
        else:
            f = lambda x, n, b0, b1: peak_model(x, n, mu, sig, b0, b1, bw)
            p, c = curve_fit(f, x, y, p0=[y.sum() / 2, np.median(y), 0], sigma=err,
                             absolute_sigma=True, bounds=([0, 0, -np.inf], [1e6, np.inf, np.inf]))
    except (RuntimeError, ValueError):
        return None
    return dict(p=p, err=np.sqrt(np.diag(c)), x=x, y=y, bw=bw,
                chi2=float(np.sum(((y - peak_model(x, *(p if mu is None else [p[0], mu, sig, p[1], p[2]]), bw)) / err) ** 2)),
                ndf=len(y) - len(p))


def peak_efficiency(score, energy, e0, thr):
    """Fraction of net peak counts surviving score > thr (sidebands subtracted by fit)."""
    base = fit_peak(energy, e0)
    mu, sig = base["p"][1], base["p"][2]
    before = fit_peak(energy, e0, mu=mu, sig=sig)
    after = fit_peak(energy[score > thr], e0, mu=mu, sig=sig)
    n0, n1 = before["p"][0], 0.0 if after is None else after["p"][0]
    s1 = 1.0 if after is None else after["err"][0]
    eff = min(max(n1 / n0, 0.0), 1.0)
    # pass/fail are independent subsets: propagate their errors separately
    sf = np.sqrt(max(before["err"][0] ** 2 - s1 ** 2, 1.0))
    nf = max(n0 - n1, 0.0)
    err = np.hypot(nf * s1, n1 * sf) / n0 ** 2
    return eff, float(err)


# ---------- likelihood ----------
class Model:
    def __init__(self, templates, sig_shape, eff_s, eff_s_err):
        """templates[k, i]: probability that a pre-cut event of cohort k passes and lands in bin i."""
        self.T = templates
        self.s = sig_shape
        self.es, self.des = eff_s, max(eff_s_err, 1e-3)

    def expected(self, v):
        a, b, c, s, es = v
        return a * self.T[0] + b * self.T[1] + c * self.T[2] + s * es * self.s

    def nll(self, v, n, aux):
        mu = np.maximum(self.expected(v), 1e-12)
        return (np.sum(mu - n * np.log(mu))
                + 0.5 * ((v[0] - aux[0]) / PRIOR_A[1]) ** 2
                + 0.5 * ((v[1] - aux[1]) / PRIOR_B[1]) ** 2
                + 0.5 * ((v[4] - aux[2]) / self.des) ** 2)

    def grad(self, v, n, aux):
        mu = np.maximum(self.expected(v), 1e-12)
        J = np.stack([self.T[0], self.T[1], self.T[2], v[4] * self.s, v[3] * self.s])
        g = J @ (1 - n / mu)
        g[0] += (v[0] - aux[0]) / PRIOR_A[1] ** 2
        g[1] += (v[1] - aux[1]) / PRIOR_B[1] ** 2
        g[4] += (v[4] - aux[2]) / self.des ** 2
        return g

    def fit(self, n, aux, fixed_s=None):
        bounds = [(0, None)] * 4 + [(0.01, 1.0)]
        x0 = [aux[0], aux[1], max(n.sum(), 100) * 0.5, 5.0, aux[2]]
        if fixed_s is not None:
            bounds[3], x0[3] = (fixed_s, fixed_s), fixed_s
        r = minimize(self.nll, x0, args=(n, aux), jac=self.grad, bounds=bounds,
                     method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 2000})
        return r.x, r.fun

    def upper_limit(self, n, aux):
        best, f0 = self.fit(n, aux)
        s_hat = best[3]
        g = lambda s: np.sqrt(max(2 * (self.fit(n, aux, fixed_s=s)[1] - f0), 0)) - Z90
        hi = s_hat + 10
        while g(hi) < 0:
            hi = 2 * hi + 10
        return brentq(g, s_hat, hi, xtol=1e-3)

    def toys(self, truth, ntoys, rng, limit=False):
        mu = self.expected(truth)
        out = []
        for _ in range(ntoys):
            n = rng.poisson(mu)
            aux = (rng.normal(truth[0], PRIOR_A[1]), rng.normal(truth[1], PRIOR_B[1]),
                   rng.normal(truth[4], self.des))
            out.append(self.upper_limit(n, aux) if limit else self.fit(n, aux)[0][3])
        return np.array(out)

    def mcmc(self, n, aux, start, cov, rng, nstep=120000, burn=20000):
        """Metropolis, flat priors on C and NLDBD (>=0), Gaussian priors on A, B, efficiency."""
        L = np.linalg.cholesky(cov * 2.4 ** 2 / 5 + np.eye(5) * 1e-8)
        x, f = start.copy(), self.nll(start, n, aux)
        chain = np.empty((nstep, 5))
        for i in range(nstep):
            y = x + L @ rng.standard_normal(5)
            if (y[:4] >= 0).all() and 0 < y[4] <= 1:
                fy = self.nll(y, n, aux)
                if np.log(rng.random()) < f - fy:
                    x, f = y, fy
            chain[i] = x
        return chain[burn:]


class PassFail(Model):
    def __init__(self, Tp, Tf, sig_shape, eff_s, eff_s_err):
        super().__init__(Tp, sig_shape, eff_s, eff_s_err)
        self.Tf = Tf

    def expected(self, v):
        fail = v[0] * self.Tf[0] + v[1] * self.Tf[1] + v[2] * self.Tf[2] + v[3] * (1 - v[4]) * self.s
        return np.r_[super().expected(v), fail]

    def grad(self, v, n, aux):
        w = 1 - n / np.maximum(self.expected(v), 1e-12)
        wp, wf = w[:len(self.s)], w[len(self.s):]
        g = np.array([self.T[i] @ wp + self.Tf[i] @ wf for i in range(3)]
                     + [v[4] * (self.s @ wp) + (1 - v[4]) * (self.s @ wf), v[3] * (self.s @ (wp - wf))])
        g[0] += (v[0] - aux[0]) / PRIOR_A[1] ** 2
        g[1] += (v[1] - aux[1]) / PRIOR_B[1] ** 2
        g[4] += (v[4] - aux[2]) / self.des ** 2
        return g


def main(pred_path, idx_path, out="results"):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pred = np.load(pred_path).astype(float)
    assert pred.shape == (2, 35000) and np.isfinite(pred).all(), "need finite (2, 35000) array"
    with np.load(idx_path) as z:
        idx = {k: z[k] for k in ["A", "B", "C", "Target"]}
    S = {k: pred[0, i] for k, i in idx.items()}
    E = {k: pred[1, i] for k, i in idx.items()}
    res = {"n_events": {k: int(len(i)) for k, i in idx.items()}}

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out, name), dpi=160)
        plt.close(fig)

    def spectra(sel, title, name):
        fig, ax = plt.subplots(2, 2, figsize=(12, 7))
        for a, k in zip(ax.flat, idx):
            a.hist(E[k][sel[k]], np.arange(0, 3005, 5), histtype="step")
            a.set(title=f"{k} ({title})", xlabel="Reconstructed energy [keV]", ylabel="Counts / 5 keV", yscale="log")
        save(fig, name)

    spectra({k: slice(None) for k in idx}, "before cut", "01_spectra_precut.png")

    # --- calibration of peak position and width (A, B, C pooled; Target not used) ---
    pooled = np.concatenate([E["A"], E["B"], E["C"]])
    cal = []
    for e0 in CAL_LINES:
        r = fit_peak(pooled, e0)
        if r is None:
            continue
        n, mu, sig = r["p"][:3]
        dn, dmu, dsig = r["err"][:3]
        if n > 5 * dn and 1.0 < sig < 29 and abs(mu - e0) < 24 and dmu < 3 and r["chi2"] / r["ndf"] < 6:
            cal.append((e0, mu, max(dmu, 0.1), sig, max(dsig, 0.1)))
    assert len(cal) >= 3, f"only {len(cal)} usable calibration peaks; check the energy row"
    cal = np.array(cal)
    pos = np.polyfit(cal[:, 0], cal[:, 1], 1, w=1 / cal[:, 2])
    var_err = 2 * cal[:, 3] * cal[:, 4]
    wid = np.polyfit(cal[:, 0], cal[:, 3] ** 2, 1, w=1 / var_err)
    mu_s = float(np.polyval(pos, Q_BB))
    sig_s = float(np.sqrt(max(np.polyval(wid, Q_BB), 1.0)))
    res["calibration_peaks"] = [dict(true=c[0], mu=c[1], mu_err=c[2], sigma=c[3], sigma_err=c[4]) for c in cal.tolist()]
    res["signal_pdf"] = dict(mu=mu_s, sigma=sig_s)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    grid = np.linspace(200, 2700, 200)
    ax[0].errorbar(cal[:, 0], cal[:, 1] - cal[:, 0], cal[:, 2], fmt="o")
    ax[0].plot(grid, np.polyval(pos, grid) - grid)
    ax[0].set(xlabel="True line energy [keV]", ylabel="Reco - true [keV]")
    ax[1].errorbar(cal[:, 0], cal[:, 3], cal[:, 4], fmt="o")
    ax[1].plot(grid, np.sqrt(np.maximum(np.polyval(wid, grid), 0)))
    ax[1].set(xlabel="True line energy [keV]", ylabel="sigma [keV]")
    save(fig, "02_calibration.png")

    # --- threshold from DEP in A, FPR from SEP in B ---
    thr_grid = np.unique(np.quantile(S["A"], np.linspace(0.01, 0.97, 97)))
    tpr = np.array([peak_efficiency(S["A"], E["A"], DEP, t)[0] for t in thr_grid])
    fpr = np.array([peak_efficiency(S["B"], E["B"], SEP, t)[0] for t in thr_grid])
    ok = np.where(tpr >= TARGET_TPR)[0]
    j = ok[-1] if len(ok) else 0
    thr = float(thr_grid[j])
    eff_s, eff_err = peak_efficiency(S["A"], E["A"], DEP, thr)
    f, f_err = peak_efficiency(S["B"], E["B"], SEP, thr)
    res.update(threshold=thr, TPR=eff_s, TPR_err=eff_err, FPR=f, FPR_err=f_err)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(fpr, tpr)
    ax[0].plot(f, eff_s, "o")
    ax[0].set(xlabel="FPR (2103 keV, B)", ylabel="TPR (1592 keV, A)")
    for a, k, e0 in [(ax[1], "A", DEP), (ax[2], "B", SEP)]:
        h = np.arange(e0 - 45, e0 + 47, 2)
        a.hist(E[k], h, histtype="step", label="before")
        a.hist(E[k][S[k] > thr], h, histtype="step", label="after")
        a.set(title=f"{e0} keV in {k}", xlabel="keV")
        a.legend()
    save(fig, "03_cut.png")
    passed = {k: S[k] > thr for k in idx}
    spectra(passed, "after cut", "04_spectra_postcut.png")
    res["n_pass"] = {k: int(v.sum()) for k, v in passed.items()}

    # --- templates and fit ---
    def build(bw, lo=FIT_LO, hi=FIT_HI):
        edges = np.arange(lo, hi + bw / 2, bw)
        T = np.array([np.histogram(E[k][passed[k]], edges)[0] / len(E[k]) for k in "ABC"])
        sh = np.diff(norm.cdf(edges, mu_s, sig_s))
        n = np.histogram(E["Target"][passed["Target"]], edges)[0]
        return edges, Model(T, sh, eff_s, eff_err), n

    edges, m, n = build(BIN)
    aux = (PRIOR_A[0], PRIOR_B[0], eff_s)
    best, f0 = m.fit(n, aux)
    mu = np.maximum(m.expected(best), 1e-12)

    # covariance from the expected Fisher information
    J = np.stack([m.T[0], m.T[1], m.T[2], best[4] * m.s, best[3] * m.s])
    F = (J / mu) @ J.T + np.diag([1 / PRIOR_A[1] ** 2, 1 / PRIOR_B[1] ** 2, 0, 0, 1 / m.des ** 2])
    cov = np.linalg.pinv(F)
    err = np.sqrt(np.diag(cov))
    res["fit"] = {k: dict(value=float(best[i]), err=float(err[i])) for i, k in enumerate(NAMES)}
    res["pass_fraction"] = {k: float(passed[k].mean()) for k in "ABC"}
    # goodness of fit on 20 keV bins: 5 keV template bins are too sparse for a deviance test
    group = lambda v: np.add.reduceat(v, np.arange(0, len(v), 4))
    gmu, gn, gT = group(mu), group(n), np.array([group(t) for t in m.T])
    ok = gT.sum(0) > 0
    res["data_in_empty_template_bins"] = int(gn[~ok].sum())
    mk, nk = gmu[ok], gn[ok]
    dev = 2 * np.sum(mk - nk + nk * np.log(np.where(nk > 0, nk / mk, 1)))
    gof = []
    for _ in range(300):
        t = rng.poisson(mk)
        gof.append(2 * np.sum(mk - t + t * np.log(np.where(t > 0, t / mk, 1))))
    res["goodness_of_fit"] = dict(deviance=float(dev), nbins=int(ok.sum()), p_value_approx=float(np.mean(np.array(gof) >= dev)))

    ul = m.upper_limit(n, aux)
    res["upper_limit_90CL"] = float(ul)

    res["significance_sigma"] = float(np.sqrt(max(2 * (m.fit(n, aux, fixed_s=0.0)[1] - f0), 0)))

    # cross-check: fit the passing AND failing Target histograms together (all Target events)
    Tf = np.array([np.histogram(E[k][~passed[k]], edges)[0] / len(E[k]) for k in "ABC"])
    nj = np.r_[n, np.histogram(E["Target"][~passed["Target"]], edges)[0]]
    jm = PassFail(m.T, Tf, m.s, eff_s, eff_err)
    jb, _ = jm.fit(nj, aux)
    jmu = np.maximum(jm.expected(jb), 1e-12)
    JJ = np.stack([np.r_[m.T[i], Tf[i]] for i in range(3)]
                  + [np.r_[jb[4] * m.s, (1 - jb[4]) * m.s], np.r_[jb[3] * m.s, -jb[3] * m.s]])
    FJ = (JJ / jmu) @ JJ.T + np.diag([1 / PRIOR_A[1] ** 2, 1 / PRIOR_B[1] ** 2, 0, 0, 1 / m.des ** 2])
    je = np.sqrt(np.diag(np.linalg.pinv(FJ)))
    res["pass_fail_crosscheck"] = dict(
        fit={k: dict(value=float(jb[i]), err=float(je[i])) for i, k in enumerate(NAMES)},
        total=float(jb[:4].sum()), upper_limit_90CL=float(jm.upper_limit(nj, aux)))

    # sensitivity: median 90% upper limit over background-only toys
    bkg, _ = m.fit(n, aux, fixed_s=0.0)
    bkg[4] = eff_s
    lim = m.toys(bkg, 1000, rng, limit=True)
    q = np.percentile(lim, [16, 50, 84])
    res["sensitivity"] = dict(median=float(q[1]), band68=[float(q[0]), float(q[2])])

    # Bayesian cross-check
    chain = m.mcmc(n, aux, best, cov, rng)
    res["bayesian"] = dict(median={k: float(np.median(chain[:, i])) for i, k in enumerate(NAMES)},
                           upper_limit_90CI=float(np.quantile(chain[:, 3], 0.9)))

    # injection test
    inj = []
    for s in [0, 10, 25, 50, 100]:
        truth = bkg.copy()
        truth[3] = s
        r = m.toys(truth, 200, rng)
        inj.append((s, r.mean(), r.std()))
    res["injection"] = [dict(injected=s, mean_fit=float(a), std=float(b)) for s, a, b in inj]

    # coverage: how often the 90% limit really contains the true signal
    # (the 2.71 rule is the upper end of a two-sided 90% interval, so a one-sided limit covers ~0.95)
    cov_test = {}
    for s_true in [3, 10, max(1, round(float(best[3])))]:
        truth = bkg.copy()
        truth[3] = s_true
        cov_test[str(s_true)] = float(np.mean(m.toys(truth, 500, rng, limit=True) >= s_true))
    res["coverage"] = cov_test

    # robustness: binning, fit range, template statistics
    rob = {}
    for label, kw in {"bin1": dict(bw=1.0), "bin2": dict(bw=2.0), "bin10": dict(bw=WIDE), "bin20": dict(bw=20.0),
                      "range1500-2600": dict(bw=BIN, lo=1500.0, hi=2600.0),
                      "range1900-2200": dict(bw=BIN, lo=1900.0, hi=2200.0)}.items():
        _, mm, nn = build(**kw)
        rob[label] = dict(NLDBD=float(mm.fit(nn, aux)[0][3]), UL=float(mm.upper_limit(nn, aux)))
    boot = []
    for _ in range(200):
        T = np.array([rng.multinomial(len(E[k]), np.r_[m.T[i], max(1 - m.T[i].sum(), 0)])[:-1] / len(E[k])
                      for i, k in enumerate("ABC")])
        boot.append(Model(T, m.s, eff_s, eff_err).fit(n, aux)[0][3])
    rob["template_bootstrap_std"] = float(np.std(boot))
    scan = {}
    for target in [0.75, 0.80, 0.85, 0.95]:
        w = np.where(tpr >= target)[0]
        if not len(w):
            continue
        t = float(thr_grid[w[-1]])
        es, de = peak_efficiency(S["A"], E["A"], DEP, t)
        T = np.array([np.histogram(E[k][S[k] > t], edges)[0] / len(E[k]) for k in "ABC"])
        mm = Model(T, m.s, es, de)
        nn = np.histogram(E["Target"][S["Target"] > t], edges)[0]
        scan[str(target)] = dict(threshold=t, TPR=es, NLDBD=float(mm.fit(nn, (aux[0], aux[1], es))[0][3]),
                                 UL=float(mm.upper_limit(nn, (aux[0], aux[1], es))))
    rob["threshold_scan"] = scan
    res["robustness"] = rob

    x = 0.5 * (edges[1:] + edges[:-1])
    parts = [best[0] * m.T[0], best[1] * m.T[1], best[2] * m.T[2], best[3] * best[4] * m.s]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8))
    for a, xl in zip(ax, [(FIT_LO, FIT_HI), (1950, 2150)]):
        a.errorbar(x, n, np.sqrt(n), fmt="k.", label="Target")
        a.step(x, mu, where="mid", label="total fit")
        for p, k in zip(parts, NAMES):
            a.step(x, p, where="mid", lw=0.8, label=k)
        a.set(xlim=xl, xlabel="Reconstructed energy [keV]", ylabel=f"Counts / {BIN:g} keV")
        a.legend(ncol=3)
    ax[0].set_yscale("log")
    ax[0].set_ylim(0.1, 2 * n.max())
    ax[1].set_ylim(0, n[(x > 1950) & (x < 2150)].max() + 4)
    save(fig, "05_fit.png")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(lim, 40)
    ax[0].axvline(q[1], color="k", label="median (sensitivity)")
    ax[0].axvline(ul, color="r", label="observed")
    ax[0].set(xlabel="90% CL upper limit [events]", ylabel="Toys")
    ax[0].legend()
    i = np.array(inj)
    ax[1].errorbar(i[:, 0], i[:, 1], i[:, 2], fmt="o")
    ax[1].plot([0, 100], [0, 100], "k--")
    ax[1].set(xlabel="Injected signal", ylabel="Fitted signal")
    save(fig, "06_sensitivity_injection.png")

    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
