"""Blinded re-analysis.

The Target events in the blind box 2014-2064 keV (Q_bb +/- 25 keV, about 11 sigma) are hidden
while the analysis choices are made. Choices are made only from A, B, C, the Target sidebands and
background-only pseudo-experiments:

  * score threshold: keep 75, 80, 85, 90 or 95% of the 1592 keV DEP in A (uses A only)
  * bin width: 1, 2, 5, 10 or 20 keV
  * fit range fixed at 100-2800 keV (widest range, best background constraint)

Rule fixed before unblinding:
  1. A configuration is valid only if the blinded background model describes the sidebands:
     sideband goodness-of-fit p > 0.05 (blind/diag.py), and fewer than 1% of the sideband Target
     events fall in bins where the model predicts < 0.001 events (templates too sparse).
  2. Among valid configurations, take the lowest median expected 90% CL upper limit
     (chi2_min + 2.71) from 300 background-only pseudo-experiments of the blinded fit.
  3. If several are within one standard error of the lowest, take the one closest to the
     original choice (90% DEP acceptance, 5 keV bins).

Usage (run from DSC291/code):
  python blind_reanalysis.py setup
  python blind_reanalysis.py toys <bin width>     # once per bin width
  python blind_reanalysis.py unblind
"""
import json, os, sys, time
import numpy as np
from scipy.stats import norm
import analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "blind")
BOX = (2014.0, 2064.0)
TPRS = [0.75, 0.80, 0.85, 0.90, 0.95]
BINS = [1.0, 2.0, 5.0, 10.0, 20.0]
NTOY = 300
NOMINAL = (0.90, 5.0)
os.makedirs(OUT, exist_ok=True)


def load():
    pred = np.load(os.path.join(ROOT, "final_project_predictions.npy")).astype(float)
    with np.load(os.path.join(ROOT, "Final_Project", "final_cohort_indices.npz")) as z:
        idx = {k: z[k] for k in ["A", "B", "C", "Target"]}
    return {k: pred[0, i] for k, i in idx.items()}, {k: pred[1, i] for k, i in idx.items()}


class Masked(A.Model):
    """Same likelihood, but bins with w = 0 (the blind box) are left out."""
    def __init__(self, T, sh, es, de, w):
        super().__init__(T, sh, es, de)
        self.w = w.astype(float)

    def nll(self, v, n, aux):
        mu = np.maximum(self.expected(v), 1e-12)
        return (np.sum(self.w * (mu - n * np.log(mu)))
                + 0.5 * ((v[0] - aux[0]) / A.PRIOR_A[1]) ** 2
                + 0.5 * ((v[1] - aux[1]) / A.PRIOR_B[1]) ** 2
                + 0.5 * ((v[4] - aux[2]) / self.des) ** 2)

    def grad(self, v, n, aux):
        mu = np.maximum(self.expected(v), 1e-12)
        J = np.stack([self.T[0], self.T[1], self.T[2], v[4] * self.s, v[3] * self.s])
        g = J @ (self.w * (1 - n / mu))
        g[0] += (v[0] - aux[0]) / A.PRIOR_A[1] ** 2
        g[1] += (v[1] - aux[1]) / A.PRIOR_B[1] ** 2
        g[4] += (v[4] - aux[2]) / self.des ** 2
        return g


def build(S, E, setup, tpr, bw):
    c = setup["cuts"][str(tpr)]
    thr = c["threshold"]
    passed = {k: S[k] > thr for k in S}
    edges = np.arange(A.FIT_LO, A.FIT_HI + bw / 2, bw)
    T = np.array([np.histogram(E[k][passed[k]], edges)[0] / len(E[k]) for k in "ABC"])
    sh = np.diff(norm.cdf(edges, setup["mu_s"], setup["sig_s"]))
    n = np.histogram(E["Target"][passed["Target"]], edges)[0]
    box = (edges[1:] > BOX[0]) & (edges[:-1] < BOX[1])
    return edges, T, sh, n, box, c["TPR"], c["TPR_err"]


def setup():
    S, E = load()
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
    mu_s = float(np.polyval(pos, A.Q_BB)); sig_s = float(np.sqrt(max(np.polyval(wid, A.Q_BB), 1.0)))
    grid = np.unique(np.quantile(S["A"], np.linspace(0.01, 0.97, 97)))
    tpr = np.array([A.peak_efficiency(S["A"], E["A"], A.DEP, t)[0] for t in grid])
    cuts = {}
    for target in TPRS:
        w = np.where(tpr >= target)[0]
        t = float(grid[w[-1]])
        es, de = A.peak_efficiency(S["A"], E["A"], A.DEP, t)
        cuts[str(target)] = dict(threshold=t, TPR=float(es), TPR_err=float(de))
    json.dump(dict(mu_s=mu_s, sig_s=sig_s, box=BOX, cuts=cuts), open(os.path.join(OUT, "setup.json"), "w"), indent=1)
    print(json.dumps(cuts, indent=1), mu_s, sig_s)


def toys(bw):
    S, E = load()
    st = json.load(open(os.path.join(OUT, "setup.json")))
    res_path = os.path.join(OUT, "toys.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for i, tpr in enumerate(TPRS):
        key = f"{tpr}_{bw:g}"
        if key in res:
            continue
        t0 = time.time()
        edges, T, sh, n, box, es, de = build(S, E, st, tpr, bw)
        aux = (A.PRIOR_A[0], A.PRIOR_B[0], es)
        mb = Masked(T, sh, es, de, ~box)
        bkg, _ = mb.fit(n, aux, fixed_s=0.0)          # blinded background-only fit
        bkg[4] = es
        m = A.Model(T, sh, es, de)                    # the analysis that will be run after unblinding
        rng = np.random.default_rng(A.SEED + 1000 + 37 * i + int(bw))
        lim = m.toys(bkg, NTOY, rng, limit=True)
        boot = np.median(rng.choice(lim, (500, len(lim))), axis=1)
        exp_box = float(m.expected(np.r_[bkg[:3], 0.0, es])[box].sum())
        res[key] = dict(tpr=tpr, bw=bw, threshold=st["cuts"][str(tpr)]["threshold"], TPR=es,
                        median=float(np.median(lim)), median_se=float(boot.std()),
                        band68=[float(x) for x in np.percentile(lim, [16, 84])],
                        bkg_blind=[float(x) for x in bkg[:3]], expected_bkg_in_box=exp_box,
                        secs=round(time.time() - t0, 1))
        json.dump(res, open(res_path, "w"), indent=1)
        print(key, round(res[key]["median"], 3), "+-", round(res[key]["median_se"], 3), res[key]["secs"], "s", flush=True)


def unblind():
    S, E = load()
    st = json.load(open(os.path.join(OUT, "setup.json")))
    res = json.load(open(os.path.join(OUT, "toys.json")))
    diag = json.load(open(os.path.join(OUT, "diag.json")))
    for key, r in res.items():
        _, _, _, nn, bx, _, _ = build(S, E, st, r["tpr"], r["bw"])
        d = diag[key]
        r["empty_frac"] = d["n_empty"] / float(nn[~bx].sum())
        r["gof_p"] = d["gof_p"]
        r["valid"] = bool(d["gof_p"] > 0.05 and r["empty_frac"] < 0.01)
    json.dump(res, open(os.path.join(OUT, "toys.json"), "w"), indent=1)
    res = {k: r for k, r in res.items() if r["valid"]}
    best = min(res.values(), key=lambda r: r["median"])
    near = [r for r in res.values() if r["median"] <= best["median"] + best["median_se"]]
    dist = lambda r: (abs(r["tpr"] - NOMINAL[0]) / 0.05 + abs(np.log2(r["bw"] / NOMINAL[1])))
    chosen = min(near, key=dist)
    tpr, bw = chosen["tpr"], chosen["bw"]
    edges, T, sh, n, box, es, de = build(S, E, st, tpr, bw)
    aux = (A.PRIOR_A[0], A.PRIOR_B[0], es)
    m = A.Model(T, sh, es, de)
    fit, f0 = m.fit(n, aux)
    mu = np.maximum(m.expected(fit), 1e-12)
    J = np.stack([m.T[0], m.T[1], m.T[2], fit[4] * m.s, fit[3] * m.s])
    F = (J / mu) @ J.T + np.diag([1 / A.PRIOR_A[1] ** 2, 1 / A.PRIOR_B[1] ** 2, 0, 0, 1 / m.des ** 2])
    err = np.sqrt(np.diag(np.linalg.pinv(F)))
    ul = m.upper_limit(n, aux)
    z = float(np.sqrt(max(2 * (m.fit(n, aux, fixed_s=0.0)[1] - f0), 0)))
    out = dict(rule="valid = sideband GoF p > 0.05 and < 1% of sideband events in empty-template bins; then lowest median expected limit; within 1 s.e. -> closest to (90%, 5 keV)",
               valid=sorted(res),
               best_median=best["median"], near=[f"{r['tpr']}_{r['bw']:g}" for r in near],
               chosen=dict(tpr=tpr, bw=bw, threshold=chosen["threshold"], TPR=es, TPR_err=de,
                           sensitivity=chosen["median"], band68=chosen["band68"]),
               unblinded=dict(NLDBD=float(fit[3]), err=float(err[3]), UL=float(ul), Z=z,
                              A=[float(fit[0]), float(err[0])], B=[float(fit[1]), float(err[1])], C=[float(fit[2]), float(err[2])]),
               box=dict(observed=int(n[box].sum()), expected_bkg_blind=chosen["expected_bkg_in_box"],
                        expected_signal=float((fit[3] * fit[4] * m.s)[box].sum())))
    json.dump(out, open(os.path.join(OUT, "unblind.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"setup": lambda: setup(), "toys": lambda: toys(float(sys.argv[2])), "unblind": lambda: unblind()}[sys.argv[1]]()
