import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyze as A
import blind_reanalysis as B
S, E = B.load()
st = json.load(open(os.path.join(B.OUT, "setup.json")))
rng = np.random.default_rng(7)
out = {}
for bw in B.BINS:
    for tpr in B.TPRS:
        edges, T, sh, n, box, es, de = B.build(S, E, st, tpr, bw)
        aux = (A.PRIOR_A[0], A.PRIOR_B[0], es)
        mb = B.Masked(T, sh, es, de, ~box)
        bkg, _ = mb.fit(n, aux, fixed_s=0.0)
        mu = mb.expected(np.r_[bkg[:3], 0.0, bkg[4]])
        side = ~box
        empty = side & (mu < 1e-3)
        n_empty = int(n[empty].sum())
        # sideband deviance on 20 keV groups (as in analyze.py), p from 300 toys
        k = max(1, int(round(20 / bw)))
        g = lambda v: np.add.reduceat(v[side], np.arange(0, side.sum(), k))
        gm, gn = g(mu), g(n)
        okb = gm > 1e-9
        dev = lambda nn, mm: 2 * np.sum(mm - nn + nn * np.log(np.where(nn > 0, nn / mm, 1)))
        d0 = dev(gn[okb], gm[okb])
        dt = [dev(t, gm[okb]) for t in (rng.poisson(gm[okb]) for _ in range(300))]
        p = float(np.mean(np.array(dt) >= d0))
        out[f"{tpr}_{bw:g}"] = dict(n_empty=n_empty, empty_bins=int(empty.sum()), gof_p=p)
        print(f"{tpr}_{bw:g}", n_empty, int(empty.sum()), round(p, 3), flush=True)
json.dump(out, open(os.path.join(B.OUT, "diag.json"), "w"), indent=1)
