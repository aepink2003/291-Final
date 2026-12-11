"""90% upper limits for the 1000 replayed background-only toys (same as analyze.main)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze as A

z = np.load(os.path.join(HERE, "cache", "state.npz"))
m = A.Model(z["T"], z["sh"], float(z["eff_s"]), float(z["eff_err"]))
t0 = time.time()
lim = np.array([m.upper_limit(nt, tuple(at)) for nt, at in zip(z["toy_n"], z["toy_aux"])])
np.save(os.path.join(HERE, "cache", "toy_limits.npy"), lim)
print(np.percentile(lim, [16, 50, 84]), round(time.time() - t0, 1), "s")
