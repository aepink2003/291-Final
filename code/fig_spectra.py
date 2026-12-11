import sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=np.load(sys.argv[1]).astype(float); z=np.load(sys.argv[2])
fig,ax=plt.subplots(2,2,figsize=(12,6))
for a,k in zip(ax.flat,z.files):
    e,s=P[1,z[k]],P[0,z[k]]
    for sel,l in [(slice(None),"before cut"),(s>0.7242836380004883,"after cut")]:
        a.hist(e[sel],np.arange(0,3005,5),histtype="step",label=l)
    a.set(title=k,yscale="log",xlabel="Reconstructed energy [keV]",ylabel="Counts / 5 keV"); a.legend()
fig.tight_layout(); fig.savefig("results/07_spectra_before_after.png",dpi=160)
