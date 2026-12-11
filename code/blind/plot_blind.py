"""Figures for the blinded re-analysis (run from code/: python3 blind/plot_blind.py)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import poisson
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze as A
import blind_reanalysis as B

NAVY, LIGHT, RED, GRAY, INK, MUTED = "#1F4E8C", "#A9C0DE", "#C0392B", "#8A93A0", "#1B2540", "#4A5565"
SEQ = ["#C9D7EC", "#9DB6DA", "#6E92C4", "#4570AA", "#1F4E8C"]   # 75% ... 95% DEP acceptance
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#C9CED6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E9EE", "grid.linewidth": 0.8, "text.color": INK,
    "savefig.transparent": True,
})
toys = json.load(open(os.path.join(HERE, "toys.json")))
unb = json.load(open(os.path.join(HERE, "unblind.json")))
st = json.load(open(os.path.join(HERE, "setup.json")))

# ---------- figure 1: the blind choice ----------
fig, a = plt.subplots(figsize=(6.6, 3.1))
a.axvspan(0.75, 3.2, color="#EEF0F3", zorder=0, lw=0)
a.text(1.55, 6.55, "rejected before unblinding:\ntemplates too sparse", ha="center", va="top", color=MUTED, fontsize=9.5)
off = np.linspace(-0.07, 0.07, 5)
for j, tpr in enumerate(B.TPRS):
    rs = [toys[f"{tpr}_{bw:g}"] for bw in B.BINS]
    x = np.array(B.BINS) * 10 ** off[j]
    y = [r["median"] for r in rs]; e = [r["median_se"] for r in rs]
    a.plot(x, y, color=SEQ[j], lw=1.4, zorder=2)
    for xi, yi, ei, r in zip(x, y, e, rs):
        a.errorbar(xi, yi, ei, fmt="o", ms=5.5, color=SEQ[j], mfc=SEQ[j] if r["valid"] else "white",
                   mec=SEQ[j], mew=1.4, capsize=0, lw=1.2, zorder=3)
    a.plot([], [], "o-", color=SEQ[j], ms=5.5, lw=1.4, label=f"{int(tpr*100)}%")
c = unb["chosen"]
xc = c["bw"] * 10 ** off[B.TPRS.index(c["tpr"])]
a.plot(xc, c["sensitivity"], "o", ms=12, mfc="none", mec=RED, mew=2, zorder=4)
a.annotate(f"chosen: {int(c['tpr']*100)}%, {c['bw']:g} keV\nmedian {c['sensitivity']:.2f}",
           (xc, c["sensitivity"]), xytext=(7.2, 2.05), color=INK, fontsize=10, ha="left",
           arrowprops=dict(arrowstyle="-", color=RED, lw=1))
a.set_xscale("log"); a.set_xticks(B.BINS); a.set_xticklabels([f"{b:g}" for b in B.BINS])
a.minorticks_off()
a.set(xlim=(0.75, 27), ylim=(1.8, 6.7), xlabel="Bin width (keV)", ylabel="Median expected 90% CL limit",
      title="Choosing the analysis with the box closed")
a.legend(title="DEP acceptance", fontsize=9, title_fontsize=9.5, frameon=False, loc="upper left",
         bbox_to_anchor=(1.0, 1.0))
a.text(1.02, 0.12, "filled: passes the\nsideband checks\nopen: fails them", transform=a.transAxes,
       fontsize=9, color=MUTED, va="bottom")
fig.savefig(os.path.join(HERE, "fig_blind_choice.png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)

# ---------- figure 2: the box before and after opening ----------
S, E = B.load()
edges, T, sh, n, box, es, de = B.build(S, E, st, c["tpr"], c["bw"])
aux = (A.PRIOR_A[0], A.PRIOR_B[0], es)
mb = B.Masked(T, sh, es, de, ~box)
bkg, _ = mb.fit(n, aux, fixed_s=0.0); bkg[4] = es
m = A.Model(T, sh, es, de)
fit, _ = m.fit(n, aux)
mu_b = m.expected(np.r_[bkg[:3], 0.0, es])
mu_f = m.expected(fit)
ctr = 0.5 * (edges[1:] + edges[:-1])
win = (ctr > 1950) & (ctr < 2150)
fig, a = plt.subplots(figsize=(6.6, 3.0))
lo, hi = edges[:-1][box].min(), edges[1:][box].max()
a.axvspan(lo, hi, color="#EEF0F3", lw=0, zorder=0)
a.text(lo + 1.5, 7.85, "blind box", ha="left", va="top", color=MUTED, fontsize=9.5)
xe = np.r_[edges[:-1][win], edges[1:][win][-1]]
a.stairs(mu_b[win], xe, color=NAVY, lw=1.8, label="background, fitted on sidebands only", zorder=2)
a.stairs(mu_f[win], xe, color=RED, lw=1.4, ls="--", label="after opening: background + signal fit", zorder=2)
sb = win & ~box; ib = win & box
for sel, col, lab in [(sb, INK, "data in sidebands"), (ib, RED, "data in box (seen last)")]:
    a.plot(ctr[sel], n[sel], "o", ms=5, color=col, mec="white", mew=0.8, label=lab, zorder=3, clip_on=False)
a.text(0.99, 0.98, f"box: {unb['box']['observed']} observed\n{unb['box']['expected_bkg_blind']:.1f} expected background",
       transform=a.transAxes, ha="right", va="top", fontsize=10, color=INK)
a.set(xlim=(1950, 2150), ylim=(0, 8), xlabel="Energy (keV)", ylabel=f"Events / {c['bw']:g} keV",
      title="The box before and after opening")
a.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.savefig(os.path.join(HERE, "fig_blind_box.png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print("box", lo, hi, n[box].sum(), mu_b[box].sum(), "max in window", n[win].max(), "fit s", fit[3])
from scipy.stats import poisson as P
print("p(>=obs | bkg)", P.sf(unb['box']['observed'] - 1, unb['box']['expected_bkg_blind']))
