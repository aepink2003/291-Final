"""Slide figures (transparent PNGs sized for a 10 in wide slide)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, "cache", "state.npz"))
lim = np.load(os.path.join(HERE, "cache", "toy_limits.npy"))
R = json.load(open(os.path.join(os.path.dirname(HERE), "results.json")))
OUT = HERE

NAVY, LIGHT, RED, GRAY, INK, MUTED = "#1F4E8C", "#A9C0DE", "#C0392B", "#8A93A0", "#1B2540", "#4A5565"
Z90SQ = norm.ppf(0.95) ** 2   # lecture convention: chi2_min + 2.71
plt.rcParams.update({
    "font.size": 11.5, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlecolor": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#C9CED6", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E9EE", "grid.linewidth": 0.8, "text.color": INK,
    "savefig.transparent": True,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

best_s, ul, q0 = float(z["best"][3]), float(z["ul"]), float(z["q0"])
chain = z["chain"]
bayes_ul = float(np.quantile(chain[:, 3], 0.9))

# ---------- slide 8: profile likelihood + posterior ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 2.45), gridspec_kw=dict(wspace=0.2))
g, p = z["grid"], z["prof"]
keep = g <= 14
a.plot(g[keep], p[keep], color=NAVY, lw=2.2)
a.axhline(Z90SQ, ls="--", color=GRAY, lw=1.1)
a.text(5.0, Z90SQ + 0.12, "90% CL: χ²min + 2.71", ha="center", va="bottom", color=MUTED, fontsize=10.5)
a.plot([ul, ul], [0, Z90SQ], ls=":", color=RED, lw=1.4)
a.plot(ul, Z90SQ, "o", color=RED, ms=7, mec="white", mew=1.5, zorder=5)
a.text(ul + 0.25, 0.25, f"upper limit\n{ul:.1f}", ha="left", va="bottom", color=INK, fontsize=11)
a.plot(best_s, 0, "o", color=NAVY, ms=7, mec="white", mew=1.5, zorder=5, clip_on=False)
a.annotate(f"best fit {best_s:.1f}", (best_s, 0), xytext=(best_s, 0.9), ha="center", color=INK, fontsize=11)
a.plot(0, q0, "o", color=INK, ms=7, mec="white", mew=1.5, zorder=5, clip_on=False)
a.annotate(f"no signal: {q0:.1f} → {np.sqrt(q0):.1f}σ", (0, q0), xytext=(0.6, q0 + 0.15),
           ha="left", va="bottom", color=INK, fontsize=11)
a.set(xlim=(0, 14), ylim=(0, max(p[keep].max(), q0) * 1.12), xlabel="Signal events",
      ylabel="2ΔNLL", title="Profile likelihood")

bins = np.arange(0, 20.5, 0.5)
b.hist(chain[:, 3], bins, density=True, color=LIGHT, edgecolor="white", linewidth=0.8)
b.axvline(bayes_ul, color=RED, lw=1.6)
b.axvline(ul, color=GRAY, lw=1.1, ls="--")
top = b.get_ylim()[1]
b.text(max(ul, bayes_ul) + 0.4, top * 0.9, f"solid: 90% of samples\nbelow {bayes_ul:.1f}", color=INK, fontsize=11, va="top")
b.text(max(ul, bayes_ul) + 0.4, top * 0.55, "dashed: frequentist\nlimit " + f"{ul:.1f}", color=MUTED, fontsize=10.5, va="top")
b.set(xlim=(0, 20), xlabel="Signal events", ylabel="Posterior density", title="Bayesian posterior (MCMC)")
b.set_yticklabels([])
save(fig, "s8_likelihood_posterior.png")

# ---------- slide 9: toys + injection ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 2.6), gridspec_kw=dict(wspace=0.2))
med = float(np.median(lim))
a.hist(lim, np.linspace(0, 14, 41), color=LIGHT, edgecolor="white", linewidth=0.8)
a.axvline(med, color="black", lw=1.6)
a.axvline(ul, color=RED, lw=1.6)
top = a.get_ylim()[1]
a.text(med + 0.25, top * 0.93, f"median {med:.1f}\n= sensitivity", color=INK, fontsize=11, va="top")
a.text(ul + 0.25, top * 0.93, f"observed\n{ul:.1f}", color=INK, fontsize=11, va="top")
a.set(xlim=(0, 14), xlabel="90% CL upper limit [events]", ylabel="Pseudo-experiments",
      title="1,000 background-only toys")
inj = z["inj"]
b.plot([0, 105], [0, 105], ls="--", color=GRAY, lw=1.1)
b.errorbar(inj[:, 0], inj[:, 1], inj[:, 2], fmt="o", color=NAVY, ms=6, mec="white", mew=1.2,
           elinewidth=1.6, capsize=0)
b.text(62, 46, "fitted = injected", color=MUTED, fontsize=10.5, rotation=0)
b.set(xlim=(-3, 105), ylim=(-3, 115), xlabel="Injected signal events", ylabel="Fitted signal events",
      title="Injection test (200 toys per point)")
save(fig, "s9_toys_injection.png")

# ---------- backup: robustness ----------
rob, fit = R["robustness"], R["fit"]
rows = [("Nominal (5 keV bins, 100–2800 keV, 90% acc.)", fit["NLDBD"]["value"], fit["NLDBD"]["err"], R["upper_limit_90CL"], "nom")]
for bw in [1, 2, 10, 20]:
    rows.append((f"Bin width {bw} keV", rob[f"bin{bw}"]["NLDBD"], None, rob[f"bin{bw}"]["UL"], "bin"))
for rg in ["1500-2600", "1900-2200"]:
    rows.append((f"Fit range {rg.replace('-', '–')} keV", rob[f"range{rg}"]["NLDBD"], None, rob[f"range{rg}"]["UL"], "rng"))
for t in ["0.75", "0.8", "0.85", "0.95"]:
    s = rob["threshold_scan"][t]
    rows.append((f"Threshold for {round(float(t) * 100)}% acceptance", s["NLDBD"], None, s["UL"], "thr"))
pf = R["pass_fail_crosscheck"]
rows.append(("Pass + fail joint fit", pf["fit"]["NLDBD"]["value"], pf["fit"]["NLDBD"]["err"], pf["upper_limit_90CL"], "pf"))
rows.append(("Bayesian (median / 90% credible)", R["bayesian"]["median"]["NLDBD"], None, R["bayesian"]["upper_limit_90CI"], "bay"))
y = -np.arange(len(rows), dtype=float)
gaps = {"bin": 0.35, "rng": 0.7, "thr": 1.05, "pf": 1.4, "bay": 1.4}
y = np.array([yy - gaps.get(r[4], 0) for yy, r in zip(y, rows)])
fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08, width_ratios=[1.15, 1]))
v0, e0 = fit["NLDBD"]["value"], fit["NLDBD"]["err"]
a.axvspan(v0 - e0, v0 + e0, color=LIGHT, alpha=0.35, lw=0)
a.axvline(v0, color=NAVY, lw=1.0)
b.axvline(R["upper_limit_90CL"], color=NAVY, lw=1.0)
for yy, (lab, v, e, u, kind) in zip(y, rows):
    c = NAVY if kind == "nom" else INK
    a.errorbar(v, yy, xerr=e, fmt="o", color=c, ms=6, mec="white", mew=1.2, elinewidth=1.4)
    a.text(v + (e or 0) + 0.25, yy, f"{v:.1f}", va="center", fontsize=9.5, color=MUTED)
    b.plot(u, yy, "o", color=c, ms=6, mec="white", mew=1.2)
    b.text(u + 0.25, yy, f"{u:.1f}", va="center", fontsize=9.5, color=MUTED)
a.set_yticks(y, [r[0] for r in rows])
a.tick_params(axis="y", length=0, labelsize=9.5, labelcolor=INK)
a.set(xlim=(0, 11), xlabel="Fitted signal events", title="Signal yield (band: nominal ± 1σ)")
b.set(xlim=(8, 15.5), xlabel="Events", title="90% upper limit")
a.grid(axis="y", visible=False); b.grid(axis="y", visible=False)
fig.text(0.0, -0.04, f"Template statistics (200 bootstrap redraws of A, B, C templates): ±{rob['template_bootstrap_std']:.1f} events on the yield.",
         fontsize=10.5, color=MUTED, ha="left")
save(fig, "backup_robustness.png")

# ---------- backup: MCMC convergence ----------
s = chain[:, 3]
k = len(s) // 4
seg = s[: 4 * k].reshape(4, k)
W, Bv = seg.var(axis=1, ddof=1).mean(), k * seg.mean(axis=1).var(ddof=1)
rhat = np.sqrt(((k - 1) / k * W + Bv / k) / W)
x = s - s.mean()
ac = np.correlate(x[:20000], x[:20000], "full")[19999:] / (x[:20000].var() * np.arange(20000, 0, -1))
tau = 1 + 2 * np.sum(ac[1:np.argmax(ac[1:] < 0) + 1])
ess = len(s) / tau
fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 2.75), gridspec_kw=dict(wspace=0.22, width_ratios=[1.6, 1]))
step = np.arange(len(s)) + 20000
a.plot(step[::20] / 1000, s[::20], color=NAVY, lw=0.5)
a.set(xlabel="Step (thousands; first 20k dropped as burn-in)", ylabel="Signal events", title="Trace of the signal parameter")
a.text(0.99, 0.95, f"acceptance {float(z['acc']) * 100:.0f}%   split-R̂ = {rhat:.3f}   ESS ≈ {ess:,.0f}",
       transform=a.transAxes, ha="right", va="top", fontsize=10.5, color=INK,
       bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E6E9EE"))
nn = np.unique(np.geomspace(2000, len(s), 60).astype(int))
run = [np.quantile(s[:i], 0.9) for i in nn]
b.plot(nn / 1000, run, color=NAVY, lw=1.8)
b.axhline(bayes_ul, color=RED, lw=1.0, ls="--")
b.text(len(s) / 1000, bayes_ul + 0.15, f"final {bayes_ul:.1f}", ha="right", va="bottom", color=INK, fontsize=10.5)
b.set(xlim=(0, len(s) / 1000 * 1.02), ylim=(bayes_ul - 2, bayes_ul + 2), xlabel="Samples used (thousands)", ylabel="90% upper limit",
      title="Running 90% limit")
save(fig, "backup_mcmc.png")
print(dict(rhat=rhat, tau=tau, ess=ess, acc=float(z["acc"]), median=med, bayes_ul=bayes_ul))

# ---------- backup: pass + fail table ----------
f, j = R["fit"], pf["fit"]
main_tot = sum(f[k]["value"] for k in ["A", "B", "C", "NLDBD"])
pm = lambda d: f"{d['value']:,.0f} ± {d['err']:,.0f}"
tab = [
    ("A", "1,350 ± 100 (prior)", pm(f["A"]), pm(j["A"])),
    ("B", "770 ± 270 (prior)", pm(f["B"]), pm(j["B"])),
    ("C", "free", pm(f["C"]), pm(j["C"])),
    ("Signal", "free, ≥ 0", f"{f['NLDBD']['value']:.1f} ± {f['NLDBD']['err']:.1f}", f"{j['NLDBD']['value']:.1f} ± {j['NLDBD']['err']:.1f}"),
    ("Sum of components", f"Target: {R['n_events']['Target']:,}", f"{main_tot:,.0f}", f"{pf['total']:,.0f}"),
    ("90% upper limit", "", f"{R['upper_limit_90CL']:.1f}", f"{pf['upper_limit_90CL']:.1f}"),
]
fig, ax = plt.subplots(figsize=(9.0, 2.7))
ax.axis("off")
xs = [0.0, 0.33, 0.55, 0.79]
heads = ["", "Constraint", "Main fit\n(passing events)", "Pass + fail fit\n(all Target events)"]
for xx, h in zip(xs, heads):
    ax.text(xx, 1.0, h, fontsize=10.5, fontweight="bold", color=INK, va="top", transform=ax.transAxes)
ax.plot([0, 1], [0.78, 0.78], color="#C9CED6", lw=1.0, transform=ax.transAxes)
for i, r in enumerate(tab):
    yy = 0.68 - i * 0.125
    for xx, cell in zip(xs, r):
        bold = (i == 4 and xx > 0.5)
        ax.text(xx, yy, cell, fontsize=10.5, color=INK if xx in (0.0, 0.55, 0.79) else MUTED, va="center",
                transform=ax.transAxes, fontweight="bold" if bold else "normal")
ax.plot([0, 1], [0.68 - 3.5 * 0.125, 0.68 - 3.5 * 0.125], color="#E6E9EE", lw=0.8, transform=ax.transAxes)
save(fig, "backup_passfail.png")
