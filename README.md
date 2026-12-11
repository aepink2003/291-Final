# NLDBD search in the MJD data release (DSC 291 final project)

Ash Ediga, Dennis Fang and Zekai Li · DSC 291: Statistical Analysis in Physics, UC San Diego

We search for a planted neutrinoless double-beta decay (NLDBD) signal at 2039 keV in the
Majorana Demonstrator data release, using our midterm classification scores and reconstructed
energies (`final_project_predictions.npy`, 2 x 35,000) and the course cohort indices
(`Final_Project/final_cohort_indices.npz`).

## Main results

| Quantity | Result |
|---|---|
| Fitted NLDBD yield | 5.0 ± 3.0 events (68% interval 2.2–8.7) |
| 90% CL upper limit (χ²_min + 2.71) | 11.5 events |
| Median sensitivity (68% band) | 3.5 events (2.0–6.2) |
| Local significance | 2.1σ (one-sided p = 2%) |
| Bayesian 90% credible upper limit | 10.9 events |
| Blinded re-analysis (95% cut, 5 keV bins, box hidden) | 4.7 ± 2.8 events, limit 10.8, 2.1σ |
| TPR / FPR at score > 0.724 | 90.7 ± 4.1% / 0.0 ± 0.9% |

## Layout

```
final_project_predictions.npy        midterm predictions: row 0 score, row 1 energy
Final_Project/final_cohort_indices.npz   indices of samples A, B, C and Target
code/
  analyze.py            main analysis: cut, calibration, templates, profile-likelihood fit,
                        upper limit, significance, sensitivity, MCMC, validation
  results.json          all numbers of the main analysis
  01–06_*.png           figures written by analyze.py; 07 by fig_spectra.py
  blind_reanalysis.py   blinded re-analysis (signal region 2014–2064 keV hidden)
  blind/diag.py         sideband checks used by the blinded selection rule
  blind/plot_blind.py   figures of the blinded re-analysis
  blind/*.json          setup, pseudo-experiment, sideband-check and unblinding results
  slide_figs/           scripts for the presentation figures
```

## How to run

Python 3.10 with `pip install -r requirements.txt`. All commands are run from `code/`.

Main analysis (about 80 s; seed 291, so the numbers reproduce exactly):

```
python analyze.py ../final_project_predictions.npy ../Final_Project/final_cohort_indices.npz .
```

Blinded re-analysis (the toys step takes a few minutes per bin width):

```
python blind_reanalysis.py setup                  # thresholds and signal shape, no Target used
for bw in 1 2 5 10 20; do python blind_reanalysis.py toys $bw; done
python blind/diag.py                              # sideband checks
python blind_reanalysis.py unblind                # apply the fixed rule, then open the box
python blind/plot_blind.py
```

Presentation figures:

```
python slide_figs/compute.py && python slide_figs/toy_limits.py && python slide_figs/plot.py
```

## Changes in this version

* **90% CL convention.** The upper limit now follows the lecture (Lecture 13/15): the 90% CL
  limit is where the profile likelihood reaches χ²_min + 2.71, i.e. `Z90 = norm.ppf(0.95)`.
  The first version used `norm.ppf(0.90)` (2ΔNLL = 1.64), which gave a limit of 9.9 events.
  With 2.71 the limit is 11.5 events and the coverage test gives 93–96%.
* **Blinded re-analysis** (`blind_reanalysis.py`, `blind/`). The Target events in 2014–2064 keV
  are hidden; the threshold (75–95% DEP acceptance) and bin width (1–20 keV) are chosen by a rule
  fixed before unblinding: keep configurations whose sideband-only background model passes the
  sideband checks, then take the lowest median expected limit from 300 background-only
  pseudo-experiments. The rule picks the 95% cut with 5 keV bins; opening the box gives
  18 events against 11.7 expected background, and the full fit gives 4.7 ± 2.8 events.
  We had seen the data before, so this is a blinded re-analysis, not a truly blind one.
* **Slide figures** (`slide_figs/`) regenerated with the χ²_min + 2.71 limit.
