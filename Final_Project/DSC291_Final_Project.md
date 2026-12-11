# Final Project Description

## I. Project structure and evaluation

Complete the project in a group of 2–4. Continue with your midterm group if you had one.

# Final Project Grade Breakdown

| Component | Percentage of overall course grade |
| --- | ---: |
| Attendance | 5% |
| Final project presentation | 15% |
| Final project report | 30% |
| **Total** | **50%** |

## (a) Attendance — 5% of overall course grade

All students are expected to attend the **entire final project presentation session**, including the other groups’ presentations. For each group member who is absent without approval, 2% will be deducted from the group’s attendance score, up to a maximum deduction of 5%.

**Scheduling conflicts.** If a scheduling conflict prevents you from attending any portion of the session, you must email me an appeal with a clear and compelling justification **no later than December 1, 2026**. Without my explicit approval, any absence, including a partial absence, will result in a deduction from your group’s attendance score.

## (b) Final Project Presentation — 15% of overall course grade

- **Presentation Quality and Understanding (10%).** Your group will be evaluated on the overall quality, clarity, and organization of your presentation and on your understanding of the project and its underlying concepts. All group members are expected to participate actively.
- **Questions and Answers (5%).** After each presentation, I will ask several questions about your project and the material covered in our lectures. Your group will be evaluated on the accuracy of its answers and its understanding of the relevant concepts.

## (c) Final Project Report — 30% of overall course grade

Each group must submit a **10-page final project report on Gradescope by December 10, 2026**. In your report, cover the theoretical framework, technical details, and results. Provide a GitHub repository with the complete project code.

## II. MJD data release analysis

Use your group's midterm predictions for the 35,000 waveforms in `final_project_waveform.npy`. In `final_project_predictions.npy` (shape `(2, 35000)`), row 0 is the classification score from 0 to 1, with higher scores indicating more signal-like events. Row 1 is reconstructed energy in keV. You may use the score row from your group's best midterm classification submission and the energy row from its best regression submission. Identify the source of each row and keep both in the original waveform order. For background on the waveform data, see the [Majorana Demonstrator data release paper](https://arxiv.org/abs/2308.10856).

The final download supplies `final_cohort_indices.npz`. Its four arrays (`A`, `B`, `C`, and `Target`) give the zero-based event indices for each sample. Use the same indices for both prediction rows, as shown here for A.

```python
import numpy as np

predictions = np.load("final_project_predictions.npy")
with np.load("final_cohort_indices.npz") as indices:
    score_A, energy_A = predictions[:, indices["A"]]
```

Target contains a mixture of A, B, and C plus an undisclosed integer number $N$ of signal-like events planted to represent neutrinoless double-beta decay (NLDBD). The calibration estimates for the contributions of A and B before the score cut are $\theta_A = 1350 \pm 100$ and $\theta_B = 770 \pm 270$. Determine $\theta_C$ and $\theta_{\mathrm{NLDBD}}$ from the fit.

1. Construct the reconstructed energy spectra for A, B, C, and Target.
2. Use the 1592 keV peak in A, which contains mostly signal events, to set the classification-score threshold and estimate the true positive rate.
3. Use the 2103 keV peak in B, which contains mostly background events, to estimate the false positive rate at that threshold.
4. Generate a Gaussian probability density function (PDF) for a signal at 2039 keV. Use calibration peaks in your reconstructed spectra to estimate the peak position and width expected from your energy model at 2039 keV.
5. Apply the score cut to all four samples. Generate the energy PDFs for A, B, and C and the energy histogram for Target.
6. Using either a frequentist or a Bayesian method, fit the four component PDFs from steps 4 and 5 to the Target histogram to obtain $\theta_A$, $\theta_B$, $\theta_C$, and $\theta_{\mathrm{NLDBD}}$. Account for the fraction of each component that passes the cut when relating the fit to the pre-cut event counts.
7. Calculate the 90% upper limit on $\theta_{\mathrm{NLDBD}}$ (a confidence limit for a frequentist analysis or a credible upper limit for a Bayesian analysis).
8. Calculate the experimental sensitivity to $\theta_{\mathrm{NLDBD}}$.

Include the fitted NLDBD yield, its 90% upper limit, and the experimental sensitivity in **both the final report and the presentation**. In the report, also explain how you obtained the true positive rate, false positive rate, and fitted contributions of A, B, and C, and how they support your NLDBD result.

### Awards

- **Best Result Award** goes to the group whose fitted NLDBD yield is closest to the injected count $N$.
- **Best Analysis Techniques Award** goes to the group presenting the most rigorous and comprehensive physics analysis, using methods from the course or beyond it.
