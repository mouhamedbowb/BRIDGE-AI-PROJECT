# Week 7: evaluation and analysis

Everything here uses the classifiers trained in the baseline run (seeds 0, 1, 2) and the authors' test split
(365 images: healthy 103, multiple_diseases 18, rust 125, scab 119). Nothing is retrained.

- `ablation_robustness.ipynb`: Kaggle notebook (GPU). Cells 1 to 6 are copied unchanged from
  `improvement/explain_faithfulness.ipynb`. It adds the ablation A1, the robustness checks R1 and R2 and the per-image
  predictions of the bypassed network. Raw output in `logs/week7/`, run details in `logs/week7/run_info.txt`.
- `week7_analysis.py`: CPU script, reads `logs/improvement/` and `logs/week7/`, writes the analysis tables to
  `logs/week7/` and the figures to `figures/`. Run with `python evaluation/week7_analysis.py`.

## Check

The week 7 run reproduces the weeks 5-6 run exactly: same labels and predictions, and identical deletion and insertion
AUCs for the first 32 images of every seed (maximum difference 0.0, `week7_check_vs_weeks56.csv`).

## Ablation A1: is the gate rule needed?

A1 keeps CBAM in the network but uses plain LRP: the attention scales are not frozen, so relevance also enters the
attention branches. Mean over the 3 seeds (`week7_summary.csv`), with the weeks 5-6 values for reference:

| Explanation | Deletion AUC (lower is better) | Insertion AUC (higher is better) |
|---|---|---|
| Random order | 0.535 ± 0.059 | 0.531 ± 0.062 |
| Baseline: bypass | 0.356 ± 0.083 | 0.843 ± 0.035 |
| A1: full network, plain LRP | 0.568 ± 0.048 | 0.660 ± 0.032 |
| Proposed: full network, gate rule | 0.217 ± 0.043 | 0.926 ± 0.013 |

Keeping CBAM is not enough. Without the gate rule the explanation is worse than the baseline on both metrics, and in
deletion it is worse than a random order (paired Wilcoxon over 1,095 pairs, `week7_ablation_A1_tests.csv`: A1 beats
the proposed method on 8.4% of images in deletion and 3.1% in insertion). The total relevance reaching the input is
unstable with plain LRP: its mean is −103.3 for seed 0 (0.70 and 0.91 for seeds 1 and 2, `week7_controls.csv`), and
on 19.7% of the image-seed pairs its absolute value exceeds 10, when the relevance at the output is 1.

## Robustness R1 and R2: is the gain an artefact of the metric?

Proposed against baseline, mean over 3 seeds (`week7_summary.csv`) and paired Wilcoxon over 1,095 pairs
(`week7_paired_tests.csv`):

| Setting | Deletion: baseline / proposed | p | Insertion: baseline / proposed | p |
|---|---|---|---|---|
| Weeks 5-6: mean colour, 16x16 | 0.356 / 0.217 | 5.7e-55 | 0.843 / 0.926 | 1.7e-47 |
| R1: blurred image, 16x16 | 0.409 / 0.245 | 2.3e-65 | 0.886 / 0.964 | 9.2e-63 |
| R2: mean colour, 8x8 | 0.329 / 0.192 | 4.9e-59 | 0.816 / 0.898 | 1.0e-38 |
| R2: mean colour, 32x32 | 0.391 / 0.253 | 2.2e-62 | 0.856 / 0.944 | 1.0e-65 |

The proposed method is better in every setting and for every seed. With the blurred reference, the random order gives
0.698 (deletion) and 0.702 (insertion).

## Error analysis

Pooled over the 3 seeds; gain = improvement of the proposed method over the baseline (positive is better).

**Bootstrap 95% intervals of the mean difference** (proposed minus baseline, `error_analysis_bootstrap_ci.csv`):
deletion −0.138 [−0.153, −0.123], insertion +0.083 [+0.072, +0.095]; the interval excludes zero for every seed.

**By agreement of the bypassed network with the classifier** (`week7_gain_by_bypass_agreement.csv`). The bypassed
network predicts the classifier's class on 680 of the 1,095 image-seed pairs:

| Group | n | Deletion: baseline / proposed | Insertion: baseline / proposed |
|---|---|---|---|
| Bypass agrees | 680 | 0.205 / 0.181 | 0.938 / 0.945 |
| Bypass disagrees | 415 | 0.602 / 0.277 | 0.687 / 0.896 |

When the bypassed network agrees with the classifier, the two explanations are nearly as faithful (mean gain 0.024
in deletion, 0.007 in insertion). Almost all of the gain comes from the images where it disagrees (0.325 and 0.210;
Mann-Whitney p = 3.6e-77 and 4.0e-69). This is the mechanism behind the limitation: the authors' LRP fails where it
explains a network that does not make the classifier's decision.

**By true class** (`error_analysis_groups.csv`): large gains for scab (deletion 0.501 → 0.251), healthy
(0.515 → 0.329) and multiple_diseases (0.443 → 0.255); no gain for rust (deletion 0.073 → 0.089, slightly worse;
insertion 0.957 → 0.971). The bypassed network agrees with the classifier on 96.3% of rust images, against 53.7%
(healthy), 39.5% (scab) and 22.2% (multiple_diseases), which is consistent with the previous point.

**Correct vs misclassified images**: the gain is larger on the 74 misclassified image-seed pairs (deletion
0.454 → 0.239) than on the 1,021 correct ones (0.350 → 0.217).

**Distribution** (`error_analysis_distribution.csv`): in deletion, 36.5% of the pairs improve by more than 0.1 and
5.5% get worse by more than 0.1; 20.2% change by less than 0.01.

## Figures (`figures/`)

- `fig_faithfulness_curves.png`: mean deletion and insertion curves with 95% intervals, the four explanations.
- `fig_gain_breakdown.png`: gain by true class and by agreement of the bypassed network, 95% bootstrap intervals.
- `fig_examples.png`: first test image of each class (no selection), seed 0, the three relevance maps; two of the
  four images are misclassified and marked as such.
