# Improvement: LRP through the CBAM gates

## Limitation

The paper explains CBAM-VGG16 with CBAM attention maps, Grad-CAM, Grad-CAM++ and LRP.
In the official code (`model/model.py`, sections 12 to 14, commit `93f721c`), the LRP maps are not computed on the
classifier that makes the predictions:

1. `ExplainWrapper` calls `model(x, explain=True)`. With `explain=True`, `VGG16_CBAM.forward` skips all five CBAM modules,
   so relevance is propagated through a VGG16 without attention. The weights of the stages and of the classifier were
   trained with the attention in place, so this network computes a different function.
2. The image given to LRP is only resized and converted to a tensor (section 12), without the ImageNet normalisation
   used for training and testing.
3. The explained class is the one predicted by this bypassed network, which can differ from the classifier's prediction.

The LRP maps in the paper can therefore show what a different network would rely on.

## Hypothesis

If relevance is propagated through the full CBAM-VGG16, with each attention scale treated as a constant of the forward
pass (the gated activation `x * scale` passes all its relevance to `x`, none to the scale), the explanations will be more
faithful to the deployed classifier than the authors' bypass explanations: removing the patches they rank highest will
lower the classifier's confidence faster (lower deletion AUC), and adding them first will raise it faster (higher
insertion AUC).

This treatment of multiplicative gates follows the LRP practice for gated architectures, where the gate is handled as
a weight and the relevance flows through the signal path (for example LSTM gates in Arras et al., 2017, and attention
in Transformers in Ali et al., 2022).

## The single change

| | Baseline (authors) | Proposed |
|---|---|---|
| Network relevance is propagated through | VGG16 stages and classifier, CBAM skipped (`explain=True`) | full CBAM-VGG16, gates kept, `x * scale` handled by the gate rule |

Identical for both:

- trained classifiers: the three checkpoints of the baseline run (training seeds 0, 1, 2);
- test split: the authors' split (`train.csv`, stratified 80/20, `random_state=42`), 365 images;
- preprocessing: the classifier's own (resize to 224x224, ImageNet normalisation);
- LRP composite: `EpsilonPlusFlat` with `SequentialMergeBatchNorm`, as in the authors' code;
- explained class: the classifier's prediction;
- heatmap: signed relevance summed over the colour channels;
- evaluation: same patches, same perturbation, same deployed classifier.

The proposed network reproduces the deployed classifier's outputs exactly: the notebook checks that its logits match
`model(x)` before explaining anything.

Points 2 and 3 of the limitation are not part of the change. Both methods receive the classifier's own preprocessing and
explain the classifier's prediction, so that only the propagation network differs (M6: identical preprocessing). The
authors' pipeline exactly as published (bypass, no normalisation, bypassed network's class) is measured as a reference row.

## Metrics

1. **Deletion AUC** (lower is better). The image is split into 196 patches of 16x16 pixels. Patches are replaced by the
   ImageNet mean colour (0 after normalisation), four at a time, most relevant first. The curve is the deployed
   classifier's probability for the explained class at each of the 50 steps; the AUC is computed on [0, 1].
2. **Insertion AUC** (higher is better). Same curve, starting from an image filled with the mean colour and adding the
   most relevant patches first.
3. **Accuracy and macro-F1 of the classifier** (control). The classifier is the same for both methods; these numbers check
   that the checkpoints load correctly and match the baseline run.

Reference rows: a random patch order (the floor any explanation should beat) and the authors' pipeline as published.

Additional diagnostics: agreement between the classifier's predictions and those of the bypassed network, and the mean
total relevance per image for each method.

Statistics: mean and standard deviation over the three seeds; paired Wilcoxon signed-rank test per image, proposed
against baseline, per seed and pooled.

## Results

Run: Kaggle, Tesla T4, version 8 of the notebook, about 17 min per seed. Raw numbers in `logs/improvement/`.
Mean ± standard deviation over the three trained classifiers (seeds 0, 1, 2), 365 test images each.

| Method | Deletion AUC (lower is better) | Insertion AUC (higher is better) |
|---|---|---|
| Random patch order (floor) | 0.535 ± 0.059 | 0.531 ± 0.062 |
| Authors' pipeline as published (reference) | 0.320 ± 0.060 | 0.857 ± 0.004 |
| Baseline: bypass (`explain=True`) | 0.356 ± 0.083 | 0.843 ± 0.035 |
| **Proposed: LRP through the CBAM gates** | **0.217 ± 0.043** | **0.926 ± 0.013** |

Per seed, proposed vs baseline:

| Seed | Deletion: baseline / proposed | Insertion: baseline / proposed |
|---|---|---|
| 0 | 0.327 / 0.186 | 0.860 / 0.917 |
| 1 | 0.291 / 0.200 | 0.866 / 0.921 |
| 2 | 0.449 / 0.267 | 0.803 / 0.941 |

The proposed explanations are better than the baseline on both metrics for all three seeds. On average the deletion AUC
drops by 0.138 (38% relative) and the insertion AUC rises by 0.084 (10% relative). They are also better than the authors'
pipeline as published (0.320 and 0.857).

Paired Wilcoxon signed-rank test per image, proposed against baseline:

| Seed | Deletion: median difference, % images improved, p | Insertion: median difference, % images improved, p |
|---|---|---|
| 0 | -0.034, 60.3%, 6.8e-14 | +2.4e-7, 51.5%, 5.3e-12 |
| 1 | -0.018, 67.7%, 2.1e-17 | +4.0e-4, 57.8%, 1.2e-7 |
| 2 | -0.052, 72.1%, 5.2e-30 | +0.015, 75.6%, 3.5e-35 |
| Pooled (1,095 pairs) | -0.031, 66.7%, 5.7e-55 | +0.0028, 61.6%, 1.7e-47 |

The median differences are much smaller than the mean differences. For many images both explanations give almost the
same curve (for insertion, the classifier often reaches a probability close to 1 after a few patches with either order),
and the gain comes from a subset of images where the two explanations disagree strongly. The insertion result for seed 0
should be read with this in mind: the median difference is close to zero and only 51.5% of the images improve, even
though the test is significant.

Controls:

- The proposed network reproduces the deployed classifier exactly: maximum logit difference 0.0 for every seed.
- Accuracy and macro-F1 are identical to the baseline run (93.24 ± 1.61 and 86.69 ± 3.05).
- The bypassed network used by the authors predicts the same class as the deployed classifier on only 62.1% ± 16.9% of the
  test images (63.8%, 78.1% and 44.4% for seeds 0, 1 and 2); the pipeline as published agrees on 62.1% ± 18.4%. This
  confirms point 1 of the limitation: the authors' LRP explains a network that disagrees with the classifier on more than
  a third of the test set.
- Mean total relevance per image (relevance at the output set to 1): 0.95 for the bypass, 0.59 ± 0.02 for the proposed
  method. Less relevance reaches the input through the gates. We have not yet checked where the rest goes (bias terms and
  the epsilon stabiliser are the likely sinks); this does not affect the ranking of patches used by the metrics.

Figures (`logs/improvement/`): `curves.png` (mean deletion and insertion curves, all seeds pooled) and
`examples.png` (one test image per class, seed 0, with the three relevance maps).

## Running

1. On Kaggle, create a notebook from `improvement/explain_faithfulness.ipynb`.
2. Settings: Accelerator = GPU (T4 or P100), Internet = On.
3. Add input: the output of the notebook `bridge-ai-baseline-reproduction` (it holds the checkpoints and the authors'
   test split folder `processed_data/test`).
4. Run all. Outputs go to `/kaggle/working/improvement/`.

## References

- L. Arras, G. Montavon, K.-R. Müller, W. Samek, "Explaining Recurrent Neural Network Predictions in Sentiment Analysis", WASSA workshop, 2017.
- A. Ali, T. Schnake, O. Eberle, G. Montavon, K.-R. Müller, L. Wolf, "XAI for Transformers: Better Explanations through Conservative Propagation", ICML, 2022.
- W. Samek, A. Binder, G. Montavon, S. Lapuschkin, K.-R. Müller, "Evaluating the Visualization of What a Deep Neural Network Has Learned", IEEE TNNLS, 2017.
- V. Petsiuk, A. Das, K. Saenko, "RISE: Randomized Input Sampling for Explanation of Black-box Models", BMVC, 2018.
