# BRIDGE-AI Smart Agriculture: reproducing CBAM-VGG16 on Plant Pathology 2020

Mini-project, Master 2 SPI (Explainable AI theme).

Reference paper: B. Singh, R. P. Sharma, S. Dey, *Interpretable Plant Leaf Disease Detection Using Attention-Enhanced CNN*, arXiv:2512.17864, 2025.
Official code: https://github.com/BS0111/PlantAttentionCBAM, commit `93f721c411e5f46e2176030fecd2f6ecc56041ce`.

## Repository layout

```
baseline/reproduce_baseline.ipynb      reproduction of the authors' experiment (Apple, Table 2)
improvement/explain_faithfulness.ipynb our modification: LRP through the CBAM gates, compared with the authors' bypass
improvement/README.md                  limitation, hypothesis, single change, metrics
evaluation/ablation_robustness.ipynb   week 7 (Kaggle, GPU): ablation A1, robustness R1/R2, per-image predictions
evaluation/week7_analysis.py           week 7 (CPU): error analysis, tests and figures from the logged runs
evaluation/README.md                   week 7 results
figures/                               final figures
logs/baseline/, logs/improvement/, logs/week7/   raw logs of every run reported in the article
```

`baseline/` contains only the authors' method. `improvement/` contains our modification.

## Data

Plant Pathology 2020, FGVC7 (Thapa et al., *Applications in Plant Sciences*, 2020, DOI 10.1002/aps3.11390).
URL: https://www.kaggle.com/c/plant-pathology-2020-fgvc7. Access requires accepting the competition rules on Kaggle.
Licence: Kaggle lists the data as "Subject to Competition Rules".
Size: 1,821 labelled images in four classes (healthy 516, rust 622, scab 592, multiple_diseases 91).
Only the images listed in `train.csv` are labelled; the competition test images are not used.

**Split used for every reported number:** the authors' split, stratified 80/20 on `train.csv` with `random_state=42`
(1,456 training images, 365 test images: healthy 103, multiple_diseases 18, rust 125, scab 119). All metrics are
computed on these 365 test images.

**Seeds:** training seeds 0, 1 and 2 (deterministic cuDNN). The explanation runs use the three resulting checkpoints;
they involve no further training. The bootstrap intervals use `numpy.random.default_rng(0)`.

## Reproducing the baseline

1. On Kaggle, create a notebook from `baseline/reproduce_baseline.ipynb`.
2. Settings: Accelerator = GPU (T4 or P100), Internet = On.
3. Add input: competition `plant-pathology-2020-fgvc7`.
4. Run all.

The notebook clones the official repository at the commit above and executes the authors' sections 1 to 8
(data split, CBAM module, VGG16-CBAM, training loop) from `model/model.py` without editing them.

Protocol, taken from the authors' code:
- split: stratified 80/20 on `train.csv`, `random_state=42`;
- input 224x224, ImageNet normalisation, no augmentation;
- Adam, learning rate 1e-4, batch size 32, 20 epochs, cross-entropy.

Additions, each recorded in the notebook output `logs/run_info.json`:
- imports missing from the authors' section 1 (`F`, `datasets`, `DataLoader`);
- training seeds 0, 1 and 2, with deterministic cuDNN (the authors fix only the split seed);
- a test evaluation computing the metrics of Table 2 (the official repository has no test evaluation code).

Outputs of the notebook (Kaggle Output tab): `logs/seed{0,1,2}.json` (per-epoch training log, test metrics, confusion
matrix), `logs/summary.csv` (mean, standard deviation and gap to the paper), `logs/environment.json` and
`logs/pip_freeze.txt` (exact software versions), and one checkpoint per seed. They are copied in `logs/baseline/`;
the checkpoints (about 0.5 GB each) are not committed and are attached as Kaggle input to the later notebooks.

## Baseline results (Apple, 3 seeds)

Run: Kaggle, Tesla T4, about 22 min per seed. Details in `logs/baseline/`.

| Metric | Paper (Table 2) | Ours, mean ± std | Gap |
|---|---|---|---|
| Accuracy | 95.42 | 93.24 ± 1.61 | -2.18 |
| Precision (weighted) | 95.27 | 93.46 ± 1.40 | -1.81 |
| Recall (weighted) | 95.42 | 93.24 ± 1.61 | -2.18 |
| F1 (weighted) | 95.27 | 93.30 ± 1.46 | -1.97 |
| AUC (one-vs-rest, macro) | 99.05 | 97.16 ± 0.83 | -1.89 |
| Cohen's kappa | 0.90 | 0.903 ± 0.023 | +0.003 |
| Test loss | 0.41 | 0.46 ± 0.10 | +0.05 |
| F1 (macro) | not reported | 86.69 ± 3.05 | |

Per-seed accuracy: 92.60, 95.07, 92.05.
Data actually used: 1,821 labelled images (1,456 train, 365 test), against 3,644 (2,921 / 723) in the paper's Table 1.

## Improvement results (LRP through the CBAM gates, 3 seeds)

Run: Kaggle, Tesla T4, about 17 min per seed. Details in `improvement/README.md` and `logs/improvement/`.

| Method | Deletion AUC (lower is better) | Insertion AUC (higher is better) |
|---|---|---|
| Random patch order | 0.535 ± 0.059 | 0.531 ± 0.062 |
| Authors' pipeline as published | 0.320 ± 0.060 | 0.857 ± 0.004 |
| Baseline: bypass (`explain=True`) | 0.356 ± 0.083 | 0.843 ± 0.035 |
| Proposed: LRP through the CBAM gates | 0.217 ± 0.043 | 0.926 ± 0.013 |

Paired Wilcoxon test over the 1,095 image-seed pairs: p = 5.7e-55 (deletion) and 1.7e-47 (insertion).
The classifier is unchanged (accuracy 93.24 ± 1.61). The bypassed network used for the authors' LRP agrees with the
classifier's prediction on 62.1% of the test images.

## Week 7: ablation, robustness and error analysis

To reproduce: run `evaluation/ablation_robustness.ipynb` on Kaggle (GPU T4, Internet On, input: output of the
baseline notebook, version 3), put its output in `logs/week7/`, then run `python evaluation/week7_analysis.py`.

Details in `evaluation/README.md`, raw logs in `logs/week7/`, figures in `figures/`.

- Check: the week 7 run reproduces the weeks 5-6 AUCs exactly (first 32 images of every seed).
- Ablation A1: keeping CBAM without the gate rule (plain LRP) gives deletion 0.568 and insertion 0.660, worse than the
  baseline and, in deletion, worse than a random order. The gate rule is what makes the explanation faithful.
- Robustness: the proposed method stays better with a blurred reference (deletion 0.409 → 0.245, insertion 0.886 →
  0.964) and with 8x8 or 32x32 patches.
- Error analysis: the gain comes from the images where the bypassed network disagrees with the classifier (deletion
  0.602 → 0.277, n = 415); where it agrees, both explanations are nearly as faithful (0.205 → 0.181, n = 680). No gain
  on rust, where the bypassed network agrees 96.3% of the time.

## Reproducing every number

| Step | Where | Command | Writes |
|---|---|---|---|
| 1. Baseline training (3 seeds) | Kaggle, GPU T4, Internet On, input: competition `plant-pathology-2020-fgvc7` | run all cells of `baseline/reproduce_baseline.ipynb` | `logs/baseline/` and the 3 checkpoints |
| 2. Explanations, weeks 5-6 | Kaggle, GPU T4, Internet On, input: output of step 1 | run all cells of `improvement/explain_faithfulness.ipynb` | `logs/improvement/` |
| 3. Ablation and robustness, week 7 | Kaggle, GPU T4, Internet On, input: output of step 1 | run all cells of `evaluation/ablation_robustness.ipynb` | `logs/week7/` |
| 4. Error analysis and figures | any computer, CPU | `python evaluation/week7_analysis.py` | `logs/week7/error_analysis_*.csv`, `logs/week7/week7_gain_by_bypass_agreement.csv`, `figures/` |

Step 4 runs in seconds and only reads the committed logs:

```
pip install -r requirements.txt
python evaluation/week7_analysis.py
```

## Authors

Hani Rouatbi and Mohamed Mohamed Bowba, Master 2 SPI, BRIDGE-AI Smart Agriculture mini-project.
