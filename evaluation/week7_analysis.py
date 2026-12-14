# Week 7 analysis: error analysis, check against weeks 5-6, ablation A1 tests, gain by bypass agreement, figures.
# Inputs: logs/improvement/ (weeks 5-6 run) and logs/week7/ (week 7 run). Outputs: logs/week7/*.csv, figures/*.png
# Run from anywhere: python evaluation/week7_analysis.py
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
W56, W7, FIG = ROOT / "logs" / "improvement", ROOT / "logs" / "week7", ROOT / "figures"
FIG.mkdir(exist_ok=True)
CLASSES = ["healthy", "multiple_diseases", "rust", "scab"]
SEEDS = [0, 1, 2]
w56 = {s: np.load(W56 / f"seed{s}_per_image.npz") for s in SEEDS}
w7 = {s: np.load(W7 / f"seed{s}_week7_per_image.npz") for s in SEEDS}

# 1. Error analysis on the weeks 5-6 run: groups, bootstrap CI, distribution of per-image differences
rows = []
for s in SEEDS:
    y, p = w56[s]["y_true"], w56[s]["pred"]
    for key in ["del", "ins"]:
        b, a = w56[s][f"{key}_auc_baseline_bypass"], w56[s][f"{key}_auc_proposed_gates"]
        for name, mask in [("all", np.ones_like(y, bool)), ("correct", y == p), ("misclassified", y != p)] + \
                          [(f"class={c}", y == i) for i, c in enumerate(CLASSES)]:
            rows.append({"seed": s, "metric": key, "group": name, "n": int(mask.sum()),
                         "baseline_mean": b[mask].mean(), "proposed_mean": a[mask].mean(),
                         "diff_mean": (a - b)[mask].mean(), "diff_median": np.median((a - b)[mask])})
g = pd.DataFrame(rows)
g.to_csv(W7 / "error_analysis_groups_per_seed.csv", index=False)
g.groupby(["metric", "group"]).agg(n_total=("n", "sum"), baseline=("baseline_mean", "mean"),
                                   proposed=("proposed_mean", "mean"), diff_mean=("diff_mean", "mean"),
                                   diff_mean_sd=("diff_mean", "std")).reset_index().to_csv(W7 / "error_analysis_groups.csv", index=False)

rng = np.random.default_rng(0)
B = 10000
ci = []
for key in ["del", "ins"]:
    pooled = []
    for s in SEEDS:
        d = w56[s][f"{key}_auc_proposed_gates"] - w56[s][f"{key}_auc_baseline_bypass"]
        pooled.append(d)
        m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
        ci.append({"metric": key, "seed": s, "n": len(d), "diff_mean": d.mean(), "ci_low": np.quantile(m, 0.025), "ci_high": np.quantile(m, 0.975)})
    d = np.concatenate(pooled)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    ci.append({"metric": key, "seed": "pooled", "n": len(d), "diff_mean": d.mean(), "ci_low": np.quantile(m, 0.025), "ci_high": np.quantile(m, 0.975)})
pd.DataFrame(ci).to_csv(W7 / "error_analysis_bootstrap_ci.csv", index=False)

dist = []
for key in ["del", "ins"]:
    d = np.concatenate([w56[s][f"{key}_auc_proposed_gates"] - w56[s][f"{key}_auc_baseline_bypass"] for s in SEEDS])
    better = d < 0 if key == "del" else d > 0
    dist.append({"metric": key, "n": len(d), "q05": np.quantile(d, .05), "q25": np.quantile(d, .25), "median": np.median(d),
                 "q75": np.quantile(d, .75), "q95": np.quantile(d, .95), "pct_better": 100 * better.mean(),
                 "pct_abs_diff_lt_0.01": 100 * (np.abs(d) < 0.01).mean(),
                 "pct_better_by_0.1": 100 * ((-d if key == "del" else d) > 0.1).mean(),
                 "pct_worse_by_0.1": 100 * ((d if key == "del" else -d) > 0.1).mean()})
pd.DataFrame(dist).to_csv(W7 / "error_analysis_distribution.csv", index=False)

# 2. Check: the week 7 run reproduces the weeks 5-6 run (same labels, predictions, first-batch AUCs)
chk = []
for s in SEEDS:
    assert (w7[s]["y_true"] == w56[s]["y_true"]).all() and (w7[s]["pred"] == w56[s]["pred"]).all()
    for k in ["baseline_bypass", "proposed_gates"]:
        for key in ["del", "ins"]:
            a = w7[s][f"check_{key}_{k}"]
            chk.append({"seed": s, "method": k, "metric": key, "n": len(a),
                        "max_abs_diff": float(np.abs(a - w56[s][f"{key}_auc_{k}"][:len(a)]).max())})
pd.DataFrame(chk).to_csv(W7 / "week7_check_vs_weeks56.csv", index=False)

# 3. Ablation A1: plain LRP through the full network vs the gate rule, the baseline and a random order
a1 = []
for key in ["del", "ins"]:
    nai = np.concatenate([w7[s][f"{key}_auc_A1_naive"] for s in SEEDS])
    for ref in ["proposed_gates", "baseline_bypass", "random"]:
        r = np.concatenate([w56[s][f"{key}_auc_{ref}"] for s in SEEDS])
        better = nai < r if key == "del" else nai > r
        a1.append({"metric": key, "naive_mean": nai.mean(), "compared_to": ref, "ref_mean": r.mean(),
                   "mean_diff_naive_minus_ref": (nai - r).mean(), "naive_better_%": 100 * better.mean(),
                   "p_value": wilcoxon(nai, r).pvalue})
pd.DataFrame(a1).to_csv(W7 / "week7_ablation_A1_tests.csv", index=False)

# 4. Gain by agreement of the bypassed network with the classifier
ag = []
pooled = {"del": {True: [], False: []}, "ins": {True: [], False: []}}
for s in SEEDS:
    agree = w7[s]["pred_bypass"] == w7[s]["pred"]
    for key in ["del", "ins"]:
        d = w56[s][f"{key}_auc_proposed_gates"] - w56[s][f"{key}_auc_baseline_bypass"]
        for v in [True, False]:
            pooled[key][v].append(d[agree == v])
        ag.append({"seed": s, "metric": key, "n_agree": int(agree.sum()), "n_disagree": int((~agree).sum()),
                   "diff_mean_agree": d[agree].mean(), "diff_mean_disagree": d[~agree].mean(),
                   "p_mannwhitney": mannwhitneyu(d[agree], d[~agree]).pvalue})
for key in ["del", "ins"]:
    a, b = np.concatenate(pooled[key][True]), np.concatenate(pooled[key][False])
    ag.append({"seed": "pooled", "metric": key, "n_agree": len(a), "n_disagree": len(b), "diff_mean_agree": a.mean(),
               "diff_mean_disagree": b.mean(), "p_mannwhitney": mannwhitneyu(a, b).pvalue})
pd.DataFrame(ag).to_csv(W7 / "week7_gain_by_bypass_agreement.csv", index=False)

# 5. Figures (plain matplotlib; the PNGs in figures/ were drawn with the same data and steps)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
METH = ["random", "as_published", "baseline_bypass", "proposed_gates"]
NAMES = {"random": "Random order", "as_published": "Authors, as published", "baseline_bypass": "Baseline (bypass)", "proposed_gates": "Proposed (gate rule)"}
COL = {"random": "#bdbdbd", "as_published": "#9ecae1", "baseline_bypass": "#4292c6", "proposed_gates": "#d95f02"}

# Methods: fig_faithfulness_curves.png
# 1. Per test image, the probability of the explained class (the classifier's prediction) after removing (deletion) or adding (insertion) 16x16 patches in the order given by each explanation, 4 patches per step, removed patches set to the ImageNet mean colour.
# 2. Curves of the three trained classifiers (seeds 0, 1, 2) and their 365 test images each are pooled.
# 3. Lines are the mean over images; bands are the 95% normal-approximation interval of that mean (1.96 standard errors).
x = np.linspace(0, 1, 50)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, key, title, cue, loc in [(axes[0], "del", "Deletion: proposed order drops fastest", "↓ lower = better", (0.98, 0.95)),
                                 (axes[1], "ins", "Insertion: proposed order rises fastest", "↑ higher = better", (0.98, 0.05))]:
    for k in METH:
        c = np.concatenate([w56[s][f"{key}_curve_{k}"] for s in SEEDS])
        mu, se = c.mean(0), c.std(0, ddof=1) / np.sqrt(len(c))
        ax.fill_between(x, mu - 1.96 * se, mu + 1.96 * se, color=COL[k], alpha=0.25, lw=0)
        ax.plot(x, mu, color=COL[k], lw=2.0 if k == "proposed_gates" else 1.2, label=NAMES[k])
    ax.set_xlabel("Fraction of patches"); ax.set_ylabel("p(explained class)")
    ax.set_title(title); ax.set_ylim(0, 1.02); ax.margins(x=0.02)
    ax.text(*loc, cue, transform=ax.transAxes, ha="right", va="top" if loc[1] > 0.5 else "bottom", color="#888888", fontsize=8)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.subplots_adjust(bottom=0.27, wspace=0.3)
for ax, letter in zip(axes, "ab"):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig(FIG / "fig_faithfulness_curves.png"); plt.close(fig)

# Methods: fig_gain_breakdown.png
# 1. Per test image and seed, the faithfulness gain of the proposed method over the baseline: baseline minus proposed deletion AUC, and proposed minus baseline insertion AUC (positive = proposed better).
# 2. Images of the three seeds are pooled (1,095 image-seed pairs) and grouped by true class (a) or by whether the bypassed network predicts the same class as the classifier (b).
# 3. Points are group means; error bars are 95% bootstrap intervals (10,000 resamples of images within the group, numpy default generator seeded 0).
rng = np.random.default_rng(0)


def boot(d):
    m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean(), np.quantile(m, .025), np.quantile(m, .975)


y = np.concatenate([w56[s]["y_true"] for s in SEEDS])
agree = np.concatenate([w7[s]["pred_bypass"] == w7[s]["pred"] for s in SEEDS])
gain = {"Deletion": np.concatenate([w56[s]["del_auc_baseline_bypass"] - w56[s]["del_auc_proposed_gates"] for s in SEEDS]),
        "Insertion": np.concatenate([w56[s]["ins_auc_proposed_gates"] - w56[s]["ins_auc_baseline_bypass"] for s in SEEDS])}
MC = {"Deletion": "#1b7837", "Insertion": "#762a83"}
groups_a = [(f"{c.replace('multiple_diseases', 'multiple')}\n(n={int((y == i).sum())})", y == i) for i, c in enumerate(CLASSES)]
groups_b = [(f"agrees\n(n={int(agree.sum())})", agree), (f"disagrees\n(n={int((~agree).sum())})", ~agree)]
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [2, 1.1]})
for ax, groups, title in [(axes[0], groups_a, "No gain for rust only"), (axes[1], groups_b, "Gain where bypass disagrees")]:
    for gi, (lab, mask) in enumerate(groups):
        for off, (mname, d) in zip([-0.12, 0.12], gain.items()):
            m, lo, hi = boot(d[mask])
            ax.errorbar(gi + off, m, yerr=[[m - lo], [hi - m]], fmt="o", color=MC[mname], ms=4, capsize=2, lw=1,
                        label=mname if gi == 0 else None)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups])
    ax.set_title(title); ax.set_xlim(-0.5, len(groups) - 0.5); ax.set_ylim(-0.05, 0.38)
axes[0].set_ylabel("AUC gain over baseline"); axes[0].set_xlabel("True class")
axes[1].set_xlabel("Bypass prediction vs classifier")
axes[0].legend(loc="upper right")
axes[0].text(0.02, 0.95, "↑ higher = better", transform=axes[0].transAxes, va="top", color="#888888", fontsize=8)
fig.subplots_adjust(wspace=0.35)
for ax, letter in zip(axes, "ab"):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)
fig.savefig(FIG / "fig_gain_breakdown.png"); plt.close(fig)

# Methods: fig_examples.png
# 1. First test image of each true class (no selection), explained for the class predicted by the seed-0 classifier.
# 2. Columns: the input image, then the LRP relevance (EpsilonPlusFlat composite, summed over colour channels) from the authors' pipeline as published, from the baseline bypass with the classifier's preprocessing, and from the proposed gate rule.
# 3. Each map uses a symmetric scale set by its own largest absolute value; red = positive relevance, blue = negative.
ex = np.load(W56 / "examples_seed0.npz", allow_pickle=True)["examples"]
cols = [("as_published", "Authors, as published"), ("baseline_bypass", "Baseline (bypass)"), ("proposed_gates", "Proposed (gate rule)")]
fig, axes = plt.subplots(len(ex), 4, figsize=(7.2, 7.4))
for r, e in enumerate(ex):
    axes[r, 0].imshow(np.clip(np.transpose(e["image"], (1, 2, 0)), 0, 1))
    wrong = e["label"] != e["pred"]
    axes[r, 0].set_title(f"true {CLASSES[e['label']]}\npredicted {CLASSES[e['pred']]}" + ("  (wrong)" if wrong else ""),
                         fontsize=8, color="#b2182b" if wrong else "black")
    for c, (k, name) in enumerate(cols, start=1):
        hm = e[k]; lim = np.abs(hm).max() + 1e-12
        axes[r, c].imshow(hm, cmap="bwr", vmin=-lim, vmax=lim)
        if r == 0:
            axes[r, c].set_title(name)
for a in axes.ravel():
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
fig.subplots_adjust(wspace=0.05, hspace=0.35)
fig.savefig(FIG / "fig_examples.png", dpi=200); plt.close(fig)
print("done:", sorted(p.name for p in W7.glob("*.csv")), sorted(p.name for p in FIG.glob("*.png")))
