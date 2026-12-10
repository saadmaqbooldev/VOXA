# Ensemble results

**Revised 2026-12-10 for `bundle_v3`.** Everything below the "Superseded" rule was
measured on the EMBER malicious/benign *proxy* label and is kept because the Phase 5-9
reports cite it. The current numbers are in this section, measured on the ransomware
label by `python -m training.research.stage_c` and `python -m training.research.stage_d`.

## Current: the ransomware label (`bundle_v3`)

Table: 343,755 rows (8,462 ransomware), 14 families. Random split, seed 0, test set
scored once and used for no choice. Ensemble fitting on 17,188 rows (423 positives),
threshold tuning on a disjoint 17,188 rows (430 positives).

| model / strategy | threshold | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | 0.5000 | 0.9628 | 0.9825 | **0.9726** | 0.00043 | 0.9973 | 0.9865 |
| tabnet | 0.5000 | 0.8819 | 0.9540 | 0.9165 | 0.00107 | 0.9961 | 0.9563 |
| `average` | 0.5000 | 0.9403 | 0.9900 | 0.9646 | 0.00024 | 0.9985 | 0.9864 |
| `weighted` (w=0.95) **(selected)** | 0.5000 | 0.9622 | 0.9825 | 0.9722 | 0.00043 | **0.9986** | **0.9888** |
| `stacking` | 0.5000 | 0.9681 | 0.8845 | 0.9244 | 0.00319 | 0.9985 | 0.9868 |

Weight selection: **0.95**, chosen by average precision on the ensemble-fitting half,
with 1 of 21 candidate weights tied (the tie broken toward 0.5). Stacking meta-model:
`xgboost +10.008`, `tabnet +8.572`, intercept `-3.508`.

### The headline result reverses the one below it

By test PR-AUC the best single model is xgboost at 0.9865; `weighted` reaches 0.9888 and
`stacking` 0.9868, so both beat it, while `average` (0.9864) does not.

**But the ensemble does not beat XGBoost where it is actually deployed.** At the shipped
threshold XGBoost's F1 is **0.9726** against the weighted ensemble's **0.9722**, on an
identical FPR of 0.00043. Stage D tested this across 20 runs (4 scenarios x 5 seeds) with
McNemar's test and bootstrap F1 confidence intervals, and found **no statistically
defensible F1 gain for any ensemble**: most runs report `p=1` with zero discordant pairs,
and where the interval excludes zero it is sometimes *negative* (random seed 2: -0.0018,
95% CI [-0.0037, -0.0003]; temporal seed 4: -0.0045, [-0.0075, -0.0016]).

The honest statement is therefore: **the ensemble improves ranking, not thresholded
classification.** That is still worth shipping, because ranking is what the calibrated
score, the confidence shown in the interface and any abstain band depend on — but
"the ensemble beats the better single model" must not be written without this caveat.
`models/bundle_v3.json` records it in the manifest's own caveat field.

### Across all four split scenarios (Stage D, 5 seeds each)

PR-AUC, mean +/- standard deviation:

| system | random | temporal | unseen-family | family-disjoint |
| --- | --- | --- | --- | --- |
| xgboost | 0.9859 +/- 0.0032 | 0.8973 +/- 0.0147 | 0.5063 +/- 0.0102 | 0.1780 +/- 0.0684 |
| tabnet | 0.9591 +/- 0.0044 | 0.8075 +/- 0.0477 | 0.4114 +/- 0.0515 | 0.1049 +/- 0.0509 |
| `average` | 0.9865 +/- 0.0011 | 0.9163 +/- 0.0116 | 0.5300 +/- 0.0315 | 0.1818 +/- 0.1018 |
| `weighted` | **0.9887 +/- 0.0013** | **0.9304 +/- 0.0106** | **0.5349 +/- 0.0169** | **0.1905 +/- 0.0973** |
| `stacking` | 0.9877 +/- 0.0009 | 0.9243 +/- 0.0108 | 0.5342 +/- 0.0291 | 0.1827 +/- 0.1020 |

`weighted` wins PR-AUC in every scenario, which is why it remains selected.

### `stacking` is disqualified on false-positive rate, not on PR-AUC

| scenario | `stacking` FPR | charter cap |
| --- | --- | --- |
| random | 0.0013 +/- 0.0011 | 0.02 |
| temporal | 0.0047 +/- 0.0017 | 0.02 |
| unseen-family | 0.0006 +/- 0.0002 | 0.02 |
| **family-disjoint** | **0.1016 +/- 0.0773** | **0.02** |

On family-disjoint splits stacking flags **a tenth of all benign files**, with individual
seeds at 0.2127 (seed 1) and 0.1457 (seed 2) — five to ten times the charter's 2% cap. It
buys its recall by lowering the bar for everything, and it wins PR-AUC while doing it.
That is precisely why a threshold-free metric must not be the sole selection criterion,
and it is the reason stacking is excluded even though it beats the best single model on
PR-AUC.

### Deployed configuration

`python -m training.research.export_bundle` trained the shipped bundle on 206,253 rows and
fixed the threshold at **0.5000** (verified on the threshold-tuning half; validation FPR
0.00024 against a 0.001 target). Test-set result for the shipped artifacts:

| system | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | 0.9622 | 0.9825 | 0.9722 | 0.00043 | 0.9986 | 0.9888 |
| xgboost alone | 0.9628 | 0.9825 | 0.9726 | 0.00043 | 0.9973 | 0.9865 |
| tabnet alone | 0.8819 | 0.9540 | 0.9165 | 0.00107 | 0.9961 | 0.9563 |

Read `docs/limitations.md` §4 before quoting any of this: these are random-split numbers,
and the family-disjoint column above is the one that describes a novel family.

---

## Superseded: the EMBER malicious/benign proxy label (`bundle_v1`)

**Kept for traceability. The conclusion at the end of this section — "the ensemble beats
the better single model" — was measured on the proxy label and does not survive the move
to the ransomware label; see above.**

Per roadmap Chunk 5.1. Generated by `python -m training.models.train_ensemble`.

**Scope.** EMBER malicious/benign proxy features, not BODMAS ransomware -- same documented gap as `docs/xgboost_results.md`, `docs/tabnet_training.md` and `docs/model_evaluation.md`.

**Stacking deviation, stated plainly**: the stacking meta-model is fit on the validation split's calibrated probabilities, not true cross-validated out-of-fold predictions from Chunk 3.1's CV folds -- see this module's docstring for why. Both base models were fit on train only, so validation is still legitimately held-out for them.

## Strategy comparison (task 2, validation split)

| Strategy | Validation ROC-AUC | Validation FNR |
| --- | --- | --- |
| `average` | 0.9802 | 0.0893 |
| `weighted` **(selected)** | 0.9814 | 0.0760 |
| `stacking` | 0.9811 | 0.0733 |

Selected strategy: **weighted** (ROC-AUC primary, false-negative rate as tie-breaker).
Tuned weight (XGBoost side): 0.75

## Ensemble threshold (task 3)

Tuned on validation for max FPR 0.02: threshold=0.7358, val FPR=0.0200, val TPR=0.8493, target met: True.

## Model disagreement (task 4, test split)

159/1500 test rows (0.1060) have |XGBoost proba - TabNet proba| > 0.3 -- surfaced here rather than hidden behind the combined ensemble number. A per-scan 'models disagree' flag (`voxa.core.ensemble.is_disagreement`) is available to the UI for exactly this reason.

## XGBoost vs TabNet vs Ensemble (task 6, test split, each model's own tuned threshold)

| Metric | XGBoost | TabNet | Ensemble |
| --- | --- | --- | --- |
| `accuracy` | 0.8827 | 0.8833 | 0.9140 |
| `precision` | 0.9931 | 0.9752 | 0.9829 |
| `recall` | 0.7707 | 0.7867 | 0.8427 |
| `f1` | 0.8679 | 0.8708 | 0.9074 |
| `roc_auc` | 0.9778 | 0.9574 | 0.9782 |
| `false_positive_rate` | 0.0053 | 0.0200 | 0.0147 |

**Result: the ensemble beats the better single model** on test ROC-AUC (0.9782 vs best single-model 0.9778). Reported as-is per the roadmap's own validation criterion: an accurate negative result is a legitimate and defensible finding here, not a failure to hide.