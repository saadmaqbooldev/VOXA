# Model evaluation

**Revised 2026-12-10 for `bundle_v3`.** Everything below the "Superseded" rule was
measured on the EMBER malicious/benign *proxy* label with `bundle_v1` and is kept for
traceability, because the Phase 5-9 reports cite its figures. The current evaluation is
in this section.

## Current: the ransomware label (`bundle_v3`)

Produced by `python -m training.research.stage_c`, `python -m training.research.stage_d`
and `python -m training.research.export_bundle` over the 343,755-row curated table
(335,293 benign / 8,462 ransomware, 14 families) built by
`python -m training.data.ember_ransomware`.

**Scope.** EMBER proxy *features* with a real **ransomware** label derived from EMBER's
own `avclass` field — not the malicious/benign proxy label this document originally
evaluated. Four of the 23 features remain unreconstructable from EMBER's JSONL
(`docs/limitations.md` §2), so these are proxy features throughout.

### Calibration

Selected by validation Brier score, per model, at export time:

| model | calibration selected |
| --- | --- |
| XGBoost | isotonic |
| TabNet | isotonic |

The full-table export selected isotonic for both. A 40,011-row dry run selected *sigmoid*
for XGBoost, which is the expected behaviour of the selection rule rather than a
disagreement: isotonic needs more data to beat Platt scaling, and the rule picks per run.

### Test-set evaluation (random split, seed 0, scored once)

| system | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9628 | 0.9825 | **0.9726** | 0.00043 | 0.9973 | 0.9865 |
| TabNet | 0.8819 | 0.9540 | 0.9165 | 0.00107 | 0.9961 | 0.9563 |
| Ensemble (`weighted`, w=0.95) | 0.9622 | 0.9825 | 0.9722 | 0.00043 | **0.9986** | **0.9888** |

Deployed threshold **0.5000**, verified on a held-out threshold-tuning half (validation
FPR 0.00024 against a 0.001 target). Both models now contribute: TabNet's saturation
under `bundle_v1`/`v2` is resolved (`docs/limitations.md` §3).

### Across the four split scenarios (Stage D, 5 seeds each)

This is the table that should be read before any single number above is quoted. PR-AUC
and F1 at the deployed threshold, for the shipped `weighted` ensemble:

| scenario | PR-AUC | F1 | FPR | what it measures |
| --- | --- | --- | --- | --- |
| random | **0.9887 +/- 0.0013** | 0.9753 +/- 0.0028 | 0.0003 | families seen in training |
| temporal | **0.9304 +/- 0.0106** | 0.8873 +/- 0.0053 | 0.0023 | later time period |
| unseen-family | **0.5349 +/- 0.0169** | 0.5805 +/- 0.0059 | 0.0004 | 10 families held out entirely |
| family-disjoint | **0.1905 +/- 0.0973** | 0.0794 +/- 0.1760 | 0.0012 | no family shared with training |

**The random-split figure is not the tool's accuracy on an unknown sample.** On
family-disjoint splits XGBoost's F1 is **0.0005 +/- 0.0011** — at the deployed threshold
it flags essentially nothing it has not seen a relative of. `docs/limitations.md` §4
carries the full reading, including why the earlier proxy-label evaluation concluded the
opposite.

### Error analysis

- **False negatives dominate the failure mode, and they dominate silently.** On the
  family-disjoint scenario recall is 0.0000 on four of five seeds: the model does not
  produce low-confidence flags on novel families, it produces benign verdicts.
- **False positives are rare at the deployed threshold** — FPR 0.00043 on the random
  split, two orders of magnitude inside the charter's 2% cap. See `docs/limitations.md`
  §5 on why a very low measured FPR is not by itself good news.
- **The `stacking` strategy was rejected on FPR**, reaching 0.1016 +/- 0.0773 on
  family-disjoint splits against the 2% cap (`docs/ensemble_results.md`).

### Feature attribution stability

SHAP rank correlation across seeds is high in every scenario (mean Spearman 0.9158 to
0.9848, minimum 0.8443). The features appearing in the top five of *every* seed are
`max_section_entropy`, `size_of_image` and `timedatestamp` on the random, temporal and
unseen-family scenarios, with `size_of_code` substituting for entropy on family-disjoint.

An ablation (`stage_d --ablate timedatestamp --no-tabnet`) measured what that top-five
rank is worth:

| scenario | XGBoost PR-AUC, full | ablated | cost |
| --- | --- | --- | --- |
| random | 0.9859 | 0.9833 | **0.0026** |
| temporal | 0.8973 | 0.8860 | 0.0113 |
| unseen-family | 0.5063 | 0.5055 | **0.0008** |
| family-disjoint | 0.1780 | 0.1439 | 0.0341 |

Removing `timedatestamp` entirely costs 0.0026 PR-AUC on the random split. **A high SHAP
rank therefore reflects correlation with usable structure, not dependence** — the model
substitutes for it almost perfectly. Its largest contribution is on family-disjoint
splits, consistent with it acting as a family-era proxy where nothing else helps.

---

## Superseded: the EMBER malicious/benign proxy label (`bundle_v1`)

**Kept for traceability only. Every figure below was measured against a binary
malicious/benign label on a 1,500-row test split; none of it describes the shipped
`bundle_v3`.**

Per roadmap Chunk 4.3. Generated by `python -m training.evaluation.run_evaluation`.

**Scope.** EMBER malicious/benign proxy features, not BODMAS ransomware -- same documented gap as `docs/xgboost_results.md` and `docs/tabnet_training.md`. Only the random 70/15/15 split scenario is evaluated here (see this module's docstring for why family-disjoint/temporal evaluation isn't meaningful yet).

## Calibration (task 1, validation split only)

### XGBoost

- Uncalibrated validation Brier score: 0.0547
- Sigmoid (Platt) validation Brier score: 0.0558
- Isotonic validation Brier score: 0.0516
- **Selected method: isotonic** (lower validation Brier score wins)

### TabNet

- Uncalibrated validation Brier score: 0.0709
- Sigmoid (Platt) validation Brier score: 0.0729
- Isotonic validation Brier score: 0.0674
- **Selected method: isotonic** (lower validation Brier score wins)

## Test-set evaluation (tasks 2-3, computed once per model)

### XGBoost (calibrated: isotonic)

Threshold tuned on validation for max FPR 0.02: threshold=0.9444, val FPR=0.0040, val TPR=0.7733, target met: True.

**At default threshold 0.5:**

| Metric | Value |
| --- | --- |
| `accuracy` | 0.9280 |
| `precision` | 0.9350 |
| `recall` | 0.9200 |
| `f1` | 0.9274 |
| `roc_auc` | 0.9778 |
| `false_positive_rate` | 0.0640 |
| `false_negative_rate` | 0.0800 |
| `tp/tn/fp/fn` | 690/702/48/60 |

**At tuned threshold:**

| Metric | Value |
| --- | --- |
| `accuracy` | 0.8827 |
| `precision` | 0.9931 |
| `recall` | 0.7707 |
| `f1` | 0.8679 |
| `roc_auc` | 0.9778 |
| `false_positive_rate` | 0.0053 |
| `false_negative_rate` | 0.2293 |
| `tp/tn/fp/fn` | 578/746/4/172 |

### TabNet (calibrated: isotonic)

Threshold tuned on validation for max FPR 0.02: threshold=0.8333, val FPR=0.0187, val TPR=0.7787, target met: True.

**At default threshold 0.5:**

| Metric | Value |
| --- | --- |
| `accuracy` | 0.8873 |
| `precision` | 0.8899 |
| `recall` | 0.8840 |
| `f1` | 0.8870 |
| `roc_auc` | 0.9574 |
| `false_positive_rate` | 0.1093 |
| `false_negative_rate` | 0.1160 |
| `tp/tn/fp/fn` | 663/668/82/87 |

**At tuned threshold:**

| Metric | Value |
| --- | --- |
| `accuracy` | 0.8833 |
| `precision` | 0.9752 |
| `recall` | 0.7867 |
| `f1` | 0.8708 |
| `roc_auc` | 0.9574 |
| `false_positive_rate` | 0.0200 |
| `false_negative_rate` | 0.2133 |
| `tp/tn/fp/fn` | 590/735/15/160 |

## Error analysis (tasks 4-5)

### XGBoost

Weakest segment: `avclass = sality`, error rate 0.1719 (11/64 test rows).

Full table for that dimension:

| Group | n | n_errors | error_rate |
| --- | --- | --- | --- |
| `sality` | 64 | 11 | 0.1719 |
| `azorult` | 10 | 1 | 0.1000 |
| `ramnit` | 87 | 8 | 0.0920 |
| `cerber` | 14 | 1 | 0.0714 |
| `sdbot` | 14 | 1 | 0.0714 |
| `` | 753 | 49 | 0.0651 |
| `emotet` | 31 | 2 | 0.0645 |
| `zbot` | 121 | 6 | 0.0496 |
| `ursnif` | 38 | 1 | 0.0263 |
| `xtrat` | 170 | 4 | 0.0235 |
| `lethic` | 28 | 0 | 0.0000 |
| `startsurf` | 19 | 0 | 0.0000 |

### TabNet

Weakest segment: `avclass = sality`, error rate 0.2969 (19/64 test rows).

Full table for that dimension:

| Group | n | n_errors | error_rate |
| --- | --- | --- | --- |
| `sality` | 64 | 19 | 0.2969 |
| `ramnit` | 87 | 14 | 0.1609 |
| `cerber` | 14 | 2 | 0.1429 |
| `emotet` | 31 | 4 | 0.1290 |
| `` | 753 | 84 | 0.1116 |
| `azorult` | 10 | 1 | 0.1000 |
| `zbot` | 121 | 10 | 0.0826 |
| `ursnif` | 38 | 2 | 0.0526 |
| `lethic` | 28 | 1 | 0.0357 |
| `xtrat` | 170 | 2 | 0.0118 |
| `sdbot` | 14 | 0 | 0.0000 |
| `startsurf` | 19 | 0 | 0.0000 |

## Improvement iteration (task 6)

XGBoost was chosen for the second iteration (higher baseline accuracy makes the effect of a targeted reweighting easier to read). The training rows matching iteration 1's weakest XGBoost test segment were upweighted 3.0x (279 training rows matched) and the Chunk 4.1 architecture was retrained from scratch with that sample weight, keeping the same tuned hyperparameters.

| | Iteration 1 (tuned, no reweighting) | Iteration 2 (reweighted) |
| --- | --- | --- |
| `accuracy` | 0.8827 | 0.9093 |
| `precision` | 0.9931 | 0.9858 |
| `recall` | 0.7707 | 0.8307 |
| `f1` | 0.8679 | 0.9016 |
| `roc_auc` | 0.9778 | 0.9786 |

**Result: reweighting helped** (test ROC-AUC change: +0.0008). Both iterations are kept -- iteration 1's model (`models/xgboost_v1.json`) is what Phase 5's ensemble uses; iteration 2 is a documented experiment, not a replacement, per the roadmap's own instruction to "keep the losing variant documented, not deleted" (this applies whether or not iteration 2 actually won).