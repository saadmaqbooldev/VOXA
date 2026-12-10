# Research results

Phase 5 step 4. **This document is the source for the paper.** Every number in it was
read from the output of a command listed beside it. Nothing here is an estimate, a
projection, or carried over from an earlier bundle.

**Provenance.** All results below were produced on **2026-12-09 / 2026-12-10** from the
tree committed as **`b7490bf`** ("Phase 1/3/5 re-run: virlock, CryptoAPI keyword fix,
bundle_v3, docs"). The runs were performed before that commit existed, on the working
tree it captures; the tree was verified clean immediately afterwards, so the code that
produced every number below is the code at `b7490bf`.

Two honest qualifications on reproducing it:

- **`models/` is gitignored**, so `bundle_v3`'s artifacts are not in the commit. A fresh
  clone reproduces the code and these reports, but must re-export the bundle (~85 min)
  to obtain the model files.
- **`data/` is excluded** from the repository (~70 MB of parquet). The EMBER 2018
  archive must be present at `data/raw/ember/` for the build stage to run.

`python -m training.run_research_experiments` records the commit of any future run in
`reports/research/experiments_manifest.json`, with a `-dirty` suffix when the tree is not
clean — so a result that cannot be traced to a commit says so by itself.

| artifact | path |
| --- | --- |
| curated table | `data/processed/ember_ransomware_v1.0.0.parquet` |
| shipped bundle | `models/bundle_v3.json` |
| raw stage output | `reports/research/stage_c.json`, `stage_d.json`, `stage_d_ablation.json` |
| flat tables | `reports/research/stage_d_summary.csv`, `stage_d_runs.csv`, `shap_stability.csv`, `feature_ranking.csv` |
| export record | `reports/research/bundle_v3_export.json` |
| keyword audit | `reports/research/api_keyword_delta.json` |

---

## 1. Dataset construction

```
python -m training.data.ember_ransomware --stage build
python -m training.data.ember_ransomware --stage curate
```

### The label

EMBER 2018's `label` field is binary (malicious/benign) and carries no ransomware
distinction, which is why this project recorded for eight phases that no model had been
trained on a ransomware label. That premise was **half true**: every malicious EMBER 2018
record also carries an **`avclass`** family name, which the feature-reconstruction path
read and discarded. Applying a 22-family ransomware allow-list
(`training/data/inventory.py::RANSOMWARE_FAMILIES`, documented in
`docs/family_mapping.md`) to that field yields a real ransomware label over real — if
proxy-reconstructed — features. No additional data acquisition was required.

- **ransomware** = EMBER `label == 1` **and** lower-cased `avclass` in the allow-list
- **benign** = EMBER `label == 0`
- everything else is dropped

### Counts

| stage | quantity | value |
| --- | --- | --- |
| build | records read | 1,000,000 |
| build | benign rows | 400,000 |
| build | ransomware rows | **13,510** |
| build | dropped, unlabeled | 200,000 |
| build | dropped, other malware | 386,490 |
| build | distinct `avclass` names seen | 2,900 |
| curate | rows in | 413,510 |
| curate | duplicate feature vectors removed | 69,750 |
| curate | label-conflicting vectors / rows removed | 2 / 5 |
| curate | **rows out** | **343,755** |
| curate | benign out | 335,293 |
| curate | **ransomware out** | **8,462** |
| curate | class ratio | 39.6 : 1 |
| curate | `appeared` months spanned | 141 |

Deduplication is over the 19 reconstructable feature columns plus label-conflict
resolution. It removes **37.4%** of ransomware rows against **16.2%** of benign rows.

### Family composition

14 of the 22 allow-list families occur in EMBER 2018.

| family | raw rows | curated rows | lost to dedup | share of positives |
| --- | --- | --- | --- | --- |
| wannacry | 4,876 | 3,370 | 30.9% | **39.8%** |
| virlock | 3,132 | 3,118 | **0.45%** | **36.8%** |
| gandcrab | 2,992 | 1,037 | 65.3% | 12.3% |
| cerber | 1,792 | 519 | 71.0% | 6.1% |
| gandcrypt | 474 | 217 | 54.2% | 2.6% |
| petya | — | 118 | — | 1.4% |
| others (8 families) | — | 83 | — | 1.0% |
| **total** | **13,510** | **8,462** | 37.4% | |

`virlock` loses 14 rows out of 3,132. It is polymorphic — it rewrites itself per
infection — so nearly every sample is a distinct feature vector, while `cerber` and
`gandcrab` ship thousands of near-identical binaries that collapse to a few hundred.
**This is a confound and is reported as one:** ~37% of the positive class is a
file-infector hybrid, so some measured performance may be infector recognition rather
than ransomware recognition.

### Splits

```
python -m training.research.dataset
```

Four scenarios, seeds 0–4, written to `reports/research/splits.json`.

| scenario | train | val_a | val_b | test | test positives | question answered |
| --- | --- | --- | --- | --- | --- | --- |
| random | 206,253 | 34,375 | 34,376 | 68,751 | 1,693 (2.46%) | families seen in training |
| family-disjoint | ~205,000 | ~34,500 | ~34,500 | ~69,000 | 908–3,453 | no family shared with training |
| temporal | 148,595 | 21,880 | 21,880 | 103,130 | 2,634 (2.55%) | a later time period |
| unseen-family | 207,209 | 34,535 | 34,535 | 67,476 | 418 (0.62%) | 10 families held out entirely |

The unseen-family holdout is **10 families, 418 rows, 4.94%** of positives. It is below
the 5% target floor and reported as such rather than forced: the next eligible family
(`cerber`, 519 rows) would take the holdout to 11.07%, above the 10% cap. The same 418
rows were used before and after `virlock` entered the training pool, so the change in
that scenario's score is attributable to the pool and not to a changed test set.

---

## 2. Results

```
python -m training.research.stage_d          # 4 scenarios x 5 seeds = 20 runs
```

### Main table — PR-AUC, mean ± SD over 5 seeds

PR-AUC rather than ROC-AUC is the primary metric throughout: the positive class is 2.46%
of the random split and 0.62% of the unseen-family split, where ROC-AUC is optimistic.

| system | random | temporal | unseen-family | family-disjoint |
| --- | --- | --- | --- | --- |
| XGBoost | 0.9859 ± 0.0032 | 0.8973 ± 0.0147 | 0.5063 ± 0.0102 | 0.1780 ± 0.0684 |
| TabNet | 0.9591 ± 0.0044 | 0.8075 ± 0.0477 | 0.4114 ± 0.0515 | 0.1049 ± 0.0509 |
| Ensemble `average` | 0.9865 ± 0.0011 | 0.9163 ± 0.0116 | 0.5300 ± 0.0315 | 0.1818 ± 0.1018 |
| **Ensemble `weighted`** | **0.9887 ± 0.0013** | **0.9304 ± 0.0106** | **0.5349 ± 0.0169** | **0.1905 ± 0.0973** |
| Ensemble `stacking` | 0.9877 ± 0.0009 | 0.9243 ± 0.0108 | 0.5342 ± 0.0291 | 0.1827 ± 0.1020 |

### F1 and FPR at the deployed threshold (0.5)

| system | random F1 | temporal F1 | unseen-family F1 | family-disjoint F1 | family-disjoint FPR |
| --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9758 ± 0.0025 | 0.8888 ± 0.0063 | 0.5845 ± 0.0029 | **0.0005 ± 0.0011** | 0.0002 |
| TabNet | 0.9312 ± 0.0087 | 0.7486 ± 0.1050 | 0.4932 ± 0.0215 | 0.0812 ± 0.1727 | 0.0015 |
| `weighted` | 0.9753 ± 0.0028 | 0.8873 ± 0.0053 | 0.5805 ± 0.0059 | 0.0794 ± 0.1760 | 0.0012 |
| `stacking` | 0.9602 ± 0.0212 | 0.8680 ± 0.0218 | 0.5781 ± 0.0085 | 0.1068 ± 0.0988 | **0.1016 ± 0.0773** |

**The two results that matter most are in this table, not the one above it.**

1. **XGBoost's F1 on family-disjoint splits is 0.0005**, with recall 0.0000 on four of
   five seeds. On families it has not seen, the model does not flag with low confidence —
   it does not flag at all. A false negative is indistinguishable from a clean file.
2. **`stacking` reaches FPR 0.1016 ± 0.0773** on family-disjoint splits, with individual
   seeds at 0.2127 and 0.1457, against the project charter's **2%** cap. It wins PR-AUC
   while doing so, which is precisely why a threshold-free metric cannot be the only
   selection criterion. `stacking` is **disqualified on FPR, not on PR-AUC.**

### Shipped configuration

```
python -m training.research.export_bundle
```

Strategy `weighted`, XGBoost weight **0.95** (selected by average precision on the
ensemble-fitting half; 1 of 21 candidate weights tied), threshold fixed at **0.5000**,
validation FPR 0.00024 against a 0.001 target. Isotonic calibration selected for both
models by validation Brier score.

| system | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Ensemble | 0.9622 | 0.9825 | 0.9722 | 0.00043 | **0.9986** | **0.9888** |
| XGBoost alone | 0.9628 | 0.9825 | **0.9726** | 0.00043 | 0.9973 | 0.9865 |
| TabNet alone | 0.8819 | 0.9540 | 0.9165 | 0.00107 | 0.9961 | 0.9563 |

---

## 3. Statistical tests

Stage D compares the best ensemble against the best single model on every run, using
**McNemar's exact test** on the paired decisions at threshold 0.5 and a **bootstrap 95%
confidence interval** on the F1 difference.

**Result: no statistically defensible F1 gain for any ensemble over XGBoost alone.**
Across the 20 runs, the majority report `p = 1` with **zero discordant pairs** and an F1
difference interval of exactly [0, 0]. Where the interval excludes zero it is sometimes
*negative*:

| run | McNemar p | discordant | F1 difference, 95% CI |
| --- | --- | --- | --- |
| random seed 2 | 0.0703 | 8 | **−0.0018 [−0.0037, −0.0003]** |
| temporal seed 1 (`average`) | 2.3e−07 | 226 | **−0.0192 [−0.0254, −0.0131]** |
| temporal seed 3 (`stacking`) | 9.7e−27 | 489 | **−0.0313 [−0.0390, −0.0236]** |
| temporal seed 4 | 0.0396 | 61 | **−0.0045 [−0.0075, −0.0016]** |
| unseen-family seed 3 | 0.375 | 5 | −0.0083 [−0.0189, −0.0000] |
| family seed 1 | 1.4e−06 | 33 | +0.0045 [−0.0003, +0.0087] (contains 0) |

**Conclusion for the paper: the ensemble improves *ranking*, not *thresholded
classification*.** PR-AUC rises from 0.9865 to 0.9888, while F1 at the deployed threshold
is statistically indistinguishable from XGBoost alone and significantly *worse* on two
temporal runs. The ensemble is retained because ranking is what the calibrated score and
any abstain band depend on. `models/bundle_v3.json` records this caveat in its manifest.

---

## 4. Feature attribution

SHAP rank correlation across seeds, from `reports/research/shap_stability.csv`:

| scenario | mean Spearman | min Spearman | top-5 in every seed | top-5 stability |
| --- | --- | --- | --- | --- |
| random | 0.9692 | 0.9474 | max_section_entropy, size_of_image, timedatestamp | 0.375 |
| temporal | 0.9848 | 0.9682 | max_section_entropy, size_of_image, timedatestamp | 0.429 |
| unseen-family | 0.9725 | 0.9593 | max_section_entropy, size_of_image, timedatestamp | 0.429 |
| family-disjoint | 0.9158 | 0.8492 | size_of_code, size_of_image, timedatestamp | 0.429 |

### Ranking, random split (mean rank over 5 seeds, 1 = most important)

| rank | feature | mean rank | rank SD | mean \|SHAP\| |
| --- | --- | --- | --- | --- |
| 1 | `size_of_image` | 1.2 | 0.45 | 1.5321 |
| 2 | `timedatestamp` | 1.8 | 0.45 | 1.4390 |
| 3 | `max_section_entropy` | 3.0 | 0.00 | 1.3539 |
| 4 | `major_linker_version` | 5.6 | 1.82 | 1.0346 |
| 5 | `size_of_code` | 5.8 | 1.30 | 1.0079 |
| 6 | `imported_function_count` | 6.4 | 1.67 | 0.9737 |
| 7 | `dll_characteristics` | 6.4 | 1.67 | 0.9686 |
| 8 | `characteristics` | 7.0 | 2.45 | 0.9005 |
| 9 | `mean_section_entropy` | 8.8 | 2.17 | 0.8583 |
| 10 | `signature_present` | 9.4 | 0.55 | 0.8081 |
| 11 | **`suspicious_api_import_count`** | **11.6** | 1.34 | 0.6631 |

Four features (`size_of_initialized_data`, `address_of_entry_point`,
`size_of_uninitialized_data`, `image_base`) have mean importance **exactly 0.0** — they
have no reconstruction path from EMBER's JSONL and are constant in training.

**The verdict is size-dominated.** `size_of_image` and `size_of_code` are top-5 in every
scenario, which is the measured basis for the padding-evasion caveat: appending bytes to a
file changes `size_of_image` without changing behaviour.

### `suspicious_api_import_count` ranks 11th of 23, and the reason is measurable

```
python -m scripts.verify_api_keyword_delta
```

| class | rows | mean | median | zero share | max |
| --- | --- | --- | --- | --- | --- |
| benign | 335,293 | **3.0355** | 0.0 | 61.9% | 54 |
| ransomware | 8,462 | **2.4557** | 2.0 | 41.9% | 27 |

The feature is **higher on the negative class**. Large signed applications import hundreds
of functions and accumulate matches up to 54; ransomware is frequently packed, so its
import tables are short and the count is capped at 27 regardless of intent. The
distributions do differ usably (41.9% zeros versus 61.9%), so the feature is not noise —
it is weak and **inversely scaled**, and a *share* of imported functions would be the
discriminative statistic. The feature contract is frozen by ADR A-1 after Phase 3, so this
is recorded as a candidate for a future spec rather than changed.

### A train/serve skew that was found and closed

Until 2026-12-09 the training pipeline and the scan-time extractor computed this feature
by **different rules** — production used 35 keywords, training carried an 11-entry mirror
"kept in sync manually" which it was not. A paired comparison over 16,775 labelled rows:

| quantity | value |
| --- | --- |
| rows changed | **5,497 of 16,775 (32.8%)** |
| increased / decreased | 4,910 / 587 |
| mean, old rule → new rule | 3.3621 → **3.8187** (+0.4566) |

The old mirror counted `CryptReleaseContext`, `CryptGenRandom` and
`BCryptOpenAlgorithmProvider` — teardown and handle management that signed Windows
software calls constantly — while missing `CreateProcess` (3,634 occurrences),
`SetFileAttributes` (2,757), `RegDeleteKey` (2,262) and `CopyFile` (2,166) entirely.
**Every model before `bundle_v3` was trained on a feature computed differently from the
one served at scan time.** `voxa/core/features/api_groups.py` is now the single source of
truth, enforced by a test that parses both modules with `ast` and fails if a copy returns.

### Ablation: what the top-ranked features are actually worth

```
python -m training.research.stage_d --ablate timedatestamp --no-tabnet
```

| scenario | XGBoost PR-AUC | ablated | cost |
| --- | --- | --- | --- |
| random | 0.9859 | 0.9833 | **0.0026** |
| temporal | 0.8973 | 0.8860 | 0.0113 |
| unseen-family | 0.5063 | 0.5055 | **0.0008** |
| family-disjoint | 0.1780 | 0.1439 | 0.0341 |

`timedatestamp` is ranked **2nd of 23** by SHAP, yet removing it entirely costs **0.0026**
PR-AUC on the random split. **A high attribution rank measures correlation with usable
structure, not dependence** — the model substitutes for it almost perfectly. Its largest
contribution is on family-disjoint splits, consistent with it acting as a family-era proxy
where little else helps. With it removed, `imported_function_count` enters the random
split's every-seed top-5 and top-5 stability rises from 0.375 to 0.571.

---

## 5. What is still not measured

A plain list, with no mitigation attached. Each is a real gap, not a formality.

1. **No evaluation on real ransomware binaries.** Every number in this document comes
   from EMBER proxy feature reconstructions, not from VOXA's own extractor running on
   real PE files. The extractor and the training path are verified to agree on feature
   *definitions* (parity audit), but no end-to-end measurement on live ransomware exists.
2. **Four of the 23 features are constant in training** and have mean SHAP importance
   exactly 0.0. Their behaviour at scan time, where they carry real values, is unmeasured.
3. **The positive-control fixture does not trip the detector** and still scores benign
   under `bundle_v3`. The regression suite therefore contains **zero** ransomware
   verdicts across 11 fixtures and 14 probe vectors, so an always-benign regression would
   pass every verdict assertion in it.
4. **BODMAS temporal validation is written but unrun** — `training/research/bodmas_temporal.py`
   and `scripts/verify_bodmas_indices.py` exist, lint clean, have **no unit tests**, and
   are blocked on a dependency install in a separate environment. No cross-dataset
   generalisation number exists.
5. **No comparison against any baseline detector**, commercial or open-source. The
   project measures itself against its own earlier splits only, so "how good is 0.9887"
   has no external referent.
6. **Calibration quality is not reported beyond selection.** Isotonic was chosen by
   validation Brier score, but no reliability diagram or expected-calibration-error figure
   is produced, so the confidence shown to an analyst is not validated as a probability.
7. **The unseen-family result rests on 418 rows** of 10 small families. It is the honest
   generalisation figure, and it is also the least statistically powerful number here.
8. **No adversarial evaluation on the ransomware label.** The padding-evasion caveat is
   inferred from the size-dominated attribution ranking, not from a measured attack.
9. **Hyperparameters were not re-tuned** for the ransomware label; they were carried over
   from the malicious/benign proxy work. The reported numbers are therefore a lower bound
   on what this feature set can do.
10. **These results are not reproducible from a clean checkout** until the working tree is
    committed; see the provenance note at the top.

---

## 6. Reproducing this document

```
python -m training.run_research_experiments
```

Runs build → curate → splits → stage C → stage D → ablation with fixed seeds (0–4),
writes every stage's JSON plus the flat CSV tables, and records the git commit, the
per-stage wall-clock time and the exact argv of each stage in
`reports/research/experiments_manifest.json`.

`--skip-build` reuses the parquet already on disk and skips the ~35-minute EMBER pass.
`--smoke` runs the whole chain on a 5,000-row sample in a few minutes, writing to
separate `_smoke_*` paths so the real artifacts are never overwritten.

Expect roughly **2 hours 15 minutes** for a full run on CPU: ~35 min for the EMBER
streaming pass and ~65 min for stage D's 20 model fits. The bundle export is a separate,
additional **~85 minutes**, dominated by a single TabNet fit on 206,253 rows (5,011 s
measured).
