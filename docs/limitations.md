# Limitations

Roadmap Chunk 8.3 task 5: "Record all limitations in `docs/limitations.md`."
Validation criterion for the chunk: **"each claimed limitation is backed by a
measured number."**

Every figure below was measured by `python -m training.evaluation.robustness`,
`python -m pytest tests/integration/test_performance.py`, or a named script in
this repository. Nothing here is an estimate. Where something could not be
measured, that is stated as the limitation rather than filled in.

Ordered by how much it should change a reader's confidence in the tool, not by
component.

**Revised 2026-12-10 for `bundle_v3`.** Sections 1 and 3 are marked RESOLVED and
section 4's conclusion is reversed; in each case the superseded measurement is
kept in place rather than deleted, because the Phase 4–9 reports were written
under it and a reader of those needs to know what changed and why. Sections 11
and 12 are new findings from the rebuild. Numbering is unchanged so existing
cross-references still resolve.

---

## 1. RESOLVED (2026-12-10) — the shipped model *is* now trained on a ransomware label

**This was the single most important caveat in VOXA for Phases 1–8. It no longer
holds, and the superseded text is kept below because a reader of the older
reports needs to know what changed.**

### What it used to say

BODMAS is the dataset that carries the ransomware family label. It ships
*pre-vectorized* EMBER-format feature arrays (2,381 hashed dimensions) rather
than named fields, and this project never obtained its raw binaries — so there is
no path from BODMAS to the frozen 23-feature contract. EMBER was believed to
carry only a **malicious/benign** label, so every probability VOXA produced
answered *"does this file's structure resemble the generically-malicious
population this model was fitted to?"* — not *"is this ransomware?"*.

### Why it was wrong

The premise was **half true**. EMBER's `label` field is binary, but every
malicious EMBER 2018 record also carries an **`avclass`** family name, which
`training/data/ember_feature_proxy.py::reconstruct` read and discarded. Applying
the same 22-family allow-list that `training/data/inventory.py` applies to BODMAS
turns EMBER's raw, *named* JSONL into a real ransomware label over real (if
proxy-reconstructed) features. No new data was needed; the label was already in
the file.

### What is shipped now

`models/bundle_v3.json` is trained on that label. Measured by
`python -m training.data.ember_ransomware` and `python -m training.research.stage_d`:

| quantity | value |
| --- | --- |
| curated table | **343,755 rows** (335,293 benign / **8,462 ransomware**) |
| ransomware families present | **14** |
| largest family share | `wannacry` **39.8%** (was 63.1% before `virlock`) |
| random split, PR-AUC | **0.9887 ± 0.0013** |
| temporal split, PR-AUC | **0.9304 ± 0.0106** |
| unseen-family split, PR-AUC | **0.5349 ± 0.0169** |
| family-disjoint split, PR-AUC | **0.1905 ± 0.0973** |

Every probability VOXA now produces answers *"does this file's structure resemble
the ransomware population this model was fitted to?"* — which is the question the
tool claims to answer.

### What replaces this limitation rather than removing it

Three things, and they are now the load-bearing caveats:

1. **Cross-family generalisation is poor, and that is measured, not suspected.**
   See §4. At the deployed threshold XGBoost's F1 on held-out families is
   **0.0005** — it flags essentially nothing it has not seen a relative of.
2. **Roughly 37% of the positive class is `virlock`, a polymorphic file
   infector** (`docs/family_mapping.md`). A model trained on this table is partly
   learning file-infector structure, so some random- and temporal-split
   performance may be infector recognition rather than ransomware recognition.
3. **The features are still EMBER proxy reconstructions**, not values extracted
   by VOXA's own extractor from real binaries. §2 covers what that costs.

Recorded as unresolved from Chunk 1.3 through Phase 8; resolved by the Phase 1
rebuild of 2026-12-09 and the `bundle_v3` export of 2026-12-10.

---

## 2. Four of the 23 features were constant during training

Measured: `training/data/ember_feature_proxy.py::MISSING_FIELDS` lists four
features with no reconstruction path from EMBER's raw JSONL:

```
address_of_entry_point, image_base, size_of_initialized_data, size_of_uninitialized_data
```

In the proxy training table these columns are entirely `NaN`, and
`Preprocessor.fit`'s median-imputation fallback turns an all-`NaN` training
column into a constant `0.0`. The shipped preprocessor therefore records
**zero variance for exactly those four features**, confirmed by inspecting
`models/preprocessor_inference_v1.joblib`:

| Feature | `var_` at fit time | `scale_` | Effect |
| --- | --- | --- | --- |
| `size_of_initialized_data` | 0.0 | 1.0 | passed through unscaled |
| `size_of_uninitialized_data` | 0.0 | 1.0 | passed through unscaled |
| `address_of_entry_point` | 0.0 | 1.0 | passed through unscaled |
| `image_base` | 0.0 | 1.0 | passed through unscaled |

(For contrast, the other 19 features have `scale_` spanning 0.2547 to 4.285e8.)

Two consequences, both measured:

1. **17% of the feature set carried no information to either model.** They were
   constant in training, so no tree split and no network weight could use them.
2. **At inference those same features are not constant**, because real PE files
   have real values — and with `scale_ = 1.0` they arrive unscaled. Measured on
   the 14 regression probe vectors, scaled feature magnitudes span
   **−3.16 to 5.37e9**, where every properly-scaled feature sits inside roughly
   [−3, 5]. This is a train/serve distribution mismatch of the classic kind, and
   it causes limitation 3.

---

## 3. RESOLVED (2026-12-10) — TabNet was saturated in `bundle_v1`/`v2`; in `v3` it works

**Superseded.** The measurement below was correct for the bundles it was taken
against and is kept because `docs/model_evaluation.md`, `docs/ensemble_results.md`
and the Phase 8/9 notes were all written under it.

In `models/bundle_v3.json`, exported 2026-12-10 and measured on the held-out test
split by `python -m training.research.export_bundle`:

| system | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | 0.9622 | 0.9825 | 0.9722 | 0.00043 | 0.9986 | 0.9888 |
| xgboost alone | 0.9628 | 0.9825 | 0.9726 | 0.00043 | 0.9973 | 0.9865 |
| **tabnet alone** | **0.8819** | **0.9540** | **0.9165** | 0.00107 | 0.9961 | **0.9563** |

TabNet is no longer pinned at a single output: standing alone it reaches PR-AUC
**0.9563**, and across five seeds and four split scenarios (Stage D) it ranges
0.9591 ± 0.0044 on random down to 0.1049 ± 0.0509 on family-disjoint — i.e. it
discriminates, and it degrades on the hard splits like a real model rather than
flatlining.

Two changes fixed it, and the second was necessary: Phase 2's handling of the
constant features (§2), and training on a table where the positive class is
8,462 rows across 14 families instead of 5,344 dominated by one.

**What did not change: the ensemble still does not beat XGBoost alone at the
deployed threshold.** The row above shows XGBoost's F1 marginally *higher*
(0.9726 vs 0.9722) at identical FPR, and Stage D found no statistically
defensible F1 gain for any ensemble across 20 runs (most report McNemar p=1 with
zero discordant pairs). The ensemble improves **ranking** — PR-AUC 0.9888 vs
0.9865 — which is what the calibrated score and any abstain band rely on. That
distinction must be stated wherever the ensemble is described as an improvement;
`models/bundle_v3.json` records it as a caveat in the manifest itself.

A third ensemble strategy was **disqualified on safety grounds**: `stacking`
reaches **FPR 0.1016 ± 0.0773** on the family-disjoint split, with individual
seeds at 0.2127 — against the charter's 2% cap. It buys recall by flagging a
fifth of all benign files, and it wins PR-AUC while doing so, which is precisely
why a threshold-free metric must not be the only one consulted.

### The superseded measurement (bundle_v1 / bundle_v2)

Measured over 40 real benign Windows binaries by
`training/evaluation/robustness.py::diagnose_components`:

| Component | Distinct calibrated outputs | Range |
| --- | --- | --- |
| XGBoost | 8 | 0.0286 – 0.2812 |
| **TabNet** | **1** | **0.0000 – 0.0000** |

TabNet returns exactly `0.0000` for every realistic input. It is **not** a dead
model — fed 400 uniformly random vectors it produces 178 non-zero outputs
spanning 0.0 to 1.0 — it is **saturated**. Raw network logits measured on the
probe vectors run from 1.596e6 to 5.305e7, with a malicious-minus-benign logit
gap of −5.145e7 that is identical to four significant figures across all probes,
so softmax collapses to exactly 0. The cause is limitation 2: a neural network
receiving inputs nine orders of magnitude outside its training range saturates,
where XGBoost's trees are scale-invariant and unaffected.

### The arithmetic consequence

`models/ensemble_v1.json` uses the `weighted` strategy with
`xgboost_weight = 0.75`, so with TabNet pinned at 0.0 the ensemble reduces to
exactly `0.75 × xgb_calibrated`. Measured, and verified against the recorded
probe baseline:

| `xgb_calibrated` | ensemble | flagged at threshold 0.7358? |
| --- | --- | --- |
| 0.80 | 0.6000 | no |
| 0.90 | 0.6750 | no |
| 0.95 | 0.7125 | no |
| 0.98 | 0.7350 | **no** |
| 0.99 | 0.7425 | yes |
| 1.00 | 0.7500 | yes |

So:

- The **ensemble ceiling is 0.7500**, against an operating threshold of
  **0.7358**.
- Flagging a file requires a calibrated XGBoost score of at least **0.9811**,
  which the isotonic calibrator reaches only above a raw score of **0.9680**.
- The threshold was tuned in Chunk 5.1 on validation data where the four
  constant columns were *also* constant — so TabNet was not saturated there and
  0.7358 was a reasonable choice **for that data**. It is not a reasonable choice
  for the deployed input distribution.
- `models_agreed` is additionally misleading: 4 of the 14 probe vectors are
  flagged as a model disagreement purely because TabNet is stuck at 0 while
  XGBoost is not. The disagreement flag is reporting an artifact.

### Why the 0% false-positive rate below is not good news

This limitation is why limitation 5's measured FPR of 0.00% must not be read as
precision. A detector that essentially cannot fire has no false positives by
construction.

### What a fix would require

Refitting the preprocessor and retraining both models on a feature table where
the four columns are not constant — which means either obtaining raw binaries
(see limitation 1) or formally dropping those four features from the contract.
The contract is frozen by A-1 after Phase 3, so this is a deliberate project
decision, not a patch. **It has not been done, and nothing in Phase 8 silently
changed a model or a threshold to hide it.**

---

## 4. On the ransomware label, family degradation is SEVERE — the opposite of what the malicious/benign label showed

**This section's original conclusion was "family degradation is mild". On the
ransomware label it reverses, and the reversal is the most important measured
result in the project.** Both measurements are kept: they are different
questions, and the difference is itself the finding.

### The ransomware label (bundle_v3), Stage D: 5 seeds × 4 scenarios

Measured by `python -m training.research.stage_d` on the 343,755-row curated
table. PR-AUC and F1 for `ensemble_weighted`, the shipped strategy:

| Split | PR-AUC | F1 @ threshold 0.5 | FPR |
| --- | --- | --- | --- |
| random | **0.9887 ± 0.0013** | 0.9753 ± 0.0028 | 0.0003 |
| temporal | **0.9304 ± 0.0106** | 0.8873 ± 0.0053 | 0.0023 |
| unseen-family | **0.5349 ± 0.0169** | 0.5805 ± 0.0059 | 0.0004 |
| family-disjoint | **0.1905 ± 0.0973** | **0.0794 ± 0.1760** | 0.0012 |

- **Family-disjoint generalisation is not mild, it is a failure.** PR-AUC falls
  from 0.9887 to **0.1905**. XGBoost alone records F1 **0.0005 ± 0.0011** — at
  the deployed threshold it flags *essentially nothing*, with recall 0.0000 on
  four of five seeds. The model does not degrade gracefully on families it has
  never seen; **it goes silent**. A false negative is indistinguishable from a
  clean file to the user.
- **Unseen-family is the honest generalisation number: 0.5349.** This is measured
  on a fixed 418-row holdout of 10 families removed from training entirely. It
  improved from 0.4968 when `virlock` entered the training pool, on an
  *unchanged* test set, so the gain is attributable rather than incidental.
- **Temporal degradation is now mild, where it used to be severe.** 0.9887 →
  0.9304 is a 0.0583 PR-AUC cost, against the 0.1098 ROC-AUC collapse the old
  malicious/benign measurement recorded. Ransomware families appear to be more
  temporally stable than generic malware in this dataset.
- **Why the reversal is credible.** The old measurement held out 117 of 494
  *generic malware* families, where thousands of unrelated families share packing
  and import conventions, so holding some out costs little. The ransomware label
  has **14** families and two of them are 77% of the positives, so holding a
  family out removes a large, structurally distinct chunk of the signal. The
  mildness was an artefact of family abundance, not evidence of generalisation.

**What a reader should take from this:** VOXA detects ransomware families
resembling those it was trained on. It should not be relied upon for a novel
family, and the project can now say so with tight error bars (±0.0973, down from
±0.3228 before the `virlock` rebuild) rather than as a suspicion.

### The superseded measurement (malicious/benign label, bundle_v1)

Measured by `training/evaluation/robustness.py` on 12,000 EMBER proxy rows
(6,000 per class), 495 `avclass` families, with a fresh preprocessor and a fresh
XGBoost per split and identical hyperparameters throughout. Read limitation 1
first: the label is malicious/benign, not ransomware.

| Split | Train | Test | Test positives | ROC-AUC | Drop | FNR @ 2% FPR |
| --- | --- | --- | --- | --- | --- | --- |
| random | 9,000 | 3,000 | 50.6% | 0.9748 | baseline | 0.2161 |
| family-disjoint | 8,951 | 3,049 | 50.8% | 0.9626 | **−0.0121** | 0.2866 |
| temporal | 5,000 | 2,500 | 59.3% | 0.8649 | **−0.1098** | **0.7659** |

- **Family-disjoint generalisation is good.** Holding out 117 of 494 families
  entirely costs 0.0121 AUC. Structural features evidently capture something
  general about packing and imports rather than memorising families.
- **Temporal generalisation is poor, and this is the number that matters for
  deployment.** Training on 2018-01 and 2018-05 and testing on 2018-11 costs
  0.1098 AUC — and at the charter's 2% false-positive cap the miss rate rises
  from **21.6% to 76.6%**. A model fitted on a few months of data misses roughly
  three quarters of what appears later, at the operating point the charter
  specifies.
- **Honesty note on the split.** 43 of the 46 months in the sample contain only
  one class, because EMBER's `train_features_0` prefix is entirely benign files
  dated 2006–2010 while malicious rows come from 2018 shards. The temporal number
  above is therefore restricted to the three months carrying both classes
  (2018-01, 2018-05, 2018-11, each roughly balanced). A naive chronological cut
  across all 46 months gives AUC 0.8606 / FNR 0.6674 on a test set that is 77.4%
  positive; it is reported in `docs/robustness_report.md` for contrast and should
  not be quoted, even though it happens to look *better*. The cleaner split is
  the worse result.

**Operational implication:** any deployment needs periodic retraining, and
`docs/` contains no evidence about how long a model stays useful beyond "less
than ten months costs 0.1098 AUC".

---

## 5. False-positive rate measured at 0.00%, which is not the achievement it looks like

Measured through the **shipped bundle** on real benign files from this machine:

| Corpus | Files scanned | Unparseable | Flagged | FPR | Mean confidence | Max |
| --- | --- | --- | --- | --- | --- | --- |
| Hard benign: installers, uninstallers, updaters, redistributables | 39 | 0 | 0 | **0.00%** | 0.0312 | 0.1821 |
| Easy benign: System32 control | 60 | 0 | 0 | **0.00%** | 0.0439 | 0.2812 |

The hard-benign corpus is the population most likely to produce real false
positives — Inno Setup and InstallShield self-extractors, `vcredist` bundles,
Chrome/Edge `setup.exe`, NSIS-style uninstallers — all compressed, often
high-entropy, frequently importing little.

**The highest score across all 99 real benign files is 0.2812, against a
threshold of 0.7358.** Per limitation 3 the ensemble cannot exceed 0.7500 at all,
so a 0% FPR is close to arithmetically guaranteed and says almost nothing about
the detector's discrimination. The useful reading is the *headroom*: real benign
files average 0.03–0.04 and peak at 0.28, well below the threshold, which at
least means the ranking is sane even if the operating point is not.

**Not measured, and it is the number that would matter:** the true-positive rate
on real ransomware. That requires the samples limitation 1 explains are absent.

---

## 6. The feature set is completely blind to appended data

Measured on 20 real benign System32 binaries, scoring each before and after a
structure-preserving perturbation:

| Perturbation | Samples | Mean \|Δscore\| | Max \|Δscore\| | Verdict flips | Features changed |
| --- | --- | --- | --- | --- | --- |
| 4 KB high-entropy overlay appended | 20 | **0.0000** | **0.0000** | 0 | **none** |
| 1 MB high-entropy overlay appended | 20 | **0.0000** | **0.0000** | 0 | **none** |
| COFF `TimeDateStamp` zeroed | 20 | 0.0301 | 0.1286 | 0 | `timedatestamp` |

Appending a megabyte of high-entropy data after the last section changes **not a
single one of the 23 features**, so the score cannot move — not approximately,
exactly. The reason is structural: every size-related feature in the contract
(`size_of_code`, `size_of_image`, `size_of_headers`, `size_of_initialized_data`)
is a value *declared in the PE header*, and entropy is computed *per section*.
Nothing measures the file's actual length or the bytes beyond the last section.

**Implication:** an arbitrary payload can be carried in an overlay with zero
effect on the verdict. This is exactly how self-extracting installers work, which
is also why it is not a trivially exploitable hole on its own — the overlay still
has to be reached by code that is itself in a section. But it means VOXA measures
the *stub*, not the *cargo*.

The timestamp result is the mirror image: a single-field change moves the score by
up to 0.1286, which is 17% of the entire usable range. The model leans on
`timedatestamp` more than is comfortable for a field a builder can set to
anything.

---

## 7. The detection-time budget is met for typical files and breached for large ones

Measured by `tests/integration/test_performance.py` with a warm engine:

| File | Size | Scan time | vs 5,000 ms budget |
| --- | --- | --- | --- |
| `calc.exe` | 0.05 MB | 195 ms | 4% |
| `notepad.exe` | 0.3 MB | 258 ms | 5% |
| `explorer.exe` | 3.2 MB | 735 ms | 15% |
| `shell32.dll` | 7.6 MB | 2,018–3,560 ms | 40–71% |
| `mshtml.dll` | 22.9 MB | 7,893 ms | **158% — breached** |

Extraction dominates and scales linearly at roughly **256 ms/MB** (Shannon
entropy over section bytes), on about 195 ms of fixed cost, so the charter's
5,000 ms budget is breached at approximately **19 MB**. Meanwhile
`settings.max_file_size_mb` defaults to **100**, so files between ~19 MB and
100 MB are accepted and exceed the budget.

This is recorded as an xfail test (`test_a_very_large_binary_exceeds_the_budget`)
rather than deleted or loosened, so the day it is fixed or regresses is visible.

**Separately: cold start is not detection time but users feel it.** Loading the
booster, the TabNet archive, two calibrators and the SHAP explainer was measured
at **~61 seconds on a cold filesystem cache** against a 537 ms warm scan. This is
why the GUI loads models on a worker thread and reports "Loading detection
models" as a distinct stage; it is a one-off per process and is excluded from the
budget, but a user's first scan of a session is dominated by it.

---

## 8. `signature_present` is not a trust signal

Measured during the Phase 0–6 verification pass: only **3 of the first 12
`C:\Windows\System32\*.exe`** report `signature_present = 1`, and `notepad.exe`
reports `0`, despite all twelve being genuinely signed by Microsoft.

The field reads the PE's own SECURITY data directory, so it detects an
*embedded* Authenticode blob and is blind to **catalog signing**, which is how
Windows signs most of its own binaries. It remains a valid statistical feature
(training and inference agree on its meaning, and it matches EMBER's
`general.has_signature`), but it is not evidence of trust, and an attacker can
set it with a self-signed certificate.

`voxa/core/rules.py`'s `no_digital_signature` heuristic therefore fires on the
majority of legitimate Windows binaries. Its analyst-facing wording says "No
**embedded** digital signature" and explains the catalog case rather than
implying the file is unsigned. Real trust verification would need
`WinVerifyTrust` against the catalog store, which is an OS query rather than a
static PE feature and is out of scope for a frozen 23-feature contract.

---

## 9. Scope exclusions by construction

Not defects — consequences of being a static PE structural detector. Each is
unmeasurable here because the capability does not exist:

- **No behavioural detection.** No file enumeration, key generation, encryption,
  ransom note or C2 traffic is observed. A static detector cannot see any of it.
- **PE files only.** Script ransomware (PowerShell, JS, LNK droppers), Office
  macros, MSI packages, ELF and Mach-O are all out of scope.
- **Multi-stage droppers.** A small benign-looking loader that fetches its payload
  at runtime presents no malicious structure to measure.
- **Feature-aware evasion.** All 23 features are attacker-controllable at build
  time, and `docs/feature_spec.md` is public. See `docs/threat_model.md` §4.2.
- **No remediation.** VOXA does not quarantine, delete or clean anything.

---

## 10. Testing and evaluation gaps

- **The frozen executable has never been observed to run.** The build host enforces
  Windows Application Control, which refuses `voxa.exe` outright
  (`Program 'voxa.exe' failed to run: An Application Control policy has blocked this
  file`). The same policy blocks `mypy` and the `hypothesis` native extension, so
  recent commits are type-unchecked and one property-test module is unrun. In place of
  a smoke test, `scripts/package_release.py` hashes every bundled model artifact
  against `models/` and reports **6/6 matching** — which proves the frozen app would
  load exactly the evaluated weights, and proves nothing about whether it starts.
  Chunk 9.2's clean-VM run is the only thing that can close this.
- **No user acceptance testing has been run.** `docs/uat_plan.md` contains the
  scripts (one per functional requirement), but Chunk 8.4 tasks 2–5 need 5–8 real
  testers. The packaged build now exists (v1.1.0, carrying `bundle_v3`), so the
  remaining blockers are testers and a machine that will execute it.
  `docs/uat_results.md` is deliberately absent rather than invented.
- **No UAT case can exercise a true positive**, because live samples cannot be
  handed to student testers. The `RANSOMWARE` screen — the one where clarity
  matters most — will not have been validated on a real person. See
  `docs/uat_plan.md` §Known limitation.
- **The regression suite's file-level layer has low discriminative power.** The
  committed PE fixtures are deliberately minimal and 6 of 6 benign ones score
  within 0.0355–0.1500, so they would catch a gross breakage but not a subtle
  shift. This is why the probe-vector layer exists
  (`tests/regression/probe_vectors.py`), spanning 15 probe vectors whose XGBoost
  scores are distinct to 3 significant figures across more than 3 orders of
  magnitude — a span the suite now asserts rather than assumes. One of the 15 scores
  ransomware (§12).
- **Model-bundle tests skip in CI** because model artifacts are gitignored
  (ADR-0003). The registry's *rejection* paths run in CI on synthetic bundles;
  the golden-vector self-test and the regression suite run only where a bundle has
  been exported.
- **The Chunk 3.3 baseline figure (validation ROC-AUC 0.8595) is a hardcoded
  literal** in `train_xgboost.py` and `train_tabnet.py` rather than parsed from
  `docs/baseline_results.md`. Verified correct, but it would go stale silently if
  baselines were re-run.

---

## 11. `suspicious_api_import_count` is higher on benign files than on ransomware

Measured by `python -m scripts.verify_api_keyword_delta --stage after` over the
full 343,755-row curated table:

| class | rows | mean | median | zero share | max |
| --- | --- | --- | --- | --- | --- |
| benign | 335,293 | **3.0355** | 0.0 | 61.9% | 54 |
| ransomware | 8,462 | **2.4557** | 2.0 | 41.9% | 27 |

The feature named "suspicious" has a **lower mean on the positive class**. This
is not a bug in the keyword list and it is not noise — the distributions differ
in a usable way (41.9% zeros versus 61.9%, median 2 versus 0) and the tree models
do use the feature in combination. It is simply **weak and inversely scaled**,
and it must never be presented to an analyst as a headline ransomware signal.

The mechanism is visible in the medians. Large signed applications import
hundreds of functions, so they accumulate matches and reach a maximum of 54;
ransomware samples are frequently packed, so their import tables are short and
the absolute count is capped at 27 regardless of intent. **A raw count is the
wrong statistic.** The discriminative version would be a *share* of imported
functions, or a per-group indicator — but ADR A-1 freezes the feature contract
after Phase 3, so this is recorded as a named candidate for a future feature
spec rather than changed.

This explains a result that was previously unexplained: Phase 5's positive-control
work found `suspicious_api_import_count = 15` failing to appear in the top five
SHAP attributions, ranking below `machine`. The feature was never carrying the
signal its name implies.

### A related defect that *was* fixed

Until 2026-12-09 the training pipeline and the scan-time extractor computed this
feature by **different rules**: production used a 35-keyword list, while
`training/data/ember_feature_proxy.py` and `training/data/parity_audit.py` each
carried an 11-entry mirror "kept in sync manually", which they were not. A paired
measurement over 16,775 labelled EMBER rows found the rules disagreed on **32.8%
of rows** (mean 3.3621 → 3.8187). The old mirror counted `CryptReleaseContext`
and `BCryptOpenAlgorithmProvider` — teardown that signed Windows software calls
constantly — while missing `CreateProcess`, `SetFileAttributes`, `RegDeleteKey`
and `CopyFile` entirely. `voxa/core/features/api_groups.py` is now the single
source of truth, enforced by `tests/unit/test_api_keyword_single_source.py`,
which parses both modules with `ast` and fails if a copy returns. **Models before
`bundle_v3` were trained on a feature computed differently from the one served at
scan time.**

---

## 12. RESOLVED (2026-12-10) — the regression suite now contains a positive case

**Section number kept so earlier cross-references still resolve.** The limitation below
was real and is closed; the paragraphs that follow record what it was and what fixed it,
because a resolved limitation that leaves no trace is indistinguishable from one that was
never noticed.

### What was wrong

Recorded by `python -m scripts.record_regression_baseline`: the committed baseline was
**11 fixtures (7 benign, 4 error) and 14 probe vectors (14 benign)**. Under `bundle_v3`
the regression layer produced **zero ransomware verdicts**.

Consequence: **a defect that made the model answer "benign" to everything would have
passed every verdict assertion in the regression layer.** The only guard was
`test_the_suite_detects_a_swapped_model_artifact`, which swaps the booster for a constant
predictor and is caught by probability drift rather than by any verdict.

### What fixed it

A 15th probe vector, `ransomware_median_profile`, in
`tests/regression/probe_vectors.py`. Every one of its 16 values is the **median of that
feature over the 8,462 ransomware rows of the curated training table** — derived, not
invented, which is the one deliberate exception to that module's stated rule that its
probes are synthetic shapes rather than measured ones.

The baseline now records **15 probes: 14 benign, 1 ransomware.**

The property is **enforced rather than merely satisfied**, by
`test_the_probe_set_contains_a_positive_case`. That test asserts the property and names no
probe, so deleting or re-shaping `ransomware_median_profile` fails it rather than silently
restoring the gap.

### What did NOT change, and is still true

`tests/fixtures/pe/positive_control.exe` — a fixture built specifically to trip the
detector — **still scores benign** under `bundle_v3`, as it did under `bundle_v2`. Two
measured reasons, neither addressed by the re-run: the verdict is dominated by size and
the fixture is tiny (see §6 on appended data), and per §11 loading it with crypto imports
pushes a feature that is *lower* on ransomware than on benign.

What the project now has instead is `scripts/build_demo_sample.py`, which builds an inert
PE on the same median-derived shape and measures **ensemble 0.862954, verdict
RANSOMWARE**. So the positive case exists at both layers — as a probe vector in the
regression suite, and as a real file for demonstrating the tool — while the old fixture's
failure stays on the record rather than being quietly deleted.

---

## Summary: what should a reader conclude

**This summary was rewritten on 2026-12-10.** It previously read that VOXA's
measured numbers were "mostly *about the wrong thing*", because no model had been
trained on a ransomware label and TabNet contributed nothing. Both statements
were true when written and are now false: §1 and §3 record what replaced them.

VOXA is a working, tested, explainable static PE triage pipeline that **is** now
trained on a ransomware label and **does** have evidence it detects ransomware —
on families resembling those it was trained on. The pipeline does what it claims
mechanically: 845 tests passing, reproducible verdicts, an audited no-execution
guarantee. (Scan latency was last measured under `bundle_v1` at 258 ms warm and has
**not** been re-measured since `bundle_v3`, where TabNet performs a real forward pass
instead of short-circuiting — so no timing claim is made here.) On a random split it reaches PR-AUC **0.9887**
at a false-positive rate of 0.0003, and both models now contribute (TabNet alone
reaches PR-AUC 0.9563).

What a reader should still weigh, in order:

1. **It does not generalise to novel families.** PR-AUC falls from 0.9887 to
   **0.1905** on a family-disjoint split, where XGBoost's F1 is **0.0005** — it
   flags nothing rather than flagging less confidently (§4). The honest
   generalisation figure is the unseen-family **0.5349**.
2. **About 37% of the positive class is one polymorphic file infector**
   (`virlock`), so part of the headline performance may be infector recognition
   rather than ransomware recognition (`docs/family_mapping.md`).
3. **The training features are EMBER proxy reconstructions, not VOXA extractor
   output**, with four of the 23 unreconstructable (§2).
4. **The ensemble improves ranking, not thresholded classification.** XGBoost
   alone matches or marginally beats it at the deployed threshold (§3).
5. **The frozen executable has never been observed to start.** The build host's
   Application Control refuses to run `voxa.exe`, so the packaged application is
   verified by artifact digest (6/6 matching `models/`) rather than by execution
   (§10). The source build is tested; the frozen one is not.

§12's regression-suite gap, which stood at position 5 in this list until
2026-12-10, is closed: the baseline now carries a measured ransomware probe and a
test that enforces its presence.

All of these are stated here, in the generated robustness report, in the
`bundle_v3` manifest's own caveat field, and in the roadmap's checklist, rather
than left for a reader to discover.
