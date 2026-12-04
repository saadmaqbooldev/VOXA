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

---

## 1. No model in this project has been trained on a ransomware label

**The single most important caveat in VOXA.**

BODMAS is the dataset that carries the ransomware family label. It ships
*pre-vectorized* EMBER-format feature arrays (2,381 hashed dimensions) rather
than named fields, and this project never obtained its raw binaries — so there is
no path from BODMAS to the frozen 23-feature contract. EMBER ships raw, named
JSONL, but carries only a **malicious/benign** label and no ransomware
distinction at all.

Consequence: every probability VOXA produces answers *"does this file's structure
resemble the generically-malicious population this model was fitted to?"* — not
*"is this ransomware?"*. The two questions have different answers, and nothing in
this repository measures the gap between them, because measuring it would require
the data that is missing.

What is affected: the **meaning** of every reported number, including the
ROC-AUC figures in `docs/model_evaluation.md`, the ensemble results, the
calibration curves, and the confidence shown in the interface. What is *not*
affected: whether the pipeline works. It extracts, preprocesses, predicts,
ensembles, explains, persists and renders correctly, and all of that is tested.

Recorded since Chunk 1.3 and carried forward unchanged through Phases 2–8.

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

## 3. TabNet contributes nothing on realistic inputs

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

## 4. Temporal degradation is severe; family degradation is mild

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

- **No user acceptance testing has been run.** `docs/uat_plan.md` contains the
  scripts (one per functional requirement), but Chunk 8.4 tasks 2–5 need 5–8 real
  testers and a packaged build from Chunk 9.1, which does not exist yet.
  `docs/uat_results.md` is deliberately absent rather than invented.
- **No UAT case can exercise a true positive**, because live samples cannot be
  handed to student testers. The `RANSOMWARE` screen — the one where clarity
  matters most — will not have been validated on a real person. See
  `docs/uat_plan.md` §Known limitation.
- **The regression suite's file-level layer has low discriminative power.** The
  committed PE fixtures are deliberately minimal and 6 of 6 benign ones score
  within 0.0355–0.1500, so they would catch a gross breakage but not a subtle
  shift. This is why the probe-vector layer exists
  (`tests/regression/probe_vectors.py`), spanning 8 distinct XGBoost scores
  across 14 synthetic vectors.
- **Model-bundle tests skip in CI** because model artifacts are gitignored
  (ADR-0003). The registry's *rejection* paths run in CI on synthetic bundles;
  the golden-vector self-test and the regression suite run only where a bundle has
  been exported.
- **The Chunk 3.3 baseline figure (validation ROC-AUC 0.8595) is a hardcoded
  literal** in `train_xgboost.py` and `train_tabnet.py` rather than parsed from
  `docs/baseline_results.md`. Verified correct, but it would go stale silently if
  baselines were re-run.

---

## Summary: what should a reader conclude

VOXA is a working, tested, explainable static PE triage pipeline whose
engineering is sound and whose measured numbers are mostly *about the wrong
thing*. The pipeline does what it claims mechanically — 562 tests, 98% coverage,
sub-second typical scans, reproducible verdicts, an audited no-execution
guarantee. What it does not have is evidence that it detects ransomware, because
the data needed to produce that evidence was never obtained, and one of its two
models currently contributes nothing to its output.

Both of those are stated here, in the generated robustness report, and in the
roadmap's own checklist, rather than left for a reader to discover.
