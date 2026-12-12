# Retraining and model promotion

Roadmap Chunk 9.2 task 4: when to retrain, how to run it, and the acceptance
gate a new model must clear before it replaces the current one.

---

## 1. When to retrain

### You must

**A measured drop in temporal generalisation.** This is the one with evidence
behind it. Training on two months and testing on a later one costs **0.1098
ROC-AUC**, and at the charter's 2% false-positive cap the miss rate rises from
**21.6% to 76.6%** (`docs/robustness_report.md` §1). A model fitted on a few
months of data misses roughly three quarters of what appears later. Nothing in
this project measures how long a model stays useful beyond "less than ten months
costs 0.11 AUC", so **retrain on a schedule rather than waiting for a signal** —
quarterly is a defensible reading of that number, and it is a reading, not a
measurement.

**The feature contract changes.** The 23 features are frozen by A-1 after Phase 3
precisely because changing them invalidates every trained model. If the contract
changes, `FEATURE_SPEC_VERSION` changes, every artifact is invalid, and the
registry will refuse to load the old bundle rather than serve wrong answers.

**The regression suite flips a verdict.** `tests/regression/` holds recorded
expectations for 10 fixtures and 14 probe vectors. If a change flips one and the
change was intended, re-record and review the diff. If it flips one and nobody
changed anything, something is wrong with the artifacts, not the expectations.

### You should, when the data allows

**The outstanding TabNet defect.** The shipped TabNet contributes nothing on
realistic inputs — one distinct output (0.0000) across 40 real binaries — because
four of the 23 features were constant during training and arrive unscaled at
inference. The ensemble is therefore `0.75 × xgb_calibrated`, capped at 0.7500
against a 0.7358 threshold (`docs/limitations.md` §2–3).

Fixing it requires a feature table where those four columns vary, which means
either obtaining BODMAS's raw binaries or formally dropping the four features
from the contract. **Retraining on the current proxy table will not fix it**,
because the table is the cause. Do not retrain expecting this to resolve itself.

### You should not

- Because a number in a paper is higher. Different data, different label.
- Because a run produced a better *validation* AUC. The gate in §3 is the test
  that matters, and it is deliberately harder.
- To "freshen" the model with no measured reason. Each retrain invalidates the
  recorded regression baseline, the golden vector and every published figure.

---

## 2. How to run it

Everything below runs from the repository root in the project venv. Timings are
measured on the development machine.

```powershell
# 1. Confirm the inputs are what you think they are
.venv\Scripts\python -m training.data.inventory

# 2. Rebuild the feature table and splits
.venv\Scripts\python -m training.data.build_dataset
.venv\Scripts\python -m training.data.splits

# 3. Train. XGBoost is minutes; TabNet is roughly 15 minutes plus search.
.venv\Scripts\python -m training.models.train_xgboost
.venv\Scripts\python -m training.models.train_tabnet

# 4. Calibrate, evaluate, analyse errors
.venv\Scripts\python -m training.evaluation.run_evaluation

# 5. Select the ensemble strategy and threshold
.venv\Scripts\python -m training.models.train_ensemble

# 6. Global SHAP and the population median
.venv\Scripts\python -m training.models.compute_global_shap

# 7. Assemble the bundle the application actually loads
.venv\Scripts\python -m training.models.export_inference_bundle
```

**Step 7 is not optional and is the step most likely to be skipped.** Phase 6
found that the shipped preprocessor was a different fit from the one the models
were trained with, and that the calibrators the ensemble threshold was tuned
against had never been persisted at all. Both artifacts declared the same spec
version, so every version check passed while the inputs were systematically
wrong. The export script exists so the bundle is assembled from one place.

Then, before the bundle goes anywhere:

```powershell
# Metadata sidecars for every artifact
.venv\Scripts\python -m scripts.generate_model_metadata

# The provenance table for the report
.venv\Scripts\python -m scripts.export_mlflow_table

# Re-record expectations, and READ THE DIFF
.venv\Scripts\python -m scripts.record_regression_baseline --force
```

The regression diff is the most informative artifact of a retrain. A changed
verdict is a behaviour change; decide whether it is one you wanted.

---

## 3. The acceptance gate

The roadmap's rule, quoted exactly:

> a new model replaces the current one only if it improves ROC-AUC on the
> family-disjoint test set without increasing the false-positive rate on the
> hard-benign set.

Implemented in `scripts/promote_model.py`:

```powershell
# One-off: snapshot whatever is shipped now
.venv\Scripts\python -m scripts.promote_model --record-baseline

# Evaluate a candidate bundle
.venv\Scripts\python -m scripts.promote_model --candidate models_candidate

# Only if it passed
.venv\Scripts\python -m scripts.promote_model --candidate models_candidate --apply
```

### Why both halves

They pull against each other, which is the point. A model can be made to look
better on either metric by sacrificing the other: raise sensitivity and the
family-disjoint AUC improves while installers start getting flagged; tighten it
and the false-positive rate falls while the detector stops detecting. Requiring
both at once is what makes the gate mean something.

The hard-benign corpus is the population most likely to produce real false
positives — Inno Setup and InstallShield self-extractors, `vcredist` bundles,
Chrome and Edge `setup.exe`, NSIS uninstallers. Compressed, often high-entropy,
frequently importing little: structurally, they look like what VOXA is trained to
find.

### Rules the script enforces

| Rule | Why |
| --- | --- |
| A tie keeps the incumbent | Equal AUC is not an improvement, and the shipped model has the advantage of already being tested, documented and released |
| The false-positive rate may not rise at all | A model that flags more real installers has not improved, whatever its AUC did |
| Nothing moves without `--apply` | Promotion is a decision. A tool that silently swaps the shipped model when a number improves is how an unreviewed regression reaches users |
| The outgoing bundle is backed up | Two numbers cannot capture everything a model does; the previous bundle stays one rename away |
| A smaller benign corpus is called out | With 39 files, one extra flagged file is 2.6 percentage points — comparing across corpus sizes is not a comparison |

### What the gate does not cover

Stated plainly, because a gate that is trusted beyond its evidence is worse than
no gate:

- **It says nothing about ransomware detection.** Both metrics use EMBER's
  malicious/benign label (`docs/limitations.md` §1).
- **It does not test temporal generalisation**, which is the project's worst
  measured weakness. It is not in the gate because the roadmap's rule does not
  name it; consider reporting the temporal AUC alongside every promotion
  decision.
- **It will not catch the TabNet saturation.** That defect is invisible to both
  gate metrics, because XGBoost alone carries the ensemble's ranking.
- **It does not check calibration.** A model can rank well and still produce
  confidence numbers that mean nothing.

---

## 4. After a promotion

1. **Regenerate the sidecars** — `scripts/generate_model_metadata.py`. Stale
   metadata is worse than none; it is confidently wrong.
2. **Regenerate the golden vector** — it is part of
   `export_inference_bundle.py`. The startup self-test compares against recorded
   output, so a new model without a new golden vector refuses to start. That is
   the intended behaviour.
3. **Re-record the regression baseline** and review the diff.
4. **Bump the bundle version** — `bundle_v2`, not `bundle_v1` edited in place.
   Stored scans record `model_version`, so old rows stay interpretable only if
   old version names keep their meaning (Chunk 9.2 task 3).
5. **Rebuild the distributable** — `scripts/build.ps1`.
6. **Update the reports** that quote model numbers:
   `docs/model_evaluation.md`, `docs/ensemble_results.md`,
   `docs/robustness_report.md`, `docs/limitations.md`.

---

## 5. Compatibility enforcement

Already implemented, from Chunk 6.2, and verified rather than assumed
(`tests/integration/test_engine.py`). At load time `ModelRegistry` refuses to
serve predictions unless:

- the manifest, preprocessor, ensemble config and calibrators all declare the
  frozen `FEATURE_SPEC_VERSION`;
- the preprocessor's actual `n_samples_seen_` matches the manifest's recorded
  fit population — this is the check that catches the Phase 6 bug, where a
  preprocessor fitted on 209 System32 files passed every version check against
  models trained on 7,000 rows;
- the XGBoost booster's embedded `feature_names` equal `FEATURE_NAMES` in exact
  frozen order, and it reports 23 features;
- TabNet reports `input_dim == 23` (a weaker check — dimension only, no names or
  order — and documented as such);
- the committed golden vector reproduces through the full path within 1e-6.

A mismatch raises `ModelBundleError` or `SelfTestFailure` with a message naming
the offending artifact. **It fails loudly and refuses to scan**, rather than
serving predictions from a mismatched bundle.
