# ADR 0004: Neutralise constant-at-fit-time features at inference instead of dropping them

- **Status:** Accepted — 2026-12-03
- **Date:** 2026-12-03
- **Deciders:** Saad Maqbool, M. Taimoor Azam
- **Supersedes nothing. Constrained by:** ADR A-1 (frozen 23-feature contract)

## Context

Four of the 23 frozen features have no reconstruction path from EMBER's raw JSONL
(`training/data/ember_feature_proxy.py::MISSING_FIELDS`):

```
address_of_entry_point, image_base, size_of_initialized_data, size_of_uninitialized_data
```

In the training table those columns are entirely `NaN`. `Preprocessor.fit`'s
median-imputation fallback turns an all-`NaN` column into a constant `0.0`, so
`StandardScaler` records `var_ = 0` for them, and — because sklearn replaces a
zero scale with `1.0` purely to avoid dividing by zero — `scale_ = 1.0`.

The consequence is a train/serve mismatch of the classic kind. In training the models
saw a column of zeros. At inference a real PE supplies a real value, and with
`scale_ = 1.0` it passes through essentially unscaled. `image_base` is the worst case:
a 64-bit default base of `0x140000000` reaches the model as **5,368,709,120**.

`docs/limitations.md` §3 measured what that does. XGBoost was unaffected, because a
decision tree never splits on a column that was constant during training. TabNet is a
neural network, and an input nine orders of magnitude outside its training range
saturates softmax: it returned exactly `0.0000` for every realistic file. With TabNet
pinned at zero the `weighted` ensemble reduced to `0.75 x xgb_calibrated`, giving a
hard ceiling of **0.7500** against an operating threshold of **0.7358** — so flagging
any file required a calibrated XGBoost score above 0.9811, and the measured 0.00%
false-positive rate was an artifact of a detector that could barely fire.

Three options existed. The feature contract is frozen by A-1, so this is a deliberate
decision rather than a patch.

## Decision

**Any feature that was constant across the training split is replaced with the value
training saw, before either model receives the row. The scan report still shows the
file's real value, marked as not used by the model.**

Implemented in `voxa/core/preprocess.py`:

- `Preprocessor.degenerate_features()` reports which features had `var_ == 0` at fit
  time. It is derived from the fitted artifact, not hardcoded, so a preprocessor fit on
  data where those features vary reports none and the mechanism becomes a no-op.
- `Preprocessor._neutralise_degenerate()` forces those columns to `0.0` after scaling,
  and `transform()` applies it — so the **training and inference paths share the same
  code**, which is what `tests/unit/test_preprocess.py`'s parity test pins.

Forcing the scaled column to `0.0` is **exactly equivalent** to substituting the
training constant before preprocessing, not merely similar to it, and this is worth
stating precisely because the two descriptions sound different. For a zero-variance
column `StandardScaler` stores the constant in `mean_` and sets `scale_ = 1.0`, so the
scaled output is `(x - constant) / 1.0`. When `x == constant` that is `0.0`. Writing
`0.0` into the scaled column therefore presents each model with precisely the value it
was trained on. Measured: the four constants are all `0.0` in the shipped
`bundle_v1` preprocessor.

## Measured consequences

`python -m training.evaluation.diagnose_constant_features --corpus both --limit 40`,
→ `reports/phase2/constant_feature_diagnosis.json`. 80 real benign files from this
machine (40 `C:\Windows\System32` executables + 40 installers, uninstallers, updaters
and redistributables from Program Files), each scored **twice in one process** — once
with `_neutralise_degenerate` monkeypatched to the identity, reproducing the unfixed
behaviour, and once as shipped. Both passes run through `InferenceEngine.predict`, so
neither figure is a reimplementation of the pipeline, and the only difference between
the two columns is the one method under test. Extraction is cached per file, so both
modes see byte-identical inputs.

| Measurement | Before | After |
| --- | --- | --- |
| TabNet distinct calibrated outputs | 2 | **12** |
| TabNet min / max | 0.000000 / 0.019231 | 0.000000 / **0.970297** |
| XGBoost distinct calibrated outputs | 8 | 8 |
| XGBoost min / max | 0.000000 / 0.242857 | 0.000000 / 0.242857 |
| Ensemble distinct outputs | 9 | **28** |
| Ensemble max | 0.182143 | 0.278047 |
| Scaled feature value min / max | -3.145 / **5.369e+09** | -3.145 / **20.62** |
| TabNet raw logit gap (malicious - benign) | -1.898e+10 .. -4.06 | **-15.64 .. 5.184** |
| Files flagged / FPR | 0 / 0.00% | 0 / 0.00% |
| `models_agreed` | 80 / 80 | 75 / 80 |
| Verdict changes between the two modes | — | 0 |

What each row establishes:

- **The saturation is gone.** TabNet produced 2 distinct values over 80 files unfixed
  and 12 fixed, and its raw logit gap returns from -1.9e10 to a range that *includes
  positive values* — softmax is no longer pinned.
- **§3's diagnosis was exactly right.** XGBoost's outputs are bit-identical in both
  modes. The mismatch only ever damaged the network, as predicted by tree
  scale-invariance.
- **The magnitude problem is real and is what caused it.** The scaled vector reached
  5.369e+09 unfixed against 20.62 fixed.
- **The 0.7500 ceiling no longer binds.** That figure was the ensemble's value with
  TabNet pinned at 0; TabNet is not pinned now, so the reachable maximum is 1.0. The
  measured maximum over real benign files is 0.278047, well below the 0.7358 threshold.
- **No regression on benign files.** 0 verdict changes, FPR 0.00% in both modes.

## Consequences

- **The 23-feature contract is preserved.** No feature is reordered, renamed or removed,
  so A-1 holds and every existing model artifact stays loadable.
- **17% of the feature set still carries no information to either model**, exactly as
  `docs/limitations.md` §2 states. This ADR fixes the *mismatch*, not the *missing
  data*. The only real fix for the latter is a training table where those four columns
  have values, which means raw binaries.
- **The mechanism is silent by construction.** `grep` found no reference to it outside
  `preprocess.py` before this ADR: no metadata record, no mention in the limitations
  document, and no indication in the scan report. That is why this ADR exists and why
  the report-marking requirement below is part of the decision rather than a follow-up.
- **The ensemble weight and threshold are now stale, and this is the most important
  consequence.** TabNet's highest output on a *real benign Windows binary* is
  **0.970297**, against XGBoost's 0.242857 maximum on the same corpus, and
  `models_agreed` fell from 80/80 to 75/80. TabNet is no longer contributing nothing; it
  is contributing confident false positives, suppressed only by the 0.75 XGBoost weight.
  Both the weight and the 0.7358 threshold were tuned on validation data where TabNet
  was effectively a constant 0 — they are tuned for a model that no longer exists.
  **Retuning both on validation is a requirement of the next training phase, not an
  optional refinement**, and the 0.00% FPR above is a property of the weighting rather
  than evidence of precision.
- **`models_agreed` changes meaning.** §3 noted the flag was misleading because TabNet
  was stuck at 0. It is no longer stuck, so a disagreement is now a real disagreement —
  but on this corpus every one of the 5 is TabNet wrongly scoring a benign file high,
  which is information about TabNet, not about the file.
- **The hard-benign FPR remains unproven as a precision claim.** Nothing here measures
  the true-positive rate on ransomware; that needs the labelled data built in Phase 1.

## Alternatives considered

- **Drop the four features from the contract (23 → 19).** Rejected, and it was the
  closest call. It is the honest minimal model and would remove the mismatch at the
  source rather than papering over it. Rejected because A-1 freezes the contract after
  Phase 3 and every trained artifact, the golden vector, the regression probe vectors
  and the exported bundle assume the exact 23-feature order; the change would invalidate
  all of them for no gain in model quality, since a constant column contributes nothing
  either way. If the project ever retrains on raw binaries, those four columns carry
  genuine signal and dropping them would have been the wrong permanent choice.
- **Clip or renormalise the out-of-range values at inference.** Rejected: it invents a
  distribution the models never saw. A clipped `image_base` is still not the constant
  the network was trained on, so saturation would only be reduced, not removed, and the
  amount of reduction would be an arbitrary tuning constant.
- **Hardcode the four known feature names.** Rejected: the mechanism keys off
  `var_ == 0` in the fitted artifact instead, so it is correct for any preprocessor and
  silently disappears when fit on better data. A hardcoded list would quietly
  neutralise four informative features the day the training data improves — the worst
  possible failure mode, because it would look like it was working.
- **Leave it and document it.** Rejected. It was already documented, in
  `docs/limitations.md` §3, with measurements — and the detector still could not fire.
  Documentation is not a substitute for a working operating point.
