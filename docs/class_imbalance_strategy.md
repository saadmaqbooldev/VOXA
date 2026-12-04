# Class-imbalance strategy

Per roadmap Chunk 3.2, task 3. Decision only — no model is trained yet (Phase 4);
this fixes the strategy so Chunk 4.1/4.2 don't have to re-litigate it.

## The numbers

From the real random split (`data/processed/splits/random.json`, `training/data/splits.py`,
BODMAS ransomware-vs-benign, `SPLIT_SEED=42`), the training portion is:

| Class | Rows | Share |
| --- | --- | --- |
| Ransomware | 804 | 1.47% |
| Benign | 53,998 | 98.53% |

`scale_pos_weight = n_negative / n_positive = 53998 / 804 ≈ 67.16`

## Decision

**Weighting, not resampling**, per the roadmap's own recommendation:

- **XGBoost** (Chunk 4.1): `scale_pos_weight ≈ 67.16`, recomputed from whichever
  split scenario and fold is actually used for that training run (the number
  above is the random split's global train portion; the family-disjoint and
  temporal scenarios, and each of the 5 CV folds, will each have a slightly
  different ratio and must use their own, not this document's single number).
- **TabNet** (Chunk 4.2): class weights in the loss, same ratio, applied via
  whatever weighting mechanism `pytorch-tabnet` exposes at training time.
- **No SMOTE or other oversampling** in the primary training path. If SMOTE is
  trialled as a comparison (roadmap explicitly permits this), it is applied
  **inside each cross-validation fold only, after that fold's own split**, never
  before splitting and never on validation/test data — oversampling before
  splitting is a direct route to synthetic near-duplicates leaking across the
  train/test boundary, which would silently inflate every downstream metric.

## Why weighting over resampling here specifically

- A 67:1 imbalance is severe but not extreme enough to make weighting
  ineffective (that concern usually starts mattering past several hundred:1).
- Ransomware rows total only 1,148 across the *entire* dataset (`docs/family_mapping.md`).
  Oversampling this hard, this small a positive pool, especially combined with
  GandCrab alone being 83% of it, risks the model overfitting to
  GandCrab-specific artifacts rather than general ransomware structure — a
  concern the family-disjoint split (Chunk 3.1) exists specifically to catch,
  and weighting doesn't manufacture synthetic GandCrab-shaped rows the way
  SMOTE would.
- Weighting is also simpler to keep consistent across three split scenarios and
  five CV folds without a resampling step's own randomness adding another
  seed/reproducibility surface to manage.

## Open item

This document's `scale_pos_weight` numbers are computed from BODMAS's real
*labels* only (`training/data/splits.py`, no feature vectors needed). The actual
per-fold weights used at training time (Chunk 4.1/4.2) must be recomputed from
that fold's own real counts once training begins, not copied from this file.
