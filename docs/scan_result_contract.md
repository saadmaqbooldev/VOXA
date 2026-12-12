# `ScanResult` contract v1.0.0 (SP-3)

Per roadmap §Synchronisation points: *"SP-3 · `ScanResult` contract — before 7.1
starts — every field the UI will render, fixed, so UI and backend can diverge
safely."*

**Status:** frozen 2026-10-02, before Chunk 7.1.

The single source of truth in code is
`voxa/core/models/scan_result.py::ScanResult`. This document is the
human-readable companion; if the two disagree, the code wins and this file is
stale and must be fixed. The same arrangement as `docs/feature_spec.md` for
SP-1.

## What "frozen" means here, mechanically

A comment saying "frozen" freezes nothing, so the freeze is three artifacts a
change has to pass through:

| Artifact | Pins |
| --- | --- |
| `SCAN_RESULT_FIELDS` / `EXPLANATION_FIELDS` (literal tuples in the module) | The field sets and their declaration order |
| `docs/scan_result_schema.json` (committed JSON Schema) | Every type, `Literal` member, default and nested model |
| `SCAN_RESULT_SCHEMA_VERSION` | The version a UI can check against |

`tests/unit/test_scan_result_contract.py` asserts the model still matches all
three. Renaming a field, changing a type, or adding one therefore means editing
the manifest, regenerating the schema, and bumping the version — three
deliberate acts, where otherwise it would have been one silent one that breaks
the GUI at runtime.

Regenerate the schema with:

```
python -c "import json;from voxa.core.models.scan_result import ScanResult;\
print(json.dumps(ScanResult.model_json_schema(), indent=2, sort_keys=True))" \
  > docs/scan_result_schema.json
```

`SCAN_RESULT_SCHEMA_VERSION` is deliberately independent of
`FEATURE_SPEC_VERSION` (the 23-feature contract, SP-1) and of a bundle's
`model_version`: a UI can be compatible with one and not another, so they
version separately.

## The fields

### File information (FR-8)

| Field | Type | Meaning / rendering note |
| --- | --- | --- |
| `file_name` | `str` | Base name only. Safe to show; never a path the UI should resolve. |
| `file_path` | `str` | The path as given to `scan()`. May be absolute or relative. |
| `sha256` | `str` | Lowercase hex. **May be `""`** on an error result whose bytes were unreadable — render "unavailable", not an empty field. |
| `file_size` | `int` | Bytes. `0` on an error result where `stat()` failed. |
| `scanned_at` | `datetime` | Naive UTC (`datetime.now(UTC)` with `tzinfo` stripped), because SQLite stores no offset. A UI showing local time must convert explicitly. |

### Verdict and confidence (FR-3, FR-8)

| Field | Type | Meaning / rendering note |
| --- | --- | --- |
| `verdict` | `"ransomware" \| "benign" \| "error"` | **The only field to branch on.** |
| `ensemble_confidence` | `float` 0.0–1.0 | The *calibrated* ensemble probability, never a raw score. On an error result it is `0.0` as a placeholder — a UI must not render that as "0% likely ransomware". |
| `xgb_probability` | `float` 0.0–1.0 | Calibrated XGBoost probability, shown **separately** so the hybrid nature is visible (Chunk 7.2 task 3). |
| `tabnet_probability` | `float` 0.0–1.0 | Calibrated TabNet probability, likewise. |
| `models_agreed` | `bool` | `False` when the two calibrated probabilities differ by ≥ 0.3 (`voxa/core/ensemble.py::DISAGREEMENT_THRESHOLD`). A disagreement is worth surfacing, not hiding. |

Note that `verdict` is **not** recomputable from `ensemble_confidence` without
the threshold, which `ScanResult` does not carry (it lives on
`PredictionResult.threshold` and in the bundle manifest). A UI must render
`verdict` as given rather than comparing the confidence to a hardcoded 0.5 —
the operating threshold is 0.7358, not a half.

### Provenance

| Field | Type | Meaning / rendering note |
| --- | --- | --- |
| `model_version` | `str` | Which artifact bundle produced this. `"fake"` marks a result from `voxa/testing/fakes.py` and is never a real scan. |
| `spec_version` | `str` | The frozen feature-spec version (SP-1) the features were extracted under. |
| `duration_ms` | `float` | Wall-clock total for the whole scan, measured by the orchestrator. |
| `timings` | `StageTimings` | Per-stage breakdown: `extraction_ms`, `preprocess_ms`, `xgboost_ms`, `tabnet_ms`, `ensemble_ms`, `explain_ms`, plus a `total_ms` property. **A stage left at `0.0` means "not run by this caller", not "took no time"** — and rows written before migration `79f19d71a8da` have all-zero timings because the column did not exist. |

`timings.total_ms` is the sum of the stages and will be slightly *less* than
`duration_ms`, which includes hashing, persistence and the orchestrator's own
overhead. They are not meant to be equal.

### Features and explanation

| Field | Type | Meaning / rendering note |
| --- | --- | --- |
| `features` | `dict[str, float]` | **Either all 23 `FEATURE_NAMES` in frozen order, or empty.** Validated; nothing in between is constructible. Empty is legitimate only on an error result. |
| `explanations` | `tuple[ExplanationEntry, ...]` | Ranked, best first, `rank` starting at 1. Normally the top 5; `()` on an error result or when explanation was switched off. |
| `suspicious_characteristics` | `tuple[str, ...]` | Already-rendered sentences from `voxa/core/rules.py`. Presented **alongside, never instead of**, the model output. An empty tuple means no heuristic fired, which is **not** the same as "safe". |
| `error_message` | `str \| None` | Populated only when `verdict == "error"`. It is the exception's `user_message` — short, non-technical, safe to show verbatim. Never a stack trace. |

### `ExplanationEntry`

The UI-facing explanation shape, which is what SP-3's *"Explainer (5.2) and GUI
(7.2) ... must agree on the `Explanation` shape"* refers to.

| Field | Type | Meaning |
| --- | --- | --- |
| `feature_name` | `str` | One of the 23. |
| `attribution_value` | `float` | Signed SHAP value: positive pushes toward ransomware, negative toward benign. Magnitude is comparable *within* one result, not across results. |
| `rank` | `int` | 1 = strongest contribution. |
| `rendered_text` | `str` | The plain-English sentence from `voxa/core/explanations/templates.py`, with TabNet's agreement appended when the attention mask concurs. Safe to show verbatim; contains no raw feature identifiers. |

This is deliberately narrower than `voxa.core.explain.FeatureAttribution`, which
the explainer produces: it is reduced to what the `scan_explanations` table has
columns for, so what the UI renders and what the history stores cannot diverge.
TabNet's agreement is folded into `rendered_text` rather than kept as a separate
boolean for the same reason.

## Rules a renderer must follow

1. **Branch on `verdict`, not on a number.** An error result carries zeros in
   every probability field.
2. **Never recompute the verdict** from `ensemble_confidence` against 0.5.
3. **Treat an empty `suspicious_characteristics` as "nothing fired"**, not as a
   clean bill of health.
4. **Show both model probabilities separately**, not only the ensemble — the
   hybrid design is a stated requirement and the interface should make it
   visible.
5. **`error_message` is already user-safe**; everything else that could reach a
   user goes through `voxa/core/exceptions.py`'s `user_message`, never
   `str(exception)`.
6. **Show the research-tool caution.** The proposal states VOXA is not a
   replacement for commercial antivirus; `voxa/ui/formatters.py::CAUTION` is the
   single wording both interfaces use.

## Building against the contract without the models

`voxa/testing/fakes.py` provides `fake_scan_result()`,
`fake_ransomware_result()`, `fake_error_result()` and a `FakeScanService` that
is interface-compatible with the real one for `scan`/`scan_batch`. This is the
roadmap's *"build the UI against a fake implementation"* recommendation.

By the time Phase 7 was reached the real `scan()` already worked, so these are
not standing in for missing functionality. They exist because the real service
loads a booster, a TabNet zip, two calibrators and a SHAP explainer on
construction — too expensive per CLI test — and because a UI test asserting on a
verdict should not depend on what the models happen to predict today. Every
value in them is **invented, not measured**, and every result carries
`model_version == "fake"` so none can be mistaken for or quoted as a real
result.

## Known limitation inherited by every consumer

Every probability in a real `ScanResult` comes from models trained on EMBER's
real malicious/benign label, used as a proxy: no BODMAS raw-binary corpus was
ever acquired, so no model in this project has been trained against a true
ransomware label. The contract and the interfaces are unaffected — they render
whatever the field contains — but the *meaning* of `ensemble_confidence` is
"probability of being malicious under a proxy label", and the Phase 8 evaluation
chapter is where that belongs in full.
