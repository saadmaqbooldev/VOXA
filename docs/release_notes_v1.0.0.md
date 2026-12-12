# VOXA v1.0.0 — release notes (DRAFT, not yet tagged)

> **SUPERSEDED on 2026-12-12 by `docs/release_notes_v1.1.0.md`.** This file describes
> `bundle_v1`, which is no longer the build in `dist/`. It is kept, not deleted, because
> it is the record of what was shipped and of what was wrong with it — the proxy label
> and the saturated TabNet are both named here in the project's own words, before they
> were fixed.
>
> **Do not read any number below as current.** Three in particular are now wrong: the
> threshold (0.7358, now 0.5000), the archive digest, and the false-positive rate, which
> was close to arithmetically guaranteed under the defect described in limitation 2.

Roadmap Chunk 9.3 task 1.

> **This release has not been tagged or published.** The notes are written and
> the archive is built, but three of the chunk's own preconditions are unmet —
> see §Why this is not tagged at the end. Nothing has been pushed.

---

## What VOXA is

A pre-execution ransomware triage tool for Windows PE files. It reads a file's
structure — 23 frozen header, section, import and resource features — and returns
a calibrated probability with a ranked, plain-English explanation of what drove
it. It never executes the file it analyses.

It is a final-year research project, not a security product.

## Supported platform

- **Windows 10 or 11, 64-bit.** No other platform is supported or tested.
- **No Python required** for the packaged build.
- **No network required, ever.** There is no network call anywhere in the
  scanning path; that is a documented requirement, not a setting.

## What is in this release

| Component | Detail |
| --- | --- |
| Desktop GUI | Drag-and-drop scan view with verdict badge, calibrated confidence gauge marked with the operating threshold, both model scores shown separately, top-5 SHAP contributions as a diverging bar chart with a sentence beside each, collapsible rule findings and 23-feature table; plus a history tab with sort, search by name or SHA-256, verdict and date filters, aggregate statistics, delete and bulk clear |
| Command line | `scan`, `scan-dir`, `history`, `show`, `export`, `version`, `gui`, with `--json` throughout and exit codes 0 benign / 1 ransomware / 2 error |
| Reports | One-page PDF and JSON export of any scan, from either interface |
| Storage | Local SQLite history at `%LOCALAPPDATA%\VOXA`, migrated with Alembic |
| Models | XGBoost (351 rounds) + TabNet ensemble, isotonic-calibrated, operating threshold 0.7358 |

## Measured performance

| Measurement | Value |
| --- | --- |
| Typical scan (warm, ~300 KB file) | 258 ms |
| Scan budget (charter) | 5,000 ms |
| First scan of a session | ~5.7 s, dominated by model loading |
| Bundle size | 1,082 MB across 15,944 files |
| Cold start (`voxa.exe version`) | 0.62 s |
| Test suite | 584 passing, 1 documented xfail |
| Coverage | 97.8% overall, 97% on `voxa/core` |

## Known limitations

Read `docs/limitations.md` for all ten with the measurements behind them. The
three that change what this release can be used for:

### 1. No model here was trained on a ransomware label

BODMAS carries the ransomware label but shipped only pre-vectorized hashed
features, and its raw binaries were never obtained. EMBER ships raw named fields
but only a malicious/benign label. **Every probability answers "does this
structure resemble generically-malicious software?", not "is this ransomware?"**

This affects what every number in this release *means*. It does not affect
whether the pipeline works.

### 2. The TabNet model contributes nothing on realistic inputs

Measured across 40 real binaries, TabNet produced **one distinct output
(0.0000)** against XGBoost's eight. It is saturated, not broken: four of the 23
features were constant during training (they cannot be reconstructed from
EMBER's raw JSONL), so the preprocessor records zero variance for them and real
values arrive unscaled — magnitudes up to 5.37e9 where scaled features sit within
roughly ±5. Trees are scale-invariant; the neural network saturates.

The arithmetic consequence: the ensemble reduces to `0.75 × xgb_calibrated`, so
its **ceiling is 0.7500 against a threshold of 0.7358**, and flagging a file
needs a calibrated XGBoost score of at least 0.9811. **In practice this release
flags very little.** The 0.00% false-positive rate below should be read in that
light.

### 3. Temporal generalisation is poor

Training on two months and testing on a later one costs **0.1098 ROC-AUC**, and
at the 2% false-positive cap the miss rate rises from **21.6% to 76.6%**. Family
generalisation is good by contrast (0.0121 AUC to hold out 117 of 494 families).

### Also measured

- **0.00% false-positive rate** on 39 real installers and self-extractors, and on
  a 60-file System32 control. Given limitation 2, that is close to arithmetically
  guaranteed and is not evidence of precision.
- **Appending 1 MB of data to a file changes the score by exactly 0.0000**, since
  no feature measures real file length. VOXA measures the stub, not the cargo.
- Files above roughly **19 MB exceed the 5-second budget** (extraction costs
  ~256 ms/MB) while the size cap accepts 100 MB.
- `signature_present` is blind to Windows catalog signing — only 3 of 12 System32
  executables read as signed. It is a statistical feature, never a trust signal.
- **No user acceptance testing has been run.** The plan exists
  (`docs/uat_plan.md`); the sessions need a packaged build and real testers.

## Installation

See `docs/installation.md`. In short: extract the zip anywhere writable and run
`voxa.exe`. Expect a SmartScreen warning — the executable is unsigned, which
costs money this project does not have. That warning means Windows has not seen
the file before, not that it detected anything.

## Licensing — unresolved, needs a decision

**The repository has no LICENSE file.** By default that means all rights
reserved, which may or may not be what is intended for a university project. This
has to be settled before anything is published, and it is not a decision that
should be made casually or by a tool.

Dataset positions, as recorded in `docs/datasets.md`:

| Dataset | Licence | Used for |
| --- | --- | --- |
| EMBER 2018 | MIT | The features and labels the shipped models were trained on |
| BODMAS | Research use; cite the DLS'21 paper | Split construction and family metadata only |

The shipped model artifacts derive from EMBER, which is MIT, so the artifacts
themselves are not encumbered by BODMAS's research-use restriction. BODMAS
metadata informed the split design but no BODMAS-derived data is in the release.
Both papers must be cited in the final report regardless.

A university project may also have institutional IP terms that override any
licence chosen here. Confirm before publishing.

## Verifying the download

Archive: `VOXA-v1.0.0-windows-x64.zip`, **241.5 MB** compressed from a 1,082 MB
folder. SHA-256, also in `dist/CHECKSUMS.sha256`:

```
4d6ae1cf59df24872b64616076ed291d73afa1a7634c135e1a011a7d689f8b17
```

Check it before extracting:

```powershell
Get-FileHash .\VOXA-v1.0.0-windows-x64.zip -Algorithm SHA256
```

Model artifacts ship inside the archive as release assets and are **never**
committed to Git history (ADR-0003).

---

## Why this is not tagged

Chunk 9.3 is BLOCKING on 9.1, 9.2 and 8.4. Current state:

| Precondition | Status |
| --- | --- |
| Chunk 9.2 — model versioning | **Done.** Metadata sidecars, promotion gate, retraining docs |
| Chunk 9.1 — packaged build | **Partly.** The build works and is verified extensively on the development machine, but the chunk's validation is a run on a clean, network-disabled VM, which has not happened |
| Chunk 8.4 — UAT | **Not done.** Needs 5–8 testers and the packaged build; blocked on 9.1 |

Two further reasons, both decisions rather than tasks:

1. **The TabNet defect is unresolved.** Tagging v1.0.0 freezes it into a
   versioned artifact that others may download. Either fix it, re-tune the
   threshold against actual deployed behaviour, or tag with the limitation stated
   — but that is a choice to make deliberately, not by default.
2. **The licence is unsettled**, see above.

Chunk 9.3's Definition of Done is "a fresh clone at the tag reproduces the
build". That is currently **false for a different reason worth stating**: the
working tree holds 120 uncommitted files, so no commit in history contains the
code that produced these artifacts. The metadata sidecars record this honestly
rather than naming a commit that would not reproduce anything. Committing the
work is a prerequisite for a meaningful tag.
