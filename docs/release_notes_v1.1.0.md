# VOXA v1.1.0 — release notes (DRAFT, not yet tagged)

Supersedes `docs/release_notes_v1.0.0.md`, which describes a build that is no longer the
one in `dist/`. Those notes are kept, not deleted: they are the record of what was
shipped and what was wrong with it.

> **This release has not been tagged or published.** The archive is built and verified.
> Three preconditions remain unmet — see [Why this is not tagged](#why-this-is-not-tagged).

**Every number below was read from a command's output.** Where a figure from v1.0.0 was
not re-measured against this bundle, it is marked *not measured for this release* rather
than carried over. Three of v1.0.0's headline figures were invalidated by the model
change and would now be wrong.

---

## Why there is a v1.1.0 at all

v1.0.0 shipped `bundle_v1`, whose central limitation was stated plainly in its own notes:
**no model in it had been trained on a ransomware label.** It answered "does this
structure resemble generically-malicious software?" The TabNet half of the ensemble was
additionally saturated — one distinct output across 40 real binaries — which reduced the
ensemble to `0.75 x xgb_calibrated` against a 0.7358 threshold, so the tool flagged
almost nothing.

Both defects are fixed. This is not a patch release; **the shipped models are different
models, trained on a different label.**

| | v1.0.0 | v1.1.0 |
| --- | --- | --- |
| bundle | `bundle_v1` | **`bundle_v3`** |
| label | EMBER binary malicious/benign (proxy) | **EMBER `avclass` family vs. a 22-family ransomware allow-list** |
| TabNet | saturated; 1 distinct output | **working; PR-AUC 0.9563 alone** |
| threshold | 0.7358 | **0.5000** |
| ensemble ceiling | 0.7500 | none |

The label change is the substantive one. `docs/ransomware_dataset.md` and
`docs/research_results.md` §1 document how it was derived; `docs/limitations.md` §1 is
marked RESOLVED with the retraction dated.

## What VOXA is

A pre-execution ransomware triage tool for Windows PE files. It reads a file's structure
— 23 frozen header, section, import and resource features — and returns a calibrated
probability with a ranked, plain-English explanation of what drove it. **It never
executes the file it analyses.**

It is a final-year research project, not a security product.

## Supported platform

- **Windows 10 or 11, 64-bit.** No other platform is supported or tested.
- **No Python required** for the packaged build.
- **No network required, ever.** There is no network call in the scanning path; that is a
  documented requirement (FR-7), not a setting. The web interface binds to loopback only
  and refuses any other address.

## What is in this release

| Component | Detail |
| --- | --- |
| Desktop GUI | Drag-and-drop scan view: verdict badge, calibrated confidence gauge marked with the operating threshold, both model scores shown separately, top-5 SHAP contributions as a diverging bar chart with a sentence beside each, collapsible rule findings, 23-feature table; history tab with sort, search by name or SHA-256, verdict and date filters, aggregate statistics, delete and bulk clear |
| **Web interface** | **Rebuilt in this release.** Single local page, zero external references, driven entirely by the API: model card, abstain band, SHAP waterfall, an evasion demonstration that appends bytes in the browser, and a reproducibility panel. It states no metric it did not fetch — enforced by 10 tests over the shipped asset, not by review |
| Command line | `scan`, `scan-dir`, `history`, `show`, `export`, `version`, `gui`, `serve`, with `--json` throughout; exit codes 0 benign / 1 ransomware / 2 error |
| Reports | One-page PDF and JSON export of any scan, from either interface |
| Storage | Local SQLite history at `%LOCALAPPDATA%\VOXA`, migrated with Alembic |
| Models | XGBoost + TabNet, isotonic-calibrated, `weighted` ensemble at XGBoost weight **0.95**, operating threshold **0.5000** |

## Measured performance

From `models/bundle_v3.json`, measured on the held-out random test split
(**n = 68,751**, of which **1,693 positives**, 2.46%):

| Measurement | Value |
| --- | --- |
| PR-AUC | **0.9888** |
| ROC-AUC | 0.9986 |
| Precision | 0.9825 |
| Recall | 0.9622 |
| F1 | 0.9722 |
| False-positive rate | **0.00043** (29 of 67,058 benign) |
| False-negative rate | 0.0378 (64 of 1,693) |
| Brier score | 0.00106 |
| Confusion | TP 1,629 · FP 29 · FN 64 · TN 67,029 |

### The same models on harder questions

This table is the one that should be read before trusting the one above it. PR-AUC,
mean ± SD over 5 seeds, from `docs/research_results.md` §2:

| split | question | ensemble PR-AUC |
| --- | --- | --- |
| random | families seen in training | **0.9887 ± 0.0013** |
| temporal | a later time period | 0.9304 ± 0.0106 |
| unseen-family | 10 families held out entirely | **0.5349 ± 0.0169** |
| family-disjoint | no family shared with training | **0.1905 ± 0.0973** |

**Recall on ransomware families absent from training is 0.42.** On fully
family-disjoint splits XGBoost's F1 is **0.0005**, with recall 0.0000 on four of five
seeds — on families it has not seen, the model does not flag with low confidence, it does
not flag at all.

### Build and archive

| | |
| --- | --- |
| Installed size | 1,087.1 MB across 15,978 files |
| Archive | 441.4 MB, 17,151 entries, every entry verified |
| Test suite | **845 passing, 1 documented xfail** |

### Not measured for this release

Stated rather than carried over from v1.0.0, because the models changed and TabNet now
actually computes a forward pass where before it short-circuited:

- **Scan latency.** v1.0.0 measured 258 ms warm / ~5.7 s first scan. Not re-measured
  against `bundle_v3`.
- **Cold start.** v1.0.0 measured 0.62 s. **Not measurable on the build host at all** —
  see Finding 18 below.
- **Coverage percentage.** Not re-measured.

## Known limitations

`docs/limitations.md` carries all twelve with the measurement behind each. The ones that
change what this release can be used for:

### 1. It does not generalise to families it has not seen

This is now the headline limitation, replacing the label defect. See the table above.
A ransomware family not represented in EMBER 2018's 14 in-scope families is, in
practice, outside what this tool detects. `docs/limitations.md` §4 carries this in
full, including the measurement that reversed the project's earlier conclusion: on the
old malicious/benign label, family degradation looked mild (0.0121 AUC); on the
ransomware label it is severe.

### 2. ~37% of the positive class is a polymorphic file-infector hybrid

`virlock` contributes 36.8% of curated positives because it rewrites itself per
infection and so survives deduplication almost intact, while `cerber` and `gandcrab`
collapse by 65–71%. **Some measured performance may be infector recognition rather than
ransomware recognition.** Reported as a confound, not resolved.

### 3. The ensemble is not measurably better at classifying

Across 20 runs, McNemar's exact test found **no statistically defensible F1 gain for any
ensemble over XGBoost alone** at the deployed threshold, and a significant *loss* on two
temporal runs (−0.0192 and −0.0313). The ensemble improves **ranking** (PR-AUC 0.9865 →
0.9888), which is what the calibrated score and the abstain band depend on, so it is
retained — with the caveat recorded in the manifest itself.

### 4. VOXA measures the stub, not the cargo

Appending 1 MB of data to a file changes the score by **exactly 0.0000**: no feature
measures real file length. The web interface now demonstrates this deliberately rather
than leaving it in a document.

### Also still true

- `signature_present` is blind to Windows catalog signing — only 3 of 12 System32
  executables read as signed. It is a statistical feature, **never a trust signal**.
- Files above roughly **19 MB exceed the 5-second budget** while the size cap accepts
  100 MB.
- `docs/robustness_report.md` **cannot be regenerated** — the script that produced it
  does not survive; it is marked unregenerable rather than silently reused.
- **No user acceptance testing has been run.** `docs/uat_plan.md` exists; the sessions
  need real testers.

## Finding 18 — the frozen executable has not been proven to start

The build host runs Windows Application Control in enforcement and **refuses to execute
`voxa.exe`**:

```
Program 'voxa.exe' failed to run: An Application Control policy has blocked this file
```

The same policy blocks `mypy` and the `hypothesis` native extension, so every commit in
this release is type-unchecked and one property-test module is unrun. Both are stated in
the commit messages.

So the obvious proof — run it and scan a known sample — is unavailable here. In its place,
`scripts/package_release.py` hashes **every bundled model artifact against its
counterpart in `models/`**: **6/6 match.** A name is not a model; a matching digest on
every artifact shows the frozen application will load exactly the weights evaluated
above.

**What is proven:** the source build works (845 tests), and the frozen build contains the
right code and the right weights. **What is not proven, and cannot be from this machine:**
that it starts and scans correctly. That is Chunk 9.2's clean-VM criterion and it remains
open. It is not reported as done.

## Demonstrating a positive verdict

`scripts/build_demo_sample.py` builds an **inert** PE whose structure sits at the
per-feature median of the 8,462 ransomware training rows. Measured, not targeted:

| | |
| --- | --- |
| size | 1,826,304 bytes |
| sha256 | `df5ba15862eb107c0185b5372078177e223bbce8777695afea24d07c65615640` |
| XGBoost | 0.906250 |
| TabNet | 0.040323 |
| **ensemble** | **0.862954** |
| **verdict** | **RANSOMWARE** |

Its entry point is a single `RET`; no code calls any import; the high-entropy sections are
seeded SHA-256 output, not a packed payload. It works because VOXA is a static structural
classifier — **a file whose structure sits where ransomware sits is classified as
ransomware regardless of what its code does.** That is a real property of the tool, and
being able to show it is worth more than a demo that only ever says "benign".

The two models also disagree on it (0.906 vs 0.040), so this one file exercises the
`models_agreed` flag as well.

## Installation

See `docs/installation.md`. Extract the zip anywhere writable and run `voxa.exe`. Expect
a SmartScreen warning — the executable is unsigned, which costs money this project does
not have. That warning means Windows has not seen the file before, not that it detected
anything.

## Verifying the download

Archive `VOXA-v1.1.0-windows-x64.zip`, **441.4 MB**, compressed from 1,087.1 MB.
SHA-256, also in `dist/CHECKSUMS.sha256`:

```
f6506d724437e63467913dd6bf4433dbf32a25872754627bd3d6712068022be2
```

Check it before extracting:

```powershell
(Get-FileHash .\VOXA-v1.1.0-windows-x64.zip -Algorithm SHA256).Hash.ToLower()
```

**How this digest was produced, and why that matters.** The v1.0.0 archive was zipped by
hand, and the first two checksums computed for it **disagreed with each other** — both
were taken while `shutil.make_archive` was still flushing. Publishing the first would
have shipped a digest that fails verification for every downloader.
`scripts/package_release.py` now verifies every zip entry with `zipfile.testzip()`,
hashes the archive **twice** and refuses to write a digest if the two disagree. The
digest above survived that, and was independently re-verified from disk afterwards.

Model artifacts ship inside the archive and are **never** committed to Git history
(ADR-0003).

## Licensing — still unresolved

**The repository has no LICENSE file.** By default that means all rights reserved, which
may or may not be intended for a university project. This must be settled before anything
is published, and it is not a decision a tool should make.

| Dataset | Licence | Used for |
| --- | --- | --- |
| EMBER 2018 | MIT | The features and labels the shipped models were trained on |
| BODMAS | Research use; cite the DLS'21 paper | Split construction and family metadata only |

The shipped artifacts derive from EMBER (MIT), so they are not encumbered by BODMAS's
research-use restriction, and no BODMAS-derived data is in the release. Both papers must
be cited in the final report regardless. Institutional IP terms may override any choice
made here — confirm before publishing.

---

## Why this is not tagged

| Precondition | Status |
| --- | --- |
| Packaged build | **Done and verified.** Carries `bundle_v3`, 6/6 artifacts digest-matched, archive entry-verified and checksummed |
| Clean-VM validation | **Not done.** Blocked twice over: no VM, and Application Control refuses the executable on this host |
| UAT (5–8 testers) | **Not done.** Plan exists; needs testers and a machine that will run the build |
| LICENCE | **Not decided.** |

Unlike v1.0.0, the reproducibility objection no longer applies: the working tree is
committed, and `docs/research_results.md` names the commit (`b7490bf`) that produced every
measurement in it. A fresh clone reproduces the code and the reports but must re-export
the bundle (~85 min), because `models/` is gitignored by ADR-0003 — that is a documented
consequence of the artifact policy, not an accident.

**What tagging now would freeze:** a tool that is strong on families it has seen
(PR-AUC 0.9888), weak on families it has not (0.5349), near-blind on fully novel ones
(0.1905), and whose executable has never been observed to start. Each of those is
measured and written down. Tagging is a decision to make deliberately with those four
facts in view, not by default.
