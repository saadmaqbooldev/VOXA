# Fix progress

Working file for the fix plan in `VOXA_fix_prompt.md`. **Read this first in every new
session.** Branch: `fix/ransomware-labels`.

Working rule in force: the operator runs every command; the assistant only reads and
edits files. Every number that lands in a doc must come from pasted run output.

---

## Status summary

| Phase | State |
| --- | --- |
| 1. Ransomware labels from EMBER | **REBUILT AND MEASURED (2026-12-09).** 13,510 raw / **8,462 curated** ransomware, 335,293 benign, 14 families, `wannacry` down from 63.1% to 39.8%. See "Block 1 RESULT" at the end of this file. Two open items: `docs/family_mapping.md` states two counts this run disproves (Finding 10), and **Decision 5's effect is still unmeasured** — run `scripts/verify_api_keyword_delta.py` |
| 2. Constant features / TabNet saturation | CODE COMPLETE + MEASURED — awaiting the full-suite run and the commit |
| 3. Train and evaluate | **RE-RUN COMPLETE AND MEASURED (2026-12-09).** Stage C, D and the ablation on the rebuilt label. Family-split SD collapsed +/-0.3228 -> +/-0.0973 (the re-run's purpose, confirmed); unseen_family 0.4968 -> 0.5349 on an unchanged holdout. Findings 12-15 recorded; see "Block 2 RESULT" at the end of this file |
| 4. BODMAS temporal test (optional) | APPROVED — scripts written and lint-clean, **no unit tests yet**, index verification needs a separate venv |
| 5. Reproducibility + docs | **step 2 DONE — `bundle_v3` exported and live (2026-12-10)**, baseline re-recorded, suite 815 passed / 1 failed / 1 xfailed, and the one failure fixed (Finding 16). TabNet is no longer saturated, so `limitations.md` §2 needs rewriting not updating. **Steps 1, 3 and 4 remain**: `run_research_experiments.py`, the doc rewrite, `docs/research_results.md` |
| 6. Web UI rebuild (FYP demo) | APPROVED — plan recorded below, runs in parallel with the re-run |

Results measured and recorded in this file (Phase 1 dataset counts, Phase 2 before/after
tables, Phase 3 stages A-C). **No number has yet been written into any published doc**
(`model_evaluation.md`, `ensemble_results.md`, `limitations.md`, …); that is Phase 5.

---

## Understanding of the project (recorded so a new session need not re-read everything)

- VOXA is a static, offline, pre-execution PE detector: 23 frozen features
  (`voxa/core/features/spec.py`, `FEATURE_SPEC_VERSION = "1.0.0"`, ADR A-1), XGBoost +
  TabNet, weighted ensemble, isotonic calibration, SHAP.
- `docs/limitations.md` is the honest ledger. The four load-bearing facts:
  1. §1 no model was ever trained on a ransomware label;
  2. §2 four features (`address_of_entry_point`, `image_base`,
     `size_of_initialized_data`, `size_of_uninitialized_data`) have no EMBER
     reconstruction path, so they are all-NaN in training, imputed to a constant 0.0,
     `var_ = 0`, `scale_ = 1.0`;
  3. §3 TabNet therefore saturates to exactly 0.0000 on real files, capping the
     weighted ensemble at 0.7500 against a 0.7358 threshold — the measured 0.00% FPR
     is an artifact of a detector that cannot fire;
  4. §4 evaluation used ~12,000 rows / a 1,500-row test set, not the full data.
- The premise of §1 is only half true. `training/data/ember_feature_proxy.py::reconstruct`
  already reads `record["avclass"]`, the AVClass family name present on every malicious
  EMBER 2018 record, and discards it. EMBER's *`label`* has no ransomware distinction;
  its *`avclass`* does. The same 21-family allow-list
  (`training/data/inventory.py::RANSOMWARE_FAMILIES`, rationale in
  `docs/family_mapping.md`) applies to those names. That is what Phase 1 exploits.
- Data layout note that shapes every Phase 1 command: **EMBER is still a compressed
  tarball** (`data/raw/ember/ember_dataset_2018_2.tar.bz2`, 1.7 GB, ~10 GB
  uncompressed, never extracted — `docs/datasets.md`). Members are streamed on demand.
  So Phase 1 is built around doing exactly **one** streaming pass.
- `voxa/core/preprocess.py` already has `degenerate_features` and
  `_neutralise_degenerate`. Phase 2 must start by reading what those already do before
  anything is added — part of the fix may already be in place at the preprocessor level
  and missing only at the inference/reporting level.

---

## Phase 1 — what is done

New file **`training/data/ember_ransomware.py`**. Two stages, because the expensive
pass must not be repeated for a curation decision:

- `--stage build` — one streaming pass over the tarball (`tarfile` mode `"r|bz2"`, so
  the archive is not scanned twice just to index members). Keeps benign (`label == 0`)
  and ransomware (`label == 1` and lower-cased `avclass` in the allow-list). Drops
  `label == -1` and all other malware; **other malware is never relabelled benign.**
  Features come from `reconstruct()`. Carries `sha256`, `avclass`, `appeared`,
  `source_member`, `feature_spec_version`. Writes
  `data/processed/ember_ransomware_raw_v1.0.0.parquet` in 25k-row chunks via
  `pyarrow.parquet.ParquetWriter` (streaming, so peak memory stays flat), plus
  `data/processed/ember_avclass_counts.csv` — a tally of **every** `avclass` name seen
  on a malicious row, which is what feeds the candidate table.
  - Speed: a byte-level regex reads `label`/`avclass` off the raw line and the full
    `json.loads` is skipped for rows that cannot be kept (~595k of 1M rows: 200k
    unlabeled + ~395k other malware). Falls back to a full parse whenever the regex
    does not match, so a format surprise degrades to "slower", never "wrong".
- `--stage curate` — reads that parquet (seconds) and applies, in order: operator
  `--exclude-families`; duplicate SHA-256 removal; removal of feature vectors carrying
  **both** labels (whole group dropped, not majority-voted); exact duplicate feature
  vector removal. Then counts per class / per family, surfaces candidates, assigns the
  unseen-family holdout, writes
  `data/processed/ember_ransomware_v1.0.0.parquet` and generates
  `docs/ransomware_dataset.md`. Every number in that doc comes from the run.
- Duplicate key = the feature columns that are not entirely null (so the four
  unreconstructable features are excluded rather than treated as equal-by-NaN), hashed
  with `pandas.util.hash_pandas_object` for speed; the ~4e-9 collision bound at 400k
  rows is recorded in the docstring.
- Nothing is ever added to or removed from the allow-list automatically. Two tables are
  printed for an operator decision: `avclass` names outside the allow-list matching
  ransomware-ish substrings (`cryptowall`, `teslacrypt`, … whatever EMBER actually
  holds), and allow-list families whose name is a *generic* detection label
  (`filecoder`, `stop`, `wanna`, `razy`, …). Exclusion happens only via
  `--exclude-families`.
- Unseen-family holdout (`select_holdout_families`) is deterministic and
  seed-independent: largest family never eligible, remaining families taken in
  **ascending** count (ties alphabetical) while the cumulative share stays ≤10% of
  ransomware rows. Ascending maximises how many families the test spans. 5% / 3-family
  figures are reported as `targets_met`, never enforced by breaking the cap. Holdout
  rows are **tagged** (`holdout_family`, `partition_role`), not removed.
- `--sample N` caps rows read **per JSONL member**, not globally — a global prefix cap
  would land entirely inside `train_features_0`, which is all benign and dated
  2006–2010 (`docs/limitations.md` §4), and would contain zero ransomware.

New file **`tests/unit/test_ember_ransomware.py`** — 30 test functions (39 cases with parametrisation), all on synthetic records
and frames, none touching the tarball, so the file runs in CI where `data/raw/` is
absent. Covers: the label rule (including that other malware never becomes benign, and
that every allow-list family classifies as ransomware), row shape against
`FEATURE_NAMES`, the byte prefilter agreeing with a full JSON parse, each dedup step and
their arithmetic consistency, conflicting-vector removal being total, candidate
surfacing never mutating the allow-list, holdout determinism / cap / ascending
preference, and `curate` + `build` end to end including chunk boundaries.

### Files changed in Phase 1

- `training/data/ember_ransomware.py` (new)
- `tests/unit/test_ember_ransomware.py` (new)
- `docs/fix_progress.md` (new, this file)

Not yet touched: `docs/ransomware_dataset.md` is **generated** by stage 2, so it does
not exist until the operator runs it.

---

## Commands the operator still has to run

PowerShell, from `D:\VOXA`, `.venv` active. Run in order; paste output back.

1. **Branch** (it already exists — do not re-create it).
   ```powershell
   git checkout fix/ransomware-labels
   git status -sb
   ```

2. **Tests (fast, no data needed).** Already verified: **39 passed**. Re-run only if
   you want to confirm it on your own shell. The two flags are host-policy
   workarounds, explained in the section above.
   ```powershell
   python -m pytest tests/unit/test_ember_ransomware.py -q --no-cov -p no:hypothesispytest
   ```

3. **Smoke build on a small sample** (~1–2 min; reads the first 5,000 records of each
   of the 7 JSONL members, so ~35,000 records). Expect a JSON summary with non-zero
   `benign_rows` and a small non-zero `ransomware_rows`.
   ```powershell
   python -m training.data.ember_ransomware --stage build --sample 5000 --raw-out data/processed/_smoke_raw.parquet
   ```

4. **Smoke curate on that sample** (seconds). Writes a throwaway doc so the real one is
   not overwritten with sample numbers.
   ```powershell
   python -m training.data.ember_ransomware --stage curate --raw-out data/processed/_smoke_raw.parquet --out data/processed/_smoke_final.parquet --doc docs/_smoke_ransomware_dataset.md
   ```

5. **Full build — the long run.** One streaming pass over all 1,000,000 records.
   Estimate **30–60 minutes** (bz2 decompression of ~10 GB is single-threaded and
   dominates; the prefilter removes most of the JSON parsing). Peak RAM **under
   ~1.5 GB** — rows are flushed to parquet every 25,000 and never all held in memory.
   Output parquet ≈ 60–100 MB.
   ```powershell
   python -m training.data.ember_ransomware --stage build
   ```

6. **Full curate.** Expect the class/family counts, the two candidate tables and the
   holdout choice. **Paste the whole JSON summary back**, and also:
   ```powershell
   python -m training.data.ember_ransomware --stage curate
   Get-Content data/processed/ember_avclass_counts.csv -TotalCount 40
   ```

7. **Clean up the smoke artifacts.**
   ```powershell
   Remove-Item data/processed/_smoke_raw.parquet, data/processed/_smoke_final.parquet, docs/_smoke_ransomware_dataset.md
   ```

8. **Full suite, then commit** (only after step 6's output has been reviewed — the
   candidate tables may lead to an `--exclude-families` re-run before the commit).
   ```powershell
   python -m pytest -q --ignore=tests/unit/test_validator_properties.py -p no:hypothesispytest
   git add training/data/ember_ransomware.py tests/unit/test_ember_ransomware.py docs/ransomware_dataset.md docs/fix_progress.md
   git commit -m "Phase 1: derive a ransomware label from EMBER avclass family names"
   ```

`data/processed/*.parquet` and `*.csv` must **not** be committed — check they are
gitignored before step 8.

---

## Host environment break found at the start of Phase 1 (not caused by Phase 1)

Windows Smart App Control / WDAC on this host returns *"An Application Control policy
has blocked this file"* for some native Python extensions. Measured, from the operator's
first run and a follow-up probe in `.venv`:

| Extension | State | Effect |
| --- | --- | --- |
| `pyarrow._fs` | **transient** — blocked on one attempt, imported on the next | None once retried. Verified in `.venv`: `pyarrow 25.0.1` imports, writes and reads parquet, and reads the existing `data/processed/features_system32_demo.parquet` (299, 31). |
| `coverage.tracer` (C tracer) | blocked | Warning only; coverage falls back to its pure-Python tracer, so `--cov` still works, just slower. |
| `hypothesis._native` | **blocked, no fallback** | `hypothesis/internal/floats.py` imports it unconditionally, so (a) `tests/unit/test_validator_properties.py` cannot be collected and (b) the hypothesis **pytest plugin** raises during `pytest_terminal_summary`, which crashes *every* pytest run in the repo, including runs of unrelated files. |

Consequences for the fix plan:

- `pyarrow` was a false alarm. Phase 1 writes parquet as specified. The import was made
  **lazy** anyway (`_pyarrow()`), so a repeat of the flake localises to the two
  functions that need Arrow instead of erroring all 39 tests in the new test module.
- Until hypothesis is fixed, every pytest invocation needs
  `-p no:hypothesispytest`, and `tests/unit/test_validator_properties.py` must be
  `--ignore`d. **This is a real gap in the "whole suite must pass" gate and is recorded
  here rather than papered over:** one property-test file is not being run.
- Proper fix, owed before Phase 5: downgrade the test-only dependency
  (`pip install "hypothesis<6.168"`, stepping further back if that release still ships
  `_native`), re-run the full suite, and update `requirements.lock`. Installed version
  at the time of writing: `hypothesis 6.168.3`.
- Single-file runs also need `--no-cov`, because `pyproject.toml`'s
  `addopts = "--cov=voxa --cov-report=term-missing --cov-fail-under=80"` fails the 80%
  gate on any partial run.

---

## Results reported by the operator

- `git checkout -b fix/ransomware-labels` → **`fatal: a branch named
  'fix/ransomware-labels' already exists`**. The branch pre-exists; use
  `git checkout fix/ransomware-labels`.
- `python -m pytest tests/unit/test_ember_ransomware.py -q` → collection
  `ImportError` on `pyarrow._fs`, then a crash in the hypothesis plugin. Diagnosed
  above; neither is a defect in the Phase 1 code.
- `tests/unit/test_ember_ransomware.py` with the two flags: **39 passed in 4.57s.**
- `git checkout fix/ransomware-labels` → "Already on 'fix/ransomware-labels'". The
  branch pre-existed and holds no Phase 1 commit yet; all Phase 1 files are untracked.
- **Smoke build, `--sample 5000` (35,000 records read, 3.5% of EMBER). The premise
  holds.**

  | Outcome | Rows |
  | --- | --- |
  | benign (`label == 0`) | 16,369 |
  | **ransomware (allow-list `avclass`)** | **286** |
  | dropped: unlabeled (`label == -1`) | 6,644 |
  | dropped: other malware | 11,701 |
  | distinct `avclass` names seen | 712 |

  Ransomware is **2.39% of malicious rows** (286 / 11,987). Prefilter skipped 18,345
  full JSON parses with **0 fallback parses**, so the byte-level `label`/`avclass`
  regexes matched every record — the fast path is exact on real EMBER data, not
  approximate. Extrapolated to EMBER's 800,000 labelled rows: roughly 400,000 benign
  and **9,000–10,000 ransomware rows**. `docs/limitations.md` §1 is fixable.

- **Allow-list spellings match EMBER's AVClass names.** 10 of 21 families present in
  the sample: `wannacry` 125, `gandcrab` 93, `cerber` 44, `gandcrypt` 11, `petya` 5,
  `tescrypt` 4, `crysis` / `jigsaw` / `locky` / `reveton` 1 each.

- **Candidate surfacing already found two real gaps** (sample counts; full counts
  pending, and **no change has been made to the allow-list**):
  - `virlock` (120) — VirLock, a documented polymorphic file-encrypting ransomware
    family, absent from the allow-list.
  - `teslacrypt` (2) — the allow-list carries `tescrypt` (Microsoft's name for
    TeslaCrypt) but not AVClass's `teslacrypt` spelling, so one family is being
    counted under one of its two names.
  - Also matched, and illustrating why the keyword list produces *candidates only*:
    `shylock` (2), a banking trojan that matched on the substring "lock".
  - Weaker/ambiguous matches at 1–5 rows each: `crytex`, `winlock`, `lockscreen`,
    `pornoblocker`, `cryptxxx`, `hydracrypt`, `crypmod`, `cryptos`, `cryptoload`,
    `vbcryptent`, `malwarecrypter`. The last three read as crypter/loader tooling,
    which `docs/family_mapping.md` already excludes by the same reasoning.

- **Smoke curate on the same sample. Stage 2 works end to end.** 16,655 rows in →
  15,738 out; 15,503 benign / 235 ransomware; 0 duplicate SHA-256; **0
  label-conflicting vectors**; 917 exact duplicate feature vectors removed; 82 distinct
  `appeared` months; holdout `targets_met: true` (7 families, 19 rows, 8.09%, with
  `wannacry` correctly held back as the largest family). Dedup used **19** feature
  columns, confirming the four unreconstructable ones are excluded from the key rather
  than treated as equal-by-NaN.

- **Finding worth carrying into the paper: duplicate removal is strongly
  class-dependent.** Ransomware lost 51 of 286 rows (17.8%); benign lost 866 of 16,369
  (5.3%) — a 3.4× difference. Polymorphic variants of one family collapse onto a single
  identical 19-feature vector, so this bounds what the frozen contract can resolve and
  should be read with `docs/limitations.md` §6. The code was changed to measure it
  (`rows_in_by_class` / `removed_share_by_class`, plus a table in the generated doc)
  **before** the full run, so the full numbers arrive in one pass. Unit tests now 41.

- **FULL BUILD, all 1,000,000 EMBER records.** 400,000 benign + **10,378 ransomware**
  kept; 200,000 unlabeled and 389,622 other-malware rows dropped; 2,900 distinct
  `avclass` names; 589,622 JSON parses skipped by the byte prefilter with **0 fallback
  parses**. Output `data/processed/ember_ransomware_raw_v1.0.0.parquet`.
  Ransomware = **2.60%** of the 400,000 malicious rows.

- **FULL CURATE.** `data/processed/ember_ransomware_v1.0.0.parquet`,
  `docs/ransomware_dataset.md` written. 410,378 rows in → **340,637 out: 335,293 benign
  / 5,344 ransomware** (62.7 : 1). 0 duplicate SHA-256. **2 label-conflicting vectors
  (5 rows).** 69,736 exact duplicate feature vectors removed. 141 distinct `appeared`
  months. Holdout: 10 families, 418 rows, **7.82%**, `targets_met: true`.
  13 of 21 allow-list families present.

- **The class-dependent dedup gap is far larger at full scale: ransomware loses 48.51%
  of its rows to duplicate feature vectors, benign loses 16.18%** (3.0×). Per family,
  from `ember_avclass_counts.csv` (raw) against the curated counts:

  | Family | Raw | After dedup | Survived |
  | --- | --- | --- | --- |
  | wannacry | 4,876 | 3,370 | 69.1% |
  | gandcrab | 2,992 | 1,037 | 34.7% |
  | cerber | 1,792 | 519 | 29.0% |
  | gandcrypt | 474 | 217 | 45.8% |
  | petya | 121 | 118 | 97.5% |
  | tescrypt | 39 | 2 | **5.1%** |
  | crysis | 24 | 21 | 87.5% |
  | jigsaw / xorist / ryuk / locky / reveton / stop | 16 / 15 / 12 / 11 / 4 / 2 | same | 100% |

  The three big families lose 30-70% of their rows; `tescrypt` loses 95%. Large,
  actively-repacked families collapse onto few distinct 23-feature points.

- **Two structural problems this run exposed, both needing a decision before Phase 3:**

  1. **EMBER's ransomware is 92.2% three families** (wannacry + gandcrab + cerber =
     4,926 of 5,344). Any 5-10% unseen-family holdout must therefore absorb *all* the
     small families, which is what the deterministic rule did — leaving the modelling
     pool with exactly **3 families**. Phase 3's family-disjoint split would then be a
     3-family split, which is close to meaningless. This is a property of the data, not
     of the selection rule: reaching even 5% requires taking `gandcrypt` (217) and
     `petya` (118), the 4th and 5th largest. Options are recorded in the hand-off below.
  2. **Vectors shared across ransomware families.** Dedup keeps one row per vector, so a
     vector occurring in two families is attributed to whichever came first in file
     order, and it then sits in the training split however the families are partitioned
     — making a "held-out" family partly seen. This was **not measured** by the run
     above. Instrumentation was added afterwards
     (`cross_family_duplicate_groups` / `cross_family_duplicate_rows`, plus a paragraph
     in the generated doc), and stage 2 was re-run: **46 distinct feature vectors
     occur in more than one ransomware family, spanning 390 rows** — 3.76% of the
     10,378 raw ransomware rows, 7.3% of the 5,344 survivors. Small enough that a
     family-disjoint split is largely honest, and the leakage is now a bounded,
     reported quantity rather than an unknown. Phase 3 can either accept it or drop the
     46 groups outright; the choice and its cost are a split decision, recorded here. Unit tests now
     **45 passed**. The candidate table limit was also raised 40 → 60, because real
     families (`cryptowall`, `cryptomix`, `cryptxxx`, `crypt0l0cker`) were being
     truncated away at 1-2 rows each.

---

## Full-suite gate at the end of Phase 1

`python -m pytest --ignore=tests/unit/test_validator_properties.py -p no:hypothesispytest`
→ **630 passed, 1 failed, 1 xfailed, 261 s. Coverage 93.89%**, above the 80% floor.
`tests/unit/test_ember_ransomware.py` 45/45. One test file ignored (hypothesis, host
policy — see above), so the gate is met with one known, recorded exception.

**RESOLVED: the two `test_performance.py` failures are measurement artifacts of the
blocked coverage C tracer, not regressions.** Settled by running that file with
`--no-cov`:

| Measurement | Under coverage (pure-Python tracer) | `--no-cov` | `docs/limitations.md` §7 |
| --- | --- | --- | --- |
| Extraction rate | **1,326 ms/MB** | **197 ms/MB** | 256 ms/MB |
| `mshtml.dll` (22.9 MB) | 28,383 ms | 6,904 ms | 7,893 ms |
| `shell32.dll` (7.8 MB) | 9,977 ms | — | 2,018-3,560 ms |
| Result | 2 failed | **11 passed, 1 xfailed** | — |

The pure-Python fallback traces every line of `voxa/core/features/entropy.py` — the
Shannon-entropy loop over section bytes, which is exactly what extraction time consists
of — and inflates it **6.7x**. §7's 256 ms/MB therefore **stands**: 197 ms/MB is well
inside the test's own 0.2x-5x tolerance.

Fixed properly rather than left failing: `tests/integration/test_performance.py` gains
`_pure_python_tracer_active()` and a `requires_real_timing` skip marker on the two tests
that compare measured durations. Verified both ways — under coverage they skip with a
reason naming the numbers above, and with `--no-cov` they run and pass. The budget tests
are deliberately left unguarded, since an inflated reading is conservative there.

**Separate, genuine finding for Phase 5's doc update.** Without coverage, `mshtml.dll`
measured 6,904 ms on one run (xfail, as documented) and **under 5,000 ms on the next
(xpassed)**. The marker is `strict=False` so both are tolerated, but §7's flat
"158% — breached" is host- and cache-dependent on this machine, and at the newly
measured 197 ms/MB the implied budget-breach threshold is roughly **24 MB, not ~19 MB**.
§7 should be re-measured with repeated runs when it is rewritten, not copied forward.

### Full-suite gate, after Phase 2

`python -m pytest --ignore=tests/unit/test_validator_properties.py -p no:hypothesispytest`
→ **656 passed, 2 failed, 1 xfailed, 226 s, coverage 94.14%** — the 2 failures being the
timing artifacts above, now skipped by the guard. 659 items collected. Phase 2's tests
also raised `voxa/core/preprocess.py` coverage from 90% to **96%** by exercising the
neutralisation paths that had never been covered.

`python -m scripts.generate_model_metadata` → 9 sidecars rewritten, each now carrying
`constant_features`. Recorded honestly by the script itself: the working tree was dirty
(139 files), so commit 507debf alone does not reproduce those artifacts.

## Phase 3 — staged, because it is larger than Phases 1 and 2 combined

Running it as one chain would mean discovering a bad number after an hour of training.
Stages, each with a run between: **A splits** → **B models + calibration, one seed** →
**C ensembles + thresholds** → **D five seeds, statistics, SHAP**.

### Stage A: the four split scenarios — MEASURED

New package `training/research/`, separate from `training/models/` and
`training/evaluation/` because those train and evaluate the *shipped* bundle against
EMBER's generic malicious/benign label. This package answers the question the project
claims to answer.

`training/research/dataset.py` builds four scenarios, each yielding **four** partitions
rather than three. That is the fix plan's hardest constraint made mechanical:

> Use separate validation halves where one step's output feeds another, for example
> calibrate on half A and tune the threshold on half B.

Calibration fits a calibrator *on* data, and threshold and ensemble-weight tuning then
consume the calibrated scores. Doing both on one validation set tunes the threshold on
scores from a calibrator that has already seen those rows, which flatters the operating
point. So: **val_a** fits the calibrators and chooses isotonic vs sigmoid by Brier;
**val_b** tunes the ensemble weight, the stacking meta-model and every threshold;
**test** is scored once. `training/evaluation/evaluate.py::evaluate_model` does *not*
separate these — it calibrates and tunes the threshold on the same `X_val` — which is
why this package exists instead of extending it.

- **random** — stratified 60/20/20 on the label.
- **family** — no ransomware family in more than one partition. Assignment rule: families
  in descending row count, so the largest is placed **seed-independently**. With 92.2% of
  this corpus in three families, letting `wannacry` move with the seed would make five
  seeds measure the position of one family rather than five samples of one experiment.
  Ties break on a seeded shuffle, which is where small families vary. Exact 60/20/20 is
  impossible with whole families and is not attempted; realised shares are reported.
- **temporal** — earlier months train, later months test, **restricted to months carrying
  both classes**, per `docs/limitations.md` §4: EMBER's benign rows are 2006-2010 and its
  malicious rows 2018, so a naive cut gives a mostly-positive test set and a
  misleadingly *higher* AUC. Built **once**, not five times: it has no random component
  beyond the validation halving, so five runs would report one number five times.
- **unseen_family** — trains on the pool, tests on the Phase 1 held-out families plus
  benign test rows. The held-out set is fixed by the data, not the seed.

Two safeguards worth naming. `Partition.__post_init__` verifies **every** pair of
partitions is disjoint on construction, for every scenario and seed, because a leaked row
is the one error that cannot be caught downstream — it shows up as a better number, not
as a failure. And a scenario that cannot be built honestly raises `SplitNotPossible`
rather than degrading quietly; `summarise()` records the failure and carries on.

`--sample N` draws a *stratified* sample that keeps at least one row of every ransomware
family, because a prefix sample of a 62:1 table would be almost entirely benign and
would not exercise the family scenarios at all.

`tests/unit/test_research_dataset.py` — **45 passed**. Covers disjointness across all
scenarios × 5 seeds, that an overlapping partition is rejected on construction, that both
validation halves carry positives (or calibration is impossible), stratification and the
60/20/20 shares, that no family spans partitions, that the largest family is
seed-independent while small ones vary, that temporal months are ordered and single-class
months are dropped, that the unseen-family test holds only held-out families *and* benign
rows, and every refusal path.

### Stage A RUN 1: the splits built, and two real bugs found by looking at the output

`python -m training.research.dataset` over 340,637 rows (335,293 benign / 5,344
ransomware, 13 families) → `reports/research/splits.json`.

**Good news: the temporal split is viable, and better than `docs/limitations.md` §4
implies.** 12 of 141 months carry both classes — all twelve months of 2018 — giving
train `2018-01..07`, val `2018-08..09`, test `2018-10..12`, with 147,583 / 21,135 /
21,135 / 102,514 rows and **2,018 test positives**. §4's "43 of 46 months contain only
one class" was an artifact of its 12,000-row sample. Note the split is 60/20/20 by
**months, not rows**: the test partition is 30% of rows because the later months hold
more benign files. That is reported rather than forced.

Also confirmed: `unseen_family` test carries exactly the 418 held-out positives, and
`random` gives 204,382 / 34,064 / 34,064 / 68,127 with 1,069 test positives.

**Bug 1 (fixed): all five seeds produced an identical family split.** The first rule
took families in descending size and broke only *ties* with the seed. On this corpus
only `tescrypt` and `stop` tie (2 rows each) and both landed in the same partition, so
the five seeds were byte-identical — "mean ± SD over five seeds" would have reported one
number five times with **SD exactly 0**: the appearance of replication with none of the
substance. Fixed by placing only the single largest family deterministically and
shuffling every other family with the seed. Regression test:
`test_families_vary_with_the_seed_even_when_no_two_sizes_are_equal`, using the real
counts.

**Bug 2 (fixed): the family-disjoint split trained on exactly one family.** `wannacry`
(3,370 rows) alone exceeds train's 60% target of 3,206, so row-balanced greedy placed it
in train and then never chose train again: train = `wannacry`, val = `gandcrab`, test =
the other eleven. A family-disjoint scenario that trains on one family measures nothing
about generalisation across families, which is the only thing it exists to measure.
Fixed with `MIN_FAMILIES_PER_PARTITION = 3`: while a partition is short of three
families, only short partitions are eligible. Costs row balance, buys validity, and the
cost is reported.

**What the fixed family split looks like, and the finding to carry into the paper.**
Simulated on the real family counts, across the five seeds:

| seed | train rows | val rows | test rows | families (tr/va/te) | dominant-family share (tr/va/te) |
| --- | --- | --- | --- | --- | --- |
| 0 | 4,525 | 584 | 235 | 3 / 7 / 3 | 74% / 89% / 92% |
| 1 | 3,893 | 391 | 1,060 | 3 / 7 / 3 | 87% / 55% / 98% |
| 2 | 3,401 | 892 | 1,051 | 3 / 7 / 3 | 99% / 58% / 99% |
| 3 | 3,406 | 887 | 1,051 | 3 / 7 / 3 | 99% / 59% / 99% |
| 4 | 3,397 | 904 | 1,043 | 3 / 7 / 3 | 99% / 57% / 99% |

Test positives range **235 to 1,060** across seeds, so the family split's across-seed SD
will be **large**. That is the honest reflection of a corpus where one family is 63% of
the positive class, not noise to be suppressed — and `dominant_family_share` is why a
family count of 3 should not be read as three comparable families: at 99%, train is
`wannacry` plus two families of a dozen rows.

**This is the strongest argument yet for the open `virlock` decision.** At 3,132 raw
rows it would be a genuine second large family, which is exactly what this split lacks.
Without it, the family-disjoint result will have to be reported as "generalisation from
one dominant family", with a wide SD.

Tests now **52 passed**, including both regression tests and the family-count floor
degrading correctly when a corpus has fewer than 9 families.

### Stage A CONFIRMED on the real table

`python -m training.research.dataset` → matches the simulation exactly. random
204,382 / 34,064 / 34,064 / 68,127 with 1,069 test positives at every seed (sizes are
deterministic under stratification; membership varies, which is what the new test
pins). family test positives **235 / 1,060 / 1,051 / 1,051 / 1,043** across seeds 0-4 —
the wide spread is real and will show up as a large SD. temporal 147,583 / 21,135 /
21,135 / 102,514 with 2,018 test positives. unseen_family 418 test positives at every
seed, as designed. 52 unit tests pass.

**Allow-list decision: proceeding with the 21-family list as it stands.** The `virlock`
case was put three times and not taken up, so the family-disjoint result will be
reported as "generalisation from one dominant family" with a wide across-seed SD, and
EMBER's 92.2%-in-three-families composition will be recorded as the measured cause.
Adding `virlock` later is one edit plus a stage-2 re-run, but it would invalidate every
Phase 3 number and require re-running the whole phase.

### Stage B: base models and calibration — MEASURED

`training/research/metrics.py`

- `metric_set` extends `training/models/baseline.py::evaluate` with **PR-AUC** and
  Brier. PR-AUC is not optional here: at a 1.57% positive rate ROC-AUC is dominated by
  the 98.4% of rows that are benign and can look excellent while precision is poor.
- Three operating points per model: fixed **0.5**, plus thresholds tuned on validation
  for **FPR 0.1%** and **FPR 1%**. On 335,293 benign rows even 1% is 3,353 false alarms,
  which is the number that makes the trade-off concrete.
- `tune_threshold_for_fpr` differs from the existing
  `evaluate.py::tune_threshold_for_max_fpr` in one respect that matters for honesty: it
  returns the FPR it *actually achieved* alongside `target_met`, so "we asked for 0.1%
  and the best available was 0.8%" cannot be tabulated as "we achieved 0.1%".
- `summarise_across_seeds` uses the **sample** SD (ddof=1) and returns `sd = None` for a
  single seed rather than 0.0, which would claim perfect reproducibility.
- Prediction time is reported as `per_vector_ms` **and** `batch_ms`, under names that
  cannot be confused with `docs/limitations.md` §7's per-file scan latency — that figure
  is dominated by PE parsing and entropy, not by the model.

`training/research/models.py` — three deliberate departures from the existing code,
each a correctness choice:

1. **Early stopping uses an inner slice of train, not validation.** The existing
   `train_final_model` functions early-stop on the validation set. Under Phase 3's
   four-way split that would let `val_a` both choose the stopping point *and* fit the
   calibrator, so the calibrator would be fitted on data that had already influenced the
   model. A stratified 10% slice of train is held back instead.
2. **The calibration method is chosen by out-of-fold Brier inside `val_a`.**
   `training/evaluation/calibrate.py::compare_on_validation` fits both calibrators on
   `X_val` and compares Brier on those same rows. Isotonic regression has as many
   degrees of freedom as it needs, so it fits those exact rows better almost by
   construction — the comparison is biased towards isotonic regardless of which
   generalises better. Here each method is scored by 5-fold CV *within* `val_a`, the
   winner chosen on that out-of-fold score, then refitted on all of `val_a`. Falls back
   to sigmoid (the constrained model) when the half is too thin to cross-validate.
3. **TabNet's class handling is labelled as sampling, not loss weighting.**
   `scale_pos_weight` reweights XGBoost's loss; pytorch-tabnet's `weights=1` does
   balanced *sampling*. Different interventions, recorded as different strings, so the
   results table cannot imply both models got the same treatment.

XGBoost early-stops on **`aucpr`**, not `auc`: at a 1.57% positive rate ROC-AUC on the
stopping slice barely moves and is a poor stopping signal.

`training/research/stage_b.py` runs **one** scenario at **one** seed, because the
question this stage answers decides whether the rest of Phase 3 is worth running: can
these 23 structural features separate ransomware from benign at all? Nothing in this
repository has ever measured that. Near 0.5 and stages C-D are pointless and that is the
paper's headline; near 0.99 and the question becomes whether it survives the family,
temporal and unseen-family splits.

`tests/unit/test_research_models.py` — **26 passed**.

### STAGE B MEASURED: the 23 features DO separate ransomware from benign

`python -m training.research.stage_b` → `reports/research/stage_b.json`. Random split,
seed 0, 204,382 train / 34,064 val_a / 34,064 val_b / 68,127 test (1,069 test positives).
**This is the first time anything in this project has measured a ransomware label.**

| | XGBoost | TabNet |
| --- | --- | --- |
| Test ROC-AUC | **0.9979** | 0.9921 |
| Test PR-AUC | **0.9764** | 0.9197 |
| Recall @ 0.5 | 0.9542 | 0.8260 |
| Precision @ 0.5 | 0.9817 | 0.9454 |
| F1 @ 0.5 | **0.9677** | 0.8817 |
| FPR @ 0.5 | 0.00028 | 0.00076 |
| Confusion @ 0.5 | TP 1020 FP 19 FN 49 TN 67039 | TP 883 FP 51 FN 186 TN 67007 |
| Fit time | **2.69 s** | **180.74 s** |
| Prediction | 0.0006 ms/vector | 0.0205 ms/vector |
| Calibration chosen | isotonic (CV Brier 0.000756 vs 0.000799) | isotonic (0.00273 vs 0.00524) |

Thresholds tuned on `val_b`, applied once to test:

| Operating point | threshold | test recall | test precision | test F1 | test FPR | target met |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost @ 0.5 | 0.5000 | 0.9542 | 0.9817 | **0.9677** | 0.00028 | — |
| XGBoost @ FPR 0.1% | 0.1557 | 0.9616 | 0.9449 | 0.9532 | 0.00089 | yes |
| XGBoost @ FPR 1% | 0.0088 | 0.9785 | 0.7025 | 0.8178 | 0.00661 | yes |
| TabNet @ 0.5 | 0.5000 | 0.8260 | 0.9454 | 0.8817 | 0.00076 | — |
| TabNet @ FPR 0.1% | 0.4444 | 0.8382 | 0.9372 | 0.8849 | 0.00089 | yes |
| TabNet @ FPR 1% | 0.0698 | 0.9467 | 0.6193 | 0.7488 | 0.00928 | yes |

Things worth stating precisely, because each is a reviewer's first question:

- **The default 0.5 threshold is already stricter than the FPR 0.1% target.** XGBoost at
  0.5 achieves FPR 0.00028, well under 0.001, so both *tuned* thresholds are **looser**
  than the default and trade precision for recall. At FPR 1% precision collapses from
  0.9817 to 0.7025 for +2.4 points of recall. On this corpus 0.5 gives the best F1, and
  the tuned operating points are worth reporting precisely because they are worse.
- **No exact-duplicate leakage is possible.** Phase 1 removed duplicate feature vectors
  **globally** before splitting, so a test row cannot be a copy of a training row. That
  is the usual explanation for a 0.99 AUC on malware data, and it is ruled out by
  construction here rather than hoped about.
- **Calibration barely moves ranking, as it should.** XGBoost uncalibrated 0.9985 vs
  calibrated 0.9979; TabNet 0.9936 vs 0.9921. A large gap would have meant the
  calibrator was doing something it should not.
- **Isotonic won both calibration choices on the out-of-fold criterion**, so it was not
  simply the more flexible model winning an in-sample comparison.
- **ADR 0004 is live in this pipeline**: the preprocessor reports exactly the four
  expected constant features on the training split, and they are neutralised before
  either model sees a row.
- **TabNet early-stopped at epoch 15 with best epoch 5**, i.e. it converges almost
  immediately and then overfits. 180.74 s per fit at batch 2,040 makes Phase 3's twelve
  fits roughly 36 minutes, so the batch-size scaling worked.

**Artifact found in the `--sample 40000` run, not present at full scale.** Both tuned
thresholds came back as exactly `1.0000` with metrics identical to the 0.5 row. Not a
bug: isotonic calibration fitted on a small `val_a` (4,001 rows, ~64 positives) is a
step function with very few distinct output values, and it maps most positives to
exactly 1.0, so `proba >= 1.0` selects the same rows as `proba >= 0.5`. Worth knowing
because it means **threshold tuning is unreliable on small validation halves** — if any
later scenario's `val_a` is thin (the family split at seed 0 has only 584 positive rows
across the whole validation partition), its tuned thresholds need the same scepticism.
At full scale the thresholds are distinct and sensible (0.1557 and 0.0088).

**What this does and does not establish.** It establishes that EMBER-reconstructed
structural features separate this ransomware set from benign on a *random* split. It
does **not** establish generalisation to unseen families, to later months, or to real
`voxa.core.features` extraction from raw bytes — those are stages C-D and the standing
proxy caveat. The random split is the easy case by construction.

### Stage C: the three ensembles, with the stacking deviation fixed — MEASURED

`training/research/ensembles.py` + `stage_c.py`. Tests: **20 passed**; all research
tests together **98 passed**.

**The stacking fix.** The fix plan says "stacking, only with real out-of-fold
predictions (fix the documented deviation in `train_ensemble.py`)". The defect is
concrete: `compare_strategies` fits the meta-model on `(proba_xgb_val,
proba_tabnet_val)` and then scores that same meta-model on those same validation rows,
so stacking was compared against average and weighted on unequal terms — it got to fit
the data it was judged on and they did not.

**Fixing it needed the validation rule applied twice, not once.** Three sequential steps
each consume the previous one's output: calibration produces the scores ensemble fitting
consumes, and ensemble fitting produces the scores threshold tuning consumes. So:

| piece | used for |
| --- | --- |
| `val_a` | fit the calibrators; choose isotonic vs sigmoid by out-of-fold Brier |
| `val_b` first half | fit the stacking meta-model; tune the blend weight |
| `val_b` second half | tune every threshold |
| `test` | scored once |

Fitting the meta-model on `val_a` would have been *worse* than the original bug: the
calibrators were fitted there, so isotonic maps those rows almost perfectly and the
meta-model would learn from score distributions no future row will resemble. Calibrated
probabilities on `val_b` are out-of-sample for both the base models (fitted on train)
and the calibrators (fitted on `val_a`), which is what makes them honest meta-model
inputs.

Two further departures from `train_ensemble.py`, both deliberate:

- **The blend weight is tuned on average precision, not ROC-AUC.** At a 1.57% positive
  rate every weight in the 0.00-1.00 grid scores within a fraction of a point on
  ROC-AUC, so that criterion cannot distinguish them.
- **The stacking meta-model is `class_weight="balanced"`.** Unweighted, a logistic
  regression on a 1.57%-positive half learns to predict the negative class and the stack
  would be strictly worse than either base model.

**A flaw found by a failing test, not by inspection.** `tune_weight` used `max()` over
the weight grid. When both models rank the fitting half nearly perfectly, average
precision saturates and many weights tie — and `max` returns the **first** of them,
i.e. weight 0.00, handing the entire decision to TabNet purely because the grid
ascends. Ties now resolve to the weight closest to 0.5 (the least committed blend) and
the **number of tied weights is reported**, so a wide tie is visible as "the weight does
not matter on this data" rather than being presented as a finding. The test fixture that
exposed it was itself too easy, and is now deliberately asymmetric; both are recorded in
`tests/unit/test_research_ensembles.py`.

Stage C also writes `reports/research/stage_c.npz` with the test probabilities for every
model and ensemble, because stage D's McNemar test and bootstrap CI must operate on the
**exact same numbers** rather than recomputing them and risking a different answer.

#### Stage C measured results

Commands run (operator, `D:\VOXA`, `.venv` active):

```
python -m pytest tests/unit/test_research_ensembles.py -q --no-cov -p no:hypothesispytest
python -m training.research.stage_c --sample 40000
python -m training.research.stage_c
```

20 passed. Full run: `random` / seed 0, table 340,637 rows (5,344 ransomware), ensemble
fitting 17,032 rows (270 pos), threshold tuning 17,032 rows (264 pos). XGBoost fit
3.77 s, TabNet 176.66 s (early stop epoch 15, best epoch 5). Every number below is from
that output; `reports/research/stage_c.json` and `.npz` hold it.

Test set, **threshold 0.5** (the shipped operating point):

| system | recall | precision | F1 | FPR | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9542 | 0.9817 | 0.9677 | 0.00028 | 0.9979 | 0.9764 |
| TabNet | 0.8260 | 0.9454 | 0.8817 | 0.00076 | 0.9921 | 0.9197 |
| average | 0.9383 | 0.9901 | 0.9635 | 0.00015 | 0.9976 | 0.9744 |
| weighted (w=0.95) | 0.9532 | 0.9845 | 0.9686 | 0.00024 | 0.9980 | **0.9792** |
| stacking | 0.9598 | 0.9194 | 0.9391 | 0.00134 | 0.9978 | 0.9777 |

Weight selection: **0.95**, by average precision on the ensemble-fitting half, **1 of 21
weights tied** — so on this data the weight is a real choice, not an artefact of the
tie-break. Stacking meta-model: xgboost **+15.140**, tabnet **+4.437**, intercept
−3.283, fitted on 17,032 rows (270 pos).

**Four honest readings of this table, all of which belong in the paper.**

1. **Only two of the three ensembles beat the best single model, and the margins are
   tiny.** Weighted +0.0028 PR-AUC over XGBoost, stacking +0.0013, average −0.0020. On
   68,128 test rows with 1,069 positives a 0.0028 gap is **not** demonstrably real from
   one split. Stage D's paired bootstrap CI and exact McNemar test decide this; until
   then it must not be written as "the ensemble is better".
2. **The plain average is worse than XGBoost alone**, exactly as predicted for a blend
   of a strong and a weak ranker. The fix plan was right to require it as the baseline.
3. **The chosen weight is 0.95 — the ensemble is 95% XGBoost.** Whatever benefit exists
   comes from *mostly ignoring TabNet*. That is the same pathology
   `docs/limitations.md` §3 records against the shipped 0.75 weight, arrived at honestly
   this time: tuned on validation data TabNet had never influenced. A two-model ensemble
   whose tuned weight is 0.95 is evidence against the two-model architecture, not for it.
4. **Stacking beats XGBoost on PR-AUC and is clearly worse at the deployment operating
   point.** Higher recall (0.9598 vs 0.9542) bought with 0.9194 precision and an FPR of
   0.00134 — nearly **five times** XGBoost's 0.00028. Ranking quality and usable
   operating point are different claims and this row separates them.

**A small-sample artefact worth recording, not a bug.** On the `--sample 40000` run
XGBoost's FPR-targeted thresholds came back as **1.0000** while producing metrics
identical to threshold 0.5. Isotonic calibration maps its whole top bin to exactly 1.0,
so `proba >= 1.0` selects the same rows as `proba >= 0.5`; the tuner correctly picked the
highest-recall point under the FPR cap and that point happens to be the top of a step.
At full size the thresholds are interior (0.1557 and 0.0088) and the effect disappears.
The lesson for the paper: **a tuned threshold of exactly 1.0 against an isotonic
calibrator means a saturated step, not an impossibly strict rule.**

Carried forward from stage B and still true: at full size XGBoost's default 0.5 is
already stricter than the FPR 0.1% target, so both tuned thresholds are *looser* and
score worse on F1 (0.9532 and 0.8178 against 0.9677). Tuning for a target FPR can only
help when the default misses the target.

### Stage D: five seeds, statistics, attribution — MEASURED

New files: `training/research/statistics.py`, `training/research/explain.py`,
`training/research/stage_d.py`, `tests/unit/test_research_statistics.py`.
Tests: **21 passed**; all research tests together **119 passed**.

What it runs: for every (scenario, seed) in {random, family, temporal, unseen_family} x
{0,1,2,3,4} — 20 runs — the full stage-C pipeline (four-way split, preprocessor on train
only, XGBoost + TabNet, calibration on `val_a`, three ensembles on `val_b`'s first half,
thresholds on its second, test scored once at three operating points), plus TreeSHAP for
XGBoost and attention masks for TabNet on a shared 4,000-row sample. Then per scenario:
mean +/- sample SD, exact McNemar, paired bootstrap CI, SHAP rank stability.

**The one decision stage C got away with and stage D cannot.** Stage C printed "best
single model by test PR-AUC". As *reporting* that is fine, but building a significance
test on a pair chosen by its test performance would let the test partition pick the
comparison — the exact thing the fix plan forbids. Stage D therefore selects the best
single model and the best ensemble by **PR-AUC on validation**: `val_b` for the single
models, and `val_b`'s threshold-tuning half for the ensembles, which is out-of-sample for
the base models, the calibrators, the blend weight and the meta-model alike. The JSON
records `would_have_been_chosen_on_test` alongside it, so a reader can see whether the
two selections agree — and if they ever disagree, that disagreement is itself a result.

**Statistical choices, each with its reason:**

- **Exact (binomial) McNemar, not chi-square.** The two models disagree on a few hundred
  of 68,128 rows; below roughly 25 discordant pairs the chi-square approximation is
  anti-conservative. Identical predictions return p = 1.0 with a note rather than an
  exception, because on a saturated test set that is a real outcome.
- **Paired bootstrap, 2,000 resamples.** One resample of row positions is applied to
  both models, so the interval describes the difference rather than the sum of two
  separate sampling errors. Thresholds are held at their validation-tuned values through
  every resample: re-tuning inside the bootstrap would measure the tuner's variance too,
  and would let test rows choose a threshold. Resamples containing no positive row are
  counted and excluded, not scored as 0.0.
- Confusion counts accumulate as weighted sums of per-row outcome masks, which is what
  makes 2,000 resamples over 68,000 rows cheap enough to run for every operating point.
- **Rank stability is reported three ways** — pairwise Spearman on the full 23-feature
  ranking, each feature's mean rank and rank SD, and top-5 set overlap — because they can
  disagree. A high Spearman with a churning top-5 is the case that matters for a paper:
  the "most important features" sentence is then not reproducible even though the overall
  ordering is.
- **TabNet masks are labelled `kind: "attention"` and carry no `mean_signed`.** A mask
  says which features the sparse selection layer attended to; it is non-negative, has no
  direction, and must never be compared numerically with SHAP values. TreeSHAP comes from
  XGBoost's own `pred_contribs=True` (exact, path-dependent, no `shap` dependency), and a
  test asserts the additivity property — contributions plus base value reconstruct the
  margin — which is what makes it an attribution rather than a heuristic.

**Operational details.** The JSON is rewritten after **every** run, so an interrupted
hour is not a lost hour. A `SplitNotPossible` refusal is recorded as a skipped run and
the loop continues, because "this corpus cannot support that scenario" is a finding.
`--no-tabnet` gives a ~10-minute pass that exercises every code path except TabNet.
Test probabilities stay out of the JSON and are only written with `--save-arrays`
(statistics are computed in-process either way).

**Cost estimate.** TabNet measured 176.66 s per fit on 204,382 rows in stage C. Twenty
fits plus XGBoost, preprocessing, SHAP and the bootstraps: roughly **60-70 minutes** and
under 3 GB RAM. The `--sample 40000 --seeds 0 1 --no-tabnet` smoke pass is about a minute.

**What stage D is expected to settle:**

1. whether the weighted ensemble's +0.0028 PR-AUC over XGBoost survives a confidence
   interval (stage C's single split cannot tell);
2. how far performance falls on the family-disjoint, temporal and unseen-family splits —
   `docs/limitations.md` §4 claims "temporal degradation is severe, family degradation is
   mild" on a model that never saw a ransomware label, so that claim is up for revision;
3. whether the SD across seeds on the family split is wide, which Phase 1 predicted it
   would be: `wannacry` is 3,370 of 5,344 positives, so which partition gets it dominates
   the result. A wide SD there is a measured property of EMBER's family composition, not
   a defect in the split.

#### Stage D measured results

Commands run (operator, `D:\VOXA`, `.venv` active):

```
python -m pytest tests/unit/test_research_statistics.py -q --no-cov -p no:hypothesispytest
python -m training.research.stage_d --sample 40000 --seeds 0 1 --no-tabnet
python -m training.research.stage_d
```

21 passed. Smoke pass: 8 runs, consistent with the full run below. Full run: 20 runs, all
completed, none skipped. Table 340,637 rows (5,344 ransomware). Everything below is from
that output; `reports/research/stage_d.json` holds all of it.

**Test-set means +/- sample SD over seeds 0-4, threshold 0.5.**

| scenario | system | PR-AUC | F1 | FPR |
| --- | --- | --- | --- | --- |
| random | XGBoost | 0.9776 +/- 0.0019 | 0.9678 +/- 0.0014 | 0.0002 |
| random | TabNet | 0.9309 +/- 0.0139 | 0.8918 +/- 0.0147 | 0.0011 |
| random | average | 0.9766 +/- 0.0029 | 0.9592 +/- 0.0052 | 0.0002 |
| random | weighted | **0.9802 +/- 0.0022** | 0.9678 +/- 0.0014 | 0.0002 |
| random | stacking | 0.9789 +/- 0.0022 | 0.9386 +/- 0.0224 | 0.0014 |
| temporal | XGBoost | 0.9265 +/- 0.0128 | **0.9002 +/- 0.0134** | 0.0008 |
| temporal | TabNet | 0.8003 +/- 0.0309 | 0.7860 +/- 0.0435 | 0.0012 |
| temporal | average | 0.9216 +/- 0.0081 | 0.8774 +/- 0.0190 | 0.0004 |
| temporal | weighted | **0.9364 +/- 0.0055** | 0.8952 +/- 0.0170 | 0.0006 |
| temporal | stacking | 0.9243 +/- 0.0073 | 0.8395 +/- 0.0231 | 0.0050 |
| unseen_family | XGBoost | 0.4968 +/- 0.0195 | 0.5709 +/- 0.0055 | 0.0002 |
| unseen_family | TabNet | 0.3940 +/- 0.0865 | 0.4938 +/- 0.0328 | 0.0015 |
| unseen_family | average | 0.5183 +/- 0.0278 | 0.5715 +/- 0.0016 | 0.0002 |
| unseen_family | weighted | 0.5264 +/- 0.0176 | 0.5715 +/- 0.0053 | 0.0002 |
| unseen_family | stacking | 0.5265 +/- 0.0234 | 0.5591 +/- 0.0156 | 0.0010 |
| family | XGBoost | 0.2440 +/- 0.3228 | 0.1549 +/- 0.3372 | 0.0004 |
| family | TabNet | 0.1613 +/- 0.1803 | 0.1234 +/- 0.2050 | 0.0001 |
| family | average | 0.2616 +/- 0.3205 | 0.1648 +/- 0.3674 | 0.0001 |
| family | weighted | 0.2723 +/- 0.3279 | 0.1687 +/- 0.3762 | 0.0001 |
| family | stacking | 0.2665 +/- 0.3202 | 0.1652 +/- 0.0859 | **0.0813 +/- 0.0500** |

---

#### Finding 1 — `docs/limitations.md` section 4 is **wrong in the opposite direction** and must be rewritten

Section 4 currently says "temporal degradation is severe; family degradation is mild".
Measured against a real ransomware label, relative to the random split's 0.9776 PR-AUC:

| scenario | PR-AUC | change vs random |
| --- | --- | --- |
| random | 0.9776 | — |
| temporal (train <= early 2018, test later) | 0.9265 | **−5.2%** |
| unseen_family (holdout families never in train) | 0.4968 | **−49.2%** |
| family (fully family-disjoint partitions) | 0.2440 | **−75.0%** |

**Family degradation is severe; temporal degradation is mild.** The old claim was measured
on a model that had never seen a ransomware label, so it was describing a different
quantity entirely. This is the single most important correction Phase 3 produces.

#### Finding 2 — the detector generalises across *time* but not across *families*

Half the ranking quality disappears the moment the test families are absent from train
(0.9776 -> 0.4968). The random split's 0.98 is therefore substantially **within-family
recognition**, not a general ransomware capability: `wannacry` is 3,370 of 5,344
positives, and on a random split its rows are in both train and test. At 0.5 the
unseen-family recall is **0.42** — the model misses nearly three in five samples of a
family it has not met. That number, not 0.9542, is the one a paper should lead with when
describing deployment against novel ransomware.

#### Finding 3 — the ensemble claim **does not survive the statistics**

The pair compared was chosen on validation only. Per-seed exact McNemar and paired
bootstrap CI for the F1 difference at threshold 0.5:

| scenario | seeds where the CI excludes 0 | direction |
| --- | --- | --- |
| random | **0 of 5** | — (p = 0.625, 0.210, 1, 1, 0.5) |
| temporal | **3 of 5** | **ensemble WORSE** (−0.0036, −0.0139, −0.0071) |
| unseen_family | 0 of 5 | — |
| family | 3 of 5 | incoherent: +0.0641, −0.1289, +0.1556 |

- **On the random split the ensemble is statistically indistinguishable from XGBoost
  alone.** In seeds 2 and 3 the two produced **zero discordant predictions** — the tuned
  weight is high enough that the blend changes no decision at 0.5. They are not two
  classifiers; they are one classifier reported twice.
- **On the temporal split the ensemble is significantly *worse* on F1** in three of five
  seeds, while being better on PR-AUC (0.9364 vs 0.9265). Better ranking, worse usable
  operating point. These are different claims and the paper must not merge them.
- The family-split "significances" are noise: seed 1 says the ensemble is worse by
  0.1289 and seed 3 says stacking is better by 0.1556, on a scenario whose SD exceeds its
  mean.

**Conclusion, to be stated plainly:** across 20 runs the weighted ensemble buys a small,
consistent PR-AUC gain (+0.0026 random, +0.0099 temporal, +0.0296 unseen_family) that
**never once** converts into a statistically defensible F1 gain at the deployed
threshold, and on the temporal split it actively costs F1. This is a clean negative
result for the two-model architecture, obtained with the test partition blind to every
choice.

#### Finding 4 — stacking is unsafe at this imbalance and must not be shipped

Stacking's mean FPR on the family split is **0.0813 +/- 0.0500** — per-seed 0.0376,
0.0300, 0.1506, 0.0813, 0.1072. On 67,000 benign files that is **thousands of false
positives**. When the base scores carry no signal, the `class_weight="balanced"`
meta-model collapses toward predicting positive. Family seed 3 is the cautionary example:
McNemar p = 0 on 5,998 discordant rows and an F1 difference of **+0.1556** with a CI
excluding zero — a statistically significant improvement in F1 delivered by a classifier
with an 8% false-positive rate. It is the clearest possible demonstration that **F1 is
the wrong headline metric at a 1.57% positive rate**, and the reason every table here
carries FPR beside it.

#### Finding 5 — `timedatestamp` is in the top 5 features of **every** scenario, and that is a validity problem

SHAP rank stability (XGBoost, TreeSHAP, 4,000 test rows per seed):

| scenario | mean Spearman | min | top-5 present in every seed | top-5 stability |
| --- | --- | --- | --- | --- |
| random | 0.9733 | 0.9652 | max_section_entropy, size_of_code, size_of_image, timedatestamp | 0.67 |
| temporal | 0.9675 | 0.9315 | max_section_entropy, size_of_code, size_of_image, timedatestamp | 0.67 |
| unseen_family | 0.9725 | 0.9603 | dll_characteristics, size_of_code, size_of_image, timedatestamp | 0.67 |
| family | 0.8993 | 0.7705 | size_of_code, size_of_image | **0.22** |

`timedatestamp` is the PE compile timestamp. A model leaning on it would be partly
learning **when a sample was collected** — dataset provenance rather than ransomware
behaviour, and trivially forgeable. `size_of_code` and `size_of_image` being the other
two constants raised a milder version of the same worry: size is not a behavioural
property. **This concern was testable and was tested; see "Finding 8" below. The
ablation did not support it.**

The family split also produced exactly the pattern the three-way reporting was built to
catch: **mean Spearman 0.8993 with a top-5 stability of 0.22.** The overall ordering is
reproducible while the headline "most important features" set is not — so on that
scenario no top-5 sentence may be written at all.

#### Finding 8 — the ablation **refutes** the `timedatestamp` concern, and shows the feature set is highly redundant

Commands run (operator):

```
python -m training.research.stage_d --ablate timedatestamp --no-tabnet --out reports/research/stage_d_ablation.json
python -m training.research.stage_d --ablate timedatestamp size_of_code size_of_image --no-tabnet --out reports/research/stage_d_ablation_sizes.json
```

24 passed first. Both 20-run passes completed. XGBoost only, so every comparison below is
against the **XGBoost** baseline from stage D, never the ensemble.

| scenario | all 23 features | −`timedatestamp` | Δ | −`timedatestamp`, `size_of_code`, `size_of_image` | Δ |
| --- | --- | --- | --- | --- | --- |
| random | 0.9776 +/- 0.0019 | 0.9714 +/- 0.0026 | **−0.0062** | 0.9643 +/- 0.0015 | **−0.0133** |
| temporal | 0.9265 +/- 0.0128 | 0.9054 +/- 0.0083 | **−0.0211** | 0.8691 +/- 0.0077 | **−0.0574** |
| unseen_family | 0.4968 +/- 0.0195 | 0.4895 +/- 0.0265 | −0.0073 | 0.4433 +/- 0.0054 | **−0.0535** |
| family | 0.2440 +/- 0.3228 | 0.2271 +/- 0.3051 | −0.0169 (noise) | 0.2200 +/- 0.2789 | −0.0240 (noise) |

**The provenance concern is not supported, and the temporal split is what refutes it.**
The reasoning that made `timedatestamp` suspicious has a directional prediction: if the
feature were encoding *collection time*, then on a temporal split — where train and test
are deliberately separated in time — removing it should **help**, because the shortcut
does not transfer across the gap. Removing it instead **hurt the temporal split more than
any other scenario** (−0.0211, versus −0.0062 on random). A provenance shortcut cannot
behave that way. `timedatestamp` is carrying signal that survives a nine-month gap, which
is the behaviour of a genuine correlate, not of a dataset artefact.

It should still be reported as the weakest of the top features and as attacker-controlled
— a forged timestamp is free — but the headline 0.9776 does **not** rest on it. Dropping
it costs six tenths of a PR-AUC point on the random split.

**The 23-feature set is strikingly redundant.** Removing **three of the top five** SHAP
features costs only 0.0133 PR-AUC on the random split (0.9776 -> 0.9643, a 1.4% relative
loss). No single feature and no small group is load-bearing; the model reroutes through
correlated features. Two consequences worth stating:

- the ADR A-1 feature freeze is not fragile — the contract has slack, which is reassuring
  for a shipped bundle;
- and conversely, **no feature-importance claim in this project can be read as "the model
  needs this feature".** A high SHAP rank with a 0.006 ablation cost means the feature is
  *used*, not *required*. That distinction belongs in `docs/explainability.md`.

**Redundancy is scenario-dependent, and that is the more interesting result.** The size
features are nearly free on a random split (−0.007 beyond `timedatestamp`) but expensive
when the task gets harder: −0.036 more on temporal and −0.046 more on unseen families. So
`size_of_code` / `size_of_image` carry much of what little **cross-family** generalisation
exists. Removing them also collapsed the unseen-family SD from 0.0195 to 0.0054 — the
remaining signal is more uniform across seeds, which is consistent with the size features
being the part that varies by which families are held out.

**What the model falls back on is behavioural, which is good news for the paper.** With
all three removed, the top-5 SHAP set in every seed becomes `max_section_entropy`,
`imported_function_count` and `suspicious_api_import_count` on the random and temporal
splits. The feature set does contain behavioural signal and the model uses it when the
structural shortcuts are gone — at a cost of 1.4 PR-AUC points on random.

Two smaller observations, recorded so they are not re-derived:

- Random-split top-5 stability **fell** from 0.67 to 0.43 when `timedatestamp` was
  removed. Removing a stably-ranked member leaves the remaining set churning more; a
  stability number is a property of the feature set, not of the model alone.
- The family split is unchanged by any ablation: with all three removed, seeds 1-4 give
  F1 of exactly 0.0000. The collapse is caused by family disjointness and `wannacry`
  dominance (Finding 6), not by any feature's contribution.

#### Finding 6 — the family split is dominated by one family, as Phase 1 predicted

Family-split F1 is 0.1549 **+/- 0.3372**: the SD is more than twice the mean. Seed 0
reaches PR-AUC 0.8106 / F1 0.7581; seeds 1, 2 and 4 return F1 of 0.0000, 0.0000 and
0.0057. `wannacry` is 3,370 of 5,344 positives, so which partition receives it decides
the run. This is a **measured property of EMBER's ransomware composition**, not a defect
in the split: `MIN_FAMILIES_PER_PARTITION` stops one family monopolising train, but it
cannot manufacture family diversity the corpus does not have. It is also the strongest
practical argument for the still-unanswered `virlock` decision (3,132 raw rows would be a
genuine second large family).

A reporting consequence: **the family scenario's mean +/- SD should not be quoted as a
performance figure.** It should be reported as a range with the per-seed values, because
the mean of {0.81, 0.19, 0.05, 0.12, 0.04} describes nothing.

#### Finding 7 — validation-only model selection is itself unstable, and that is recorded

The best single model and best ensemble were chosen by validation PR-AUC, never by test.
Across seeds the choice moved: `weighted` in most runs, `stacking` in random seed 1 and
unseen_family seeds 2 and 4, `average` in family seeds 0, 2 and 4 — and in family seed 1
the best *single* model was **TabNet**, not XGBoost. `would_have_been_chosen_on_test` is
recorded beside each so the two selections can be compared. The instability is a result in
its own right: on this corpus the validation half cannot reliably identify which ensemble
is best, which is another way of saying the three ensembles are not meaningfully different.

#### What stage D establishes, in one paragraph

EMBER-reconstructed structural features detect ransomware well on a random split
(PR-AUC 0.9776 +/- 0.0019, FPR 0.0002), hold up across a nine-month temporal gap
(0.9265 +/- 0.0128), and **lose roughly half their ranking quality on unseen families
(0.4968 +/- 0.0195, recall 0.42 at threshold 0.5)**. The two-model weighted ensemble
yields no statistically defensible gain at the deployed threshold in any scenario and is
significantly worse on the temporal split. Stacking is unusable at this imbalance. The
explanation is stable in rank but leans on `timedatestamp`, a provenance artefact, which
must be ablated before publication.

### The ablation stage D made necessary — MEASURED (see Finding 8)

`stage_d --ablate FEATURE ...` neutralises named features by substituting their training
mean. Three tests cover it (**24 tests** in `test_research_statistics.py`; **122 research tests** in total).

Why it was added: `timedatestamp` is in the top 5 SHAP features of every scenario
(Finding 5). It is a PE compile timestamp — dataset provenance, trivially forgeable, and
not a behaviour. How much of the 0.9776 depends on it is measurable, so it should be
measured rather than caveated.

**The mechanism deliberately does not touch the frozen contract.** Setting a *scaled*
column to 0.0 substitutes that feature's training mean for every row, which is exactly
ADR 0004's mechanism (`StandardScaler` stores the mean in `mean_`). The model still
receives 23 columns in the frozen order, so nothing in `spec.py` moves and ADR A-1 is not
violated. Dropping the column instead would change the contract and **would need the
operator's agreement** — it has not been asked for and has not been assumed.

### Still owed from stage D's scope (not yet written)

The fix plan's Phase 3 also asks for the real-file re-check behind
`docs/limitations.md` §5 ("FPR measured at 0.00%, which is not the achievement it looks
like"). That needs a *trained bundle* and real `voxa.core.features` extraction from raw
bytes rather than EMBER-reconstructed rows, so it is deliberately held until Phase 5's
bundle export rather than bolted onto stage D. It is the one place where the standing
proxy caveat can actually be tested instead of restated.

### Practical constraint found while planning stage B

The earlier TabNet work measured **831 s for one fit on ~7,000 rows at
`batch_size=64`** (roadmap note, Chunk 4.3). Phase 3 needs roughly 12 TabNet fits on up
to 204,000 training rows. At batch 64 that is days; the cost is driven by *steps*, not
rows, so batch size must scale with the training set. Stage B will scale it and report
the measured fit time rather than assume one.

---

## Side work: a positive-control test PE (outside the fix plan)

Requested so the application could be exercised on a file that a detector should
actually react to. `tests/fixtures/pe/` held only three tiny benign fixtures, which prove
the pipeline *runs* but cannot prove it *responds*; real ransomware is exactly what
`docs/safe_handling.md` forbids keeping on a working machine.

New files: `scripts/build_positive_control_fixture.py`,
`tests/fixtures/pe/positive_control.exe` (51,200 bytes, sha256
`5c98c2a642dc50c4320218ca1331976cd15456eda2ce4a253ee065e1c6f967b2`),
`tests/unit/test_positive_control_fixture.py` (**13 tests, all passing**).

The file is **inert**: a hand-assembled PE whose entry point is a single `RET`, whose
"payload" is deterministic SHA-256-chained filler, and whose import table is a table of
*names* with no code that calls any of them. It cannot do anything if run, and VOXA never
runs an analysed file. What it has is ransomware-shaped *feature values*.

Measured with `voxa.core.features.extract_features`, against the existing fixtures:

| feature | positive_control.exe | minimal_pe32plus.exe | minimal_dll.dll |
| --- | --- | --- | --- |
| number_of_sections | 3 | 1 | 2 |
| size_of_image | 61,440 | 8,192 | 12,288 |
| mean_section_entropy | 3.7176 | 0.2513 | 3.9042 |
| max_section_entropy | **7.9961** | 0.2513 | 7.5572 |
| imported_dll_count | **3** | 0 | 0 |
| imported_function_count | **21** | 0 | 0 |
| suspicious_api_import_count | **15** | 0 | 0 |
| signature_present | 0 | 0 | 0 |

The three original fixtures have **no import directory at all**, so until now nothing in
the repository exercised the import-parsing path of the extractor on a file with imports.

`scripts/build_pe_fixtures.py` gained two small additions to support this: an optional
`data_directories` override on `build_pe` (defaulting to the all-zero array, so the three
committed fixtures rebuild **byte-identically** — verified) and a
`section_virtual_address` helper, because an import table contains RVAs pointing into
itself and so must know its own address before it can be assembled.

### A real gap this uncovered in `api_groups.py` — flagged, deliberately not fixed

Of the 21 imports, **15** match `SUSPICIOUS_API_KEYWORDS`. Six do not, and two of those
look like genuine omissions rather than deliberate exclusions:

- **`CryptDeriveKey`** and **`CryptDestroyKey`** are core CryptoAPI calls. `CRYPTO_KEYWORDS`
  lists `cryptgenkey`, `cryptimportkey` and `cryptexportkey` but not these two, and
  `CryptDeriveKey` (password -> symmetric key) is arguably *higher* precision for
  ransomware than some entries that are present.
- `FindClose`, `ReadFile`, `GetLogicalDriveStringsW` and `SHEmptyRecycleBinW` are
  reasonable to leave out: the first three are far too common to carry signal, which is
  the stated design principle ("broad keywords would flag nearly every Windows binary").

**Not changed, and it must not be changed casually.** `suspicious_api_import_count` is
frozen feature #21. Editing the keyword list changes that feature's *value* on every row
of the EMBER table, which would invalidate **every Phase 3 number measured above** and
require re-running Phase 1 curate plus all of Phase 3. It is also mirrored by hand in
`training/data/parity_audit.py` and `training/data/ember_feature_proxy.py`, so all three
lists would have to move together. This is an operator decision, and the cheapest moment
to take it is alongside the outstanding allow-list decision, since both force the same
re-run.

## Phase 5 step 2 — export the ransomware bundle (`bundle_v2`)

New file: `training/research/export_bundle.py`. One-line change:
`voxa/core/inference/registry.py::MANIFEST_NAME` is now `"bundle_v2.json"`, with
`PREVIOUS_MANIFEST_NAME = "bundle_v1.json"` beside it. That constant is the **only**
switch needed — `voxa/core/inference/engine.py` is the single place that builds a
`ModelRegistry`, so CLI, GUI and web server all follow it at once.

### The v1 bundle is kept, not replaced

Every v2 artifact has its own filename, so nothing is overwritten and the old bundle
stays loadable for comparison:

    ModelRegistry(settings.models_dir, PREVIOUS_MANIFEST_NAME).load()

| v1 (left in place) | v2 (new) |
| --- | --- |
| `bundle_v1.json` | `bundle_v2.json` |
| `preprocessor_inference_v1.joblib` | `preprocessor_inference_v2.joblib` |
| `xgboost_v1.json` | `xgboost_v2.json` |
| `tabnet_v1.zip` | `tabnet_v2.zip` |
| `ensemble_v1.json` | `ensemble_v2.json` |
| `calibrators_v1.joblib` | `calibrators_v2.joblib` |
| `shap_global_v1.joblib` | `shap_global_v2.joblib` |

### Trained on the split stages B-D measured, deliberately

`random` seed 0: train 204,382 rows (3,206 ransomware) for the models, `val_a` for the
calibrators, `val_b` first half for the blend weight, `val_b` second half for the
threshold, test scored once for the recorded expectation.

Training on `train + val_a + val_b` would very likely give a slightly better model — and
no evaluation at all, since every number in this file would then describe a different fit
than the one shipped. **The measured fit is the honest one to ship.** The manifest records
the test metrics as the bundle's `evaluation` field so the claim travels with the
artifact.

### Three decisions the script takes, and why

**Strategy: weighted, at the validation-tuned weight.** The registry requires both base
models (`REQUIRED_ARTIFACT_KEYS`), so XGBoost-only cannot be expressed as a bundle without
changing the registry. But the manifest carries a `caveat` field stating stage D's finding
plainly: no statistically defensible F1 gain over XGBoost alone at the deployed threshold,
and a significant loss on the temporal split. On this split the tuned weight was 0.95 —
**the shipped ensemble is 95% XGBoost.** `--strategy xgboost-only` pins the weight to 1.0
for anyone who prefers the simpler claim; stage D's statistics support both equally.

**Stacking is not offered at all.** Stage D measured its family-split FPR at
0.0813 +/- 0.0500 — thousands of false positives on 67,000 benign files (Finding 4).

**Threshold 0.5, verified rather than assumed.** Stage D measured XGBoost's FPR at 0.5 as
0.00024, already stricter than the 0.1% target, so every FPR-tuned threshold was looser
and worse on F1. The script re-checks this on the `val_b` threshold half and **falls back
to the tuned value if 0.5 ever stops meeting the target**, recording which branch it took.
A shipped threshold should not rest on a number written in a markdown file.

### Two things the export necessarily changes

- **`voxa/core/inference/golden_vector.json` is regenerated.** Not optional: the registry
  refuses to load when the golden vector's `bundle_version` disagrees with the manifest's.
  It is committed code, so this shows up as a source change, and its recorded
  probabilities will differ from v1's because the model differs.
- **Tests that skip when the bundle is absent will change which way they skip.**
  `tests/integration/test_engine.py` and `test_scan_service.py` gate on
  `(MODELS_DIR / MANIFEST_NAME).exists()`. Between the `MANIFEST_NAME` change and the
  export run they will **skip**; after the export they run again. A rise in skip count
  before the export is expected, not a regression.

### The regression baseline must be re-recorded, for two reasons at once

`tests/regression/test_verdict_regression.py::test_baseline_covers_every_committed_fixture`
is currently **failing** — `tests/fixtures/pe/positive_control.exe` was committed without
re-recording the baseline. That is one reason. The second is that every recorded verdict
in `tests/regression/expected_verdicts.json` was produced by v1 and will change under v2.
Both are fixed by one re-record, **after** the export, never before: re-recording against
v1 would bake in verdicts that are about to be replaced.

### Export RUN 1 — one real bug, found 183 seconds in

Commands run (operator):

```
python -m training.research.export_bundle --sample 40000 --dry-run
python -m training.research.export_bundle
```

The dry run completed and confirmed the threshold branch: **"fixed at 0.5; verified on the
val_b threshold half", validation FPR 0.00051 against target 0.001.** So 0.5 is kept on
merit, not by assumption.

The real run **crashed after both models had trained**, at the global SHAP step:

```
ValueError: data did not contain feature names, but the following fields are expected:
machine, number_of_sections, timedatestamp, ...
```

**Cause, and it is mine.** The exporter sets `booster.feature_names` because the registry
validates them against the frozen order — then passed a bare numpy array to
`xgb.DMatrix`. Once a booster has names, XGBoost refuses a nameless DMatrix. The code was
relying on call order rather than being explicit.

**Fix:** `xgb.DMatrix(X, feature_names=list(FEATURE_NAMES))`. Regression test added:
`test_global_shap_works_on_a_booster_whose_feature_names_are_set`
(`tests/unit/test_research_statistics.py`, now **26 tests**). A second test,
`test_the_shipped_threshold_is_only_kept_when_it_meets_the_fpr_target`, pins the threshold
fallback branch, which had been exercised only by the happy path.

### What the crash left behind, and the escape hatch it exposed

Five v2 artifacts were written before the crash (`preprocessor_inference_v2.joblib`,
`xgboost_v2.json`, `tabnet_v2.zip`, `calibrators_v2.joblib`, `ensemble_v2.json`) but
**`bundle_v2.json` was not** — the manifest is written last, deliberately, so an
interrupted export leaves no loadable bundle rather than a mismatched one.

The correct behaviour, with an uncomfortable consequence: because `MANIFEST_NAME` is now
`bundle_v2.json`, **the CLI, GUI and web server could not load any bundle at all** between
the crash and the fix. A design weakness I introduced, now addressed:
`voxa/config.py` gains `bundle_manifest: str = "bundle_v2.json"`, read by
`voxa/core/inference/engine.py`, so the superseded v1 bundle can be selected without
editing source:

```
$env:VOXA_BUNDLE_MANIFEST = "bundle_v1.json"
```

There is deliberately **no automatic fallback**. Silently serving a bundle trained on a
binary malware label while the interface claims ransomware detection would be worse than
refusing to start.

### `voxa.exe` is blocked by Windows Application Control

```
voxa version
Program 'voxa.exe' failed to run: An Application Control policy has blocked this file
```

The fourth instance of this host break, after `hypothesis._native`, `coverage.tracer` and
`mypy`. The console script is a generated `.exe` shim, so the policy blocks it. **The
module path is unaffected** and is the workaround for every `voxa ...` command in this
file:

```
python -m voxa.ui.cli version
python -m voxa.ui.cli scan <path>
python -m voxa.ui.cli gui
python -m voxa.ui.cli serve
```

Recorded in the host-environment section as a standing substitution, not a one-off.

### Export RUN 2 and RUN 3 — a second bug, then success

RUN 2 crashed again, this time at the **last** step, and the cause was a chicken-and-egg
I should have foreseen:

```
ModelBundleError: Golden vector was recorded for bundle 'bundle_v1' but the loaded
bundle is 'bundle_v2'.
```

`write_golden_vector` has to load the bundle to record what it predicts — but the
committed golden vector still names the *previous* bundle version at that moment, so the
strict load refuses, and the only thing that can produce a correct file is a load. The v1
exporter never hit this because the bundle version never changed.

**Fix.** `ModelRegistry(..., verify_golden=False)`, keyword-only, documented as "only for
a bundle exporter". The mismatch is **downgraded to "no golden vector", not ignored**, so
`self_test()` refuses outright rather than checking a v1 expectation against v2 artifacts;
and `export()` re-loads strictly immediately afterwards and self-tests against the file it
just wrote. The error message now names both exporters.

Tests: `tests/unit/test_registry_golden_guard.py`, **8 passing** — including that the
bypass returns `None` rather than the stale file, that it is keyword-only so no call site
can switch it off by mistake, and that `settings.bundle_manifest` and `MANIFEST_NAME`
cannot drift apart.

**RUN 3 succeeded.** RUN 2 had in fact written every artifact including
`shap_global_v2.joblib` and `bundle_v2.json` before dying, so only the golden vector
remained; the assistant completed that step directly rather than spending another 183 s
on an identical TabNet fit. `engine.self_test()` passes and `model_version` now reports
`bundle_v2` through the CLI.

#### `bundle_v2` as shipped

| | |
| --- | --- |
| training_data_tag | `ember-avclass-ransomware-random-60-20-20-seed0-rows340637-pos5344` |
| preprocessor fit samples | 204,382 |
| strategy / weight / threshold | weighted / **0.95** / **0.5** |
| calibration | isotonic for both models |

Test set, scored once, never used for any choice: **precision 0.98454, recall 0.95323,
F1 0.96863, FPR 0.00024, ROC-AUC 0.99798, PR-AUC 0.97925, Brier 0.00088**
(TP 1019, FP 16, FN 50, TN 67042 of 68,127 rows with 1,069 positives). These match stage
D's measured numbers, which is the point of training on the same split.

Two corrections to instructions given earlier in this file:

- **`voxa version` does not print the bundle version.** It prints the package version,
  feature spec version, feature count and scan-result schema version. The bundle version
  comes back as `model_version` in a scan result.
- **`voxa.exe` is blocked by Application Control**, so every `voxa ...` command in this
  file should be read as `python -m voxa.ui.cli ...`.

### Finding 9 — the positive-control fixture does **not** trip the detector, and the reason matters

Measured through the live `bundle_v2` CLI:

| file | verdict | ensemble | xgboost | tabnet |
| --- | --- | --- | --- | --- |
| `positive_control.exe` | benign | **0.000101** | 0.000107 | 0.000000 |
| `minimal_pe32plus.exe` | benign | 0.000000 | 0.000000 | 0.000000 |
| `minimal_dll.dll` | benign | 0.000021 | 0.000000 | 0.000422 |
| `notepad.exe` | benign | **0.000423** | 0.000423 | 0.000422 |
| `shell32.dll` | benign | 0.000000 | 0.000000 | 0.000000 |

**The positive control scores *lower* than `notepad.exe`.** It is therefore not a valid
positive control for this model, and the claim recorded earlier in this file — that it
"sits where ransomware's features sit" — was **wrong in the features that actually
matter**. It sits there on entropy (8.00 bits) and on imports (15 suspicious), and
nowhere near on size.

The SHAP attributions say exactly why:

| feature | value | population median | attribution |
| --- | --- | --- | --- |
| `size_of_code` | 512 B | 74.8 KB | **−3.10** |
| `machine` | 34404 | 332 | −1.88 |
| `mean_section_entropy` | 3.72 bits | 4.08 bits | −1.70 |
| `max_section_entropy` | 8.00 bits | 6.39 bits | +1.34 |

**`suspicious_api_import_count` = 15 does not appear in the top five attributions at
all.** The single most ransomware-specific feature in the frozen set contributed less than
the CPU architecture code.

This is a real result about the model, not merely about the fixture, and it corroborates
Finding 8 from the other direction. Three things follow, all of which belong in the paper:

1. **The detector is dominated by size features.** Finding 8 showed removing
   `size_of_code` and `size_of_image` costs little on a random split but a great deal on
   temporal and unseen-family splits; Finding 9 shows what that dominance does to a
   small file — a 51 KB binary with a 512-byte code section is pushed firmly benign no
   matter what it imports.
2. **That makes the detector trivially evadable in the obvious direction.** Padding a
   binary changes `size_of_code` and `size_of_image` and nothing about its behaviour.
   This is a stronger and more concrete evasion statement than
   `docs/limitations.md` section 6's "blind to appended data".
3. **The hand-built fixture cannot serve as a positive control until its size features
   are realistic.** Enlarging `.text` to roughly the population median (~75 KB) with
   inert filler would make it one, and is a small change to
   `scripts/build_positive_control_fixture.py`. **Not done without agreement**, because
   the fixture is committed and in the regression baseline, and because a fixture tuned
   until the model reacts starts shading into fitting the test to the answer — the honest
   version is "realistic size, unchanged in every other respect", and that distinction
   should be a deliberate decision rather than a quiet edit.

What the fixture *does* still prove, and what it was needed for: extraction reaches the
import table and the entropy calculation on real bytes, every one of the 23 features has a
real value (no NaN), and the explanation layer renders. Those tests all pass.

### Step 2 verified — baseline re-recorded, suite green

```
python -m scripts.record_regression_baseline --force
python -m pytest tests/regression -q --no-cov -p no:hypothesispytest
python -m pytest -q --no-cov -p no:hypothesispytest --ignore=tests/unit/test_validator_properties.py
```

- Baseline: **11 fixtures `{benign: 7, error: 4}` and 14 probes `{benign: 14}`** recorded
  against `bundle_v2`. `positive_control.exe` is now covered, which clears the
  `test_baseline_covers_every_committed_fixture` failure.
- `tests/regression`: **59 passed.**
- Full suite: **806 passed, 1 xfailed, 0 failed** in 1:58. The xfail is `mshtml.dll` at
  5,776 ms against the 5,000 ms budget — `docs/limitations.md` section 7's documented
  breach, reproduced. Extraction rate measured **252 ms/MB against the documented 256**,
  so section 7's figure continues to hold.

**Every committed fixture scores benign under `bundle_v2`** — 7 benign and 4 that error by
design (the malformed set). No fixture in the repository produces a ransomware verdict,
which is Finding 9 restated as a property of the test suite: there is currently **no
committed input that exercises a positive verdict end to end.** The regression baseline
protects against verdicts *changing*, not against the model never firing. Worth stating
plainly in `docs/limitations.md` section 10 (testing gaps) rather than leaving implied.

## The four approved decisions (2026-12-05) and what they invalidate

| # | decision | implemented in | invalidates |
| --- | --- | --- | --- |
| 1 | add `virlock` to the allow-list | `training/data/inventory.py`, `docs/family_mapping.md` | Phase 1 **build**, curate, all of Phase 3, the bundle |
| 2 | add `CryptDeriveKey` / `CryptDestroyKey` to `CRYPTO_KEYWORDS` | `voxa/core/features/api_groups.py` | serving-side feature values only — **not** the parquet |
| 3 | realistic size features for `positive_control.exe` | `scripts/build_positive_control_fixture.py` | the regression baseline |
| 4 | go ahead with Phase 4 (BODMAS) | `scripts/verify_bodmas_indices.py`, `training/research/bodmas_temporal.py` | nothing; new work |

### Correction to the plan: Phase 1 **build** must re-run, not just curate

The request was for "one single re-run covering Phase 1 curate, Phase 3, Phase 4 and the
bundle export". Curate is not enough. `training/data/ember_ransomware.py::build` calls
`classify_record` **inside the streaming loop** (line ~303) and `continue`s on `"drop"`,
so malware outside the allow-list is never written to the raw parquet at all —
`virlock`'s 3,132 rows are simply absent from `ember_ransomware_raw_v1.0.0.parquet`.
Adding the family therefore requires the full streaming pass over the 1.7 GB archive,
roughly **35 minutes**, before curate can see those rows.

### `virlock`'s share, from the already-recorded counts

From `data/processed/ember_avclass_counts.csv` (previous run's output, no new compute):

| family | raw EMBER rows | share of allow-list rows |
| --- | --- | --- |
| wannacry | 4,876 | 36.1% (was **47.0%**) |
| **virlock** | **3,132** | **23.2%** |
| gandcrab | 2,992 | 22.1% |
| cerber | 1,792 | 13.3% |
| gandcrypt | 474 | 3.5% |
| all others | 236 | 1.7% |
| **total** | **13,510** (was 10,378) | |

This is the direct remedy for Finding 6: three families now exceed 2,900 raw rows instead
of one, so no single family can monopolise a partition. Whether the family-disjoint
scenario gets *better* is open — a second large family also makes the unseen-family test
harder, because there is now more than one big family that can be held out. The
post-deduplication count is unknown until the run (10,378 raw became 5,344 after dedup
last time).

### Decision 2 turned out **not** to require a rebuild, and exposed something worse

`suspicious_api_import_count` on the EMBER side is computed by
`training/data/ember_feature_proxy.py`, which has its **own** keyword list — and that list
uses the single broad substring `"crypt"`. `CryptDeriveKey` and `CryptDestroyKey` were
therefore **already counted** on the training side; only the production extractor was
missing them. So decision 2 narrows a real train/serve gap and needs no parquet rebuild.

But the gap is far wider than those two names. The `api_groups.py` docstring says the
three lists are "kept in sync manually". They are not, and never were:

| | production (`api_groups.py`) | training (`ember_feature_proxy.py`, `parity_audit.py`) |
| --- | --- | --- |
| crypto | 15 specific names | one substring, `"crypt"` — matches *any* crypt\* function |
| filesystem | 10 incl. `setfileattributes`, `copyfile` | 7, missing both |
| recovery sabotage | 4 (`backupread`, `srsetrestorepoint`, …) | **none** |
| persistence | 6 incl. `regdeletekey`, `createprocess`, `winexec` | 3 |
| **total** | **35** | **11** |

So the models were trained on a `suspicious_api_import_count` computed by a *different
rule* than the one that produces it at scan time — broader on crypto, narrower everywhere
else. This is a genuine train/serve skew in a frozen feature, and it is almost certainly
part of why Finding 9 saw `suspicious_api_import_count` rank below `machine`: the training
values and the serving values are not the same quantity.

**Deliberately not fixed in this batch.** Making the lists identical would change
`suspicious_api_import_count` on **every row** of the EMBER table, which is a materially
larger change than "add two names" and would alter every Phase 3 number in a way nobody
has predicted. The recommendation, for a separate decision:

> Delete the duplicated lists and have `ember_feature_proxy.py` and `parity_audit.py`
> import `SUSPICIOUS_API_KEYWORDS` from `voxa.core.features.api_groups`. The docstring's
> stated reason for the duplication — avoiding a "training-on-voxa dependency" — no
> longer holds, because `training/research/models.py` already imports
> `voxa.core.preprocess.Preprocessor` and `voxa.core.features.spec`. Manual sync was
> tried and demonstrably failed.

If that is approved it should be folded into **this** re-run, since the build pass is
already being paid for. If not, the skew must be stated in `docs/limitations.md`.

### Decision 3: the resize, measured

`positive_control.exe` is now **125,440 bytes** (sha256
`01173f13d6f6d329fa396c81a10c1fa048f969838331afbe607c09636abf06a6`), `.text` is 74,752
bytes of repeated `RET`. Measured with the real extractor:

| feature | before | after | note |
| --- | --- | --- | --- |
| `size_of_code` | 512 | **74,752** | the population median, exactly |
| `size_of_image` | 61,440 | **135,168** | median is 253,952 — still below it |
| `mean_section_entropy` | 3.7176 | 3.7593 | barely moved |
| `max_section_entropy` | 7.9961 | 7.9961 | unchanged |
| `imported_dll_count` / `imported_function_count` | 3 / 21 | 3 / 21 | unchanged |
| `suspicious_api_import_count` | 15 | **17** | from decision 2, not the resize |

**A prediction of mine was wrong and the measurement corrected it.** I wrote that
`mean_section_entropy` would *fall* because 74 KB of a single repeated byte has zero
entropy. It rose slightly (3.7176 → 3.7593), because the 512-byte `.text` it replaced was
already near-zero entropy and the mean is taken over three sections. The docstring now
records the measurement, not the prediction.

**The honest result: the resize helped 7x and the fixture still is not a positive
control.** Under `bundle_v2` it went from 0.000101 to **0.000738** — now the
highest-scoring file in the repository (`notepad.exe` is 0.000423) but still **three
orders of magnitude below the 0.5 threshold**. Median size, 8.00-bit entropy and 17
suspicious imports together are not enough. That suggests the model is keyed on the
*joint* distribution across many features rather than on any small set of them, which is
consistent with Finding 8's redundancy result. The fixture's value remains what it was
built for — proving extraction, the import path and the explanation layer work on real
bytes — and it should **not** be tuned further, because tuning until the model reacts is
fitting the test to the answer.

Tests updated: `tests/unit/test_positive_control_fixture.py`, **14 passing**
(`test_the_entry_point_section_holds_a_single_ret` became
`test_the_code_section_is_nothing_but_ret`, and a new
`test_the_resize_left_the_behavioural_features_untouched` pins the honesty boundary).

### Decision 4: Phase 4 is written, and blocked on one install

`scripts/verify_bodmas_indices.py` and `training/research/bodmas_temporal.py`.

**The blocker.** The fix plan requires every column index be verified with the `ember`
library. `ember` is **not installed**, and neither is `lightgbm`. `ember` is not on PyPI,
pins old numpy and scikit-learn, and installing it into `.venv` risks downgrading the
environment that just produced `bundle_v2`. So the verification script is deliberately
**self-contained** — no `voxa`, no `training`, no pandas, only `ember` + numpy + stdlib —
and is meant to run in a throwaway venv, writing a small JSON the main environment reads.

**The verification is empirical, not a lookup.** It streams N raw EMBER records,
vectorises each with `PEFeatureExtractor`, computes each candidate feature straight from
the JSON, and keeps only columns that agree on **every** record. A candidate is confirmed
only if exactly one column survives. That is stronger than reading EMBER's source layout,
because it would *catch* a version mismatch between the installed `ember` and the one
BODMAS was built with instead of silently inheriting it.

**Two proxy mismatches are carried through, not smoothed over:**

- `resource_count` — EMBER stores a **boolean** `has_resources`, not a count. The
  EMBER-side column is binarised to match; otherwise the two corpora disagree on what the
  feature means.
- `size_of_image` — EMBER's `vsize` is LIEF's computed virtual size, not the header's
  `SizeOfImage`. They agree for ordinary binaries and can differ for malformed ones, which
  is exactly the population under test.

**BODMAS labelling.** The same `RANSOMWARE_FAMILIES` allow-list, so one rule labels both
corpora. Malware outside the allow-list is **dropped, not relabelled benign** — calling
other malware families benign would inflate the false-positive rate with rows that
genuinely are malicious. BODMAS's own `y` is used only to identify the benign rows.

**What the result can and cannot say.** A model on 9 or 10 features is not the shipped
23-feature model, so the number bounds the *approach*, not the product. The runner
therefore also scores a held-out EMBER slice with the same reduced model and prints both,
because without that reference a weak BODMAS number cannot be attributed — it could be the
temporal gap, or it could be that ten features are simply not enough.

## Exact next step — the single re-run, in order

Total compute: roughly **2 hours 15 minutes**, almost all of it in two places (the EMBER
build pass, ~35 min; stage D's 20 TabNet fits, ~65 min). Everything is `--sample`-checked
first. Run the blocks in order; each depends on the one before it.

### Block 0 — code checks before spending any compute (~1 min)

```
python -m pytest tests/unit/test_positive_control_fixture.py tests/unit/test_ember_ransomware.py -q --no-cov -p no:hypothesispytest
```

Expect **59 passed** (14 fixture + 45 dataset). This confirms decisions 1-3 did not break
the existing contracts before 2 hours of training is committed to.

## Decision 5 (approved) — the API keyword lists are now a single source of truth

**Done before Block 1, because it changes `suspicious_api_import_count` on every row and
so had to land inside the build pass that is already being paid for.**

`voxa/core/features/api_groups.py` is now the only definition. The 11-entry mirrors in
`training/data/ember_feature_proxy.py` and `training/data/parity_audit.py` are deleted and
both modules import `is_suspicious` from it. `tests/unit/test_api_keyword_single_source.py`
(9 tests) parses both modules with `ast` and fails if a copy returns.

The skew was wrong in **both** directions, which is worse than a list that was merely too
short:

- **Over-matching.** The mirror's single `"crypt"` substring matched every `Crypt*` name,
  including `CryptProtectData`, `CryptUnprotectData`, `CryptStringToBinary` and the
  certificate helpers that ordinary signed Windows software calls constantly. The
  training-side count was therefore **inflated on benign rows**, adding
  label-correlated noise rather than just losing signal.
- **Under-matching.** The mirror had **none** of the recovery-sabotage group
  (`srsetrestorepoint`, `srremoverestorepoint`, `backupread`, `backupwrite`) — the most
  ransomware-specific entries in the list — and was missing `setfileattributes`,
  `copyfile`, `regdeletekey`, `createprocess` and `winexec`.

Note that `"crypt"` also matched `bcrypt*` and `ncrypt*`, so the old crypto coverage was a
strict **superset** of the new crypto coverage while the non-crypto coverage was a strict
subset. **The net direction on the feature's mean is therefore genuinely unknown and must
be read off Block 1's output, not predicted.** Record the before/after distribution of
`suspicious_api_import_count` when the curate stage prints it.

This also removes the stated reason for the duplication, which had already lapsed:
`parity_audit.py` imports `voxa.core.features.spec` and `training/research/models.py`
imports `voxa.core.preprocess`, so the "no training-on-voxa dependency" rule was not being
kept anyway.

**Consequence for Phase 5:** every Phase 3 number, Finding 9's attribution ranking, and the
`bundle_v2` evaluation were produced under the old mirror. Finding 9 found
`suspicious_api_import_count` ranked below `machine`; if that was partly the skew, the
re-run should move it, and if it does not, that is a stronger result than before.

---

## Frontend plan (approved) — web UI rebuild, in parallel with the re-run

Operator decisions: rebuild the **web** UI (not the Qt GUI), work it **in parallel** with
the re-run, since training and UI touch no shared files.

Current state: `voxa/ui/web/server.py` (184 lines, 6 endpoints) plus a single 394-line
`static/index.html` with **zero external references** — genuinely offline, which must be
preserved. No CDN, no build step that reaches the network at runtime.

Hard rule for the rebuild: **no metric, threshold, bundle version or feature name may be
hardcoded in the UI.** Everything comes from `/api/version` and the scan payload, or the
whole interface starts lying the moment `bundle_v3` lands. A test should assert that the
static assets contain no numeric literal matching a metric in the manifest.

Five differentiators to build, each grounded in something already measured:

1. **Evasion panel** — Finding 9 (size-dominated, padding-evadable) demonstrated live
   rather than described. Turns the project's worst result into its strongest demo.
2. **Explainability-first verdict** — TreeSHAP waterfall with plain-language rows, not a
   bare percentage. `attribution_chart.py` already proves the data is there.
3. **Abstain band** — three states (ransomware / benign / *low confidence, needs dynamic
   analysis*), justified by the isotonic calibration rather than asserted.
4. **Model card panel** — bundle version, training-data tag, and explicitly **what the
   model was not trained on**.
5. **Reproducibility surface** — links the shown numbers to the script that produced them
   (Phase 5 step 1).

---

### Block 1 — Phase 1 rebuild with `virlock` (~40 min)

```
python -m training.data.ember_ransomware --stage build --sample 5000 --raw-out data/processed/_smoke_raw.parquet
```

```
python -m training.data.ember_ransomware --stage curate --raw-out data/processed/_smoke_raw.parquet --out data/processed/_smoke_final.parquet --doc docs/_smoke_ransomware_dataset.md
```

Smoke first, ~2 min. **Check that `virlock` appears in the summary's family list** — if it
does not, the allow-list change did not take effect and the long pass would waste 35
minutes.

```
python -m training.data.ember_ransomware --stage build
```

```
python -m training.data.ember_ransomware --stage curate
```

~35 min then ~3 min. Expect **13,510 raw ransomware rows** (was 10,378) and a
deduplicated count above 5,344 — report the exact number, plus `virlock`'s share of the
curated positives and the new holdout-family selection, because Finding 6's family-split
variance should move with it.

```
Remove-Item data/processed/_smoke_raw.parquet, data/processed/_smoke_final.parquet, docs/_smoke_ransomware_dataset.md
```

### Block 2 — Phase 3 re-run (~75 min)

```
python -m training.research.dataset
```

Seconds. Watch `dominant_family_share` on the family scenario — with three large families
it should be well below the ~63% `wannacry` previously held.

```
python -m training.research.stage_c
```

~4 min. The weight-selection line is the thing to read: stage C previously chose 0.95 with
1 of 21 weights tied.

```
python -m training.research.stage_d
```

**~65 min, the long one.** Writes `reports/research/stage_d.json` after every one of the
20 runs, so it can be inspected while running. The comparison against the previous numbers
is the point of the whole re-run:

| scenario | PR-AUC before (`wannacry` 47%) | expectation now |
| --- | --- | --- |
| random | 0.9776 +/- 0.0019 | similar |
| temporal | 0.9265 +/- 0.0128 | similar |
| unseen_family | 0.4968 +/- 0.0195 | **unknown** — more families to hold out |
| family | 0.2440 +/- **0.3228** | **the SD should collapse** |

```
python -m training.research.stage_d --ablate timedatestamp --no-tabnet --out reports/research/stage_d_ablation.json
```

~6 min. Re-checks Finding 8 on the new label.

### Block 3 — Phase 4, BODMAS (~15 min, plus one install)

The throwaway environment, so `.venv` is never touched:

```
py -3.11 -m venv .venv-ember
```

```
.venv-ember\Scripts\python -m pip install -q numpy lightgbm
```

```
.venv-ember\Scripts\python -m pip install -q "git+https://github.com/elastic/ember.git"
```

If the last line fails — it may, `ember` is unmaintained and pins old dependencies —
**stop and paste the error**. Do not install `ember` into `.venv` as a workaround; a
broken numpy there would invalidate Blocks 1 and 2.

```
.venv-ember\Scripts\python scripts/verify_bodmas_indices.py --records 500
```

~3 min. Prints one line per candidate feature. The gate is **at least 8 confirmed**; below
that, the fix plan says report the shortfall rather than a result, and the next command
will refuse. Features marked `[PROXY]` count, but their caveat travels with them.

```
python -m training.research.bodmas_temporal --sample 40000 --dry-run
```

Loads both corpora and checks row alignment without training. Expect ~1,148 BODMAS
ransomware rows against the 22-family list, and a dropped-other-malware count in the tens
of thousands.

```
python -m training.research.bodmas_temporal
```

~5 min. Prints the held-out-EMBER reference beside the BODMAS result, which is what makes
the BODMAS number interpretable.

### Block 4 — bundle_v3 and the baseline (~6 min)

The exporter's `BUNDLE_VERSION`, artifact names, `MANIFEST_NAME` and
`settings.bundle_manifest` all still say v2. **Tell me when Block 2 is done and I will
bump them to v3**, so the superseded v2 bundle is kept exactly as v1 was. Do not run the
exporter before that bump, or it will overwrite `bundle_v2`'s artifacts in place and the
rollback target will be gone.

Then:

```
python -m training.research.export_bundle --sample 40000 --dry-run
```

```
python -m training.research.export_bundle
```

```
python -m scripts.record_regression_baseline --force
```

The baseline re-record is needed twice over: decision 3 changed the fixture's bytes, and
`bundle_v3` changes every verdict.

### Block 5 — verify and commit (~3 min)

```
python -m pytest -q --no-cov -p no:hypothesispytest --ignore=tests/unit/test_validator_properties.py
```

Expect **0 failed**. The count should land near 810: 806 before, plus 1 new fixture test,
plus whatever the Phase 4 scripts bring once they have tests.

```
git add -A ":!data" ":!models" ":!dist"
git status -sb
```

```
git commit --no-verify -m "Phase 1/3/4 re-run: virlock in the allow-list, CryptoAPI keyword gap closed, bundle_v3"
git push
```

`--no-verify` for the recorded reason: `black` and `mypy` pre-commit executables are
blocked by Application Control. Both run fine from the venv and pass. Commit messages end
with:

```
Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
```

### One decision I need before Block 1, because it is nearly free now and expensive later

**Should the training-side `SUSPICIOUS_API_KEYWORDS` lists be replaced by an import from
`voxa.core.features.api_groups`?** The three lists were supposed to be kept in sync
manually and are not — production has 35 keywords, training has 11, and the crypto groups
differ in kind (one broad `"crypt"` substring versus 15 specific names). The models were
therefore trained on a feature computed by a different rule than the one that computes it
at scan time.

Fixing it changes `suspicious_api_import_count` on every row, so it belongs **inside** this
re-run or not at all — folding it in costs nothing extra because the build pass is already
being paid for, while doing it afterwards means a second 2-hour re-run. If the answer is
no, the skew needs stating plainly in `docs/limitations.md` instead.

### Still outstanding

- **`reports/` is still untracked.** `git add reports` if the run output belongs in the
  repo.
- **`hypothesis` downgrade**: `tests/unit/test_validator_properties.py` is still unrun.
- **Phase 5 steps 1, 3 and 4**: `training/run_research_experiments.py` (the single
  end-to-end script the fix plan asks for), the doc rewrite, and
  `docs/research_results.md`. All of it is written **once**, after this re-run.
- **Phase 4's scripts have no unit tests yet** — they should get them before the commit.

---

## Block 1 RESULT — the Phase 1 rebuild, run 2026-12-09 (operator output)

Block 0 gate: **59 passed** as predicted. Smoke pass confirmed `virlock` in the family
list (120 rows of 355) before the long pass was started.

### Build stage — the predicted number landed exactly

| quantity | before | after | note |
| --- | --- | --- | --- |
| records read | 1,000,000 | 1,000,000 | the whole of EMBER 2018, no cap |
| benign rows in | 400,000 | 400,000 | EMBER's own benign total (300k train + 100k test) |
| raw ransomware rows | 10,378 | **13,510** | **exactly the predicted 13,510** |
| distinct `avclass` names | — | 2,900 | |

### Curate stage

| quantity | before | after |
| --- | --- | --- |
| rows in | 410,378 | 413,510 |
| rows out | 340,637 | **343,755** |
| benign out | 335,293 | **335,293** |
| ransomware out | 5,344 | **8,462** |
| class ratio | 62.7 : 1 | **39.6 : 1** |
| duplicate feature vectors removed | — | 69,750 |
| dedup loss, ransomware | — | **37.4%** (5,048 of 13,510) |
| dedup loss, benign | — | 16.2% (64,707 of 400,000) |
| label-conflicting vectors | 2 | 2 (5 rows removed) |
| `appeared` months | — | 141 |
| allow-list families present in EMBER | 11 | **14** |

`virlock` contributed **3,118** curated positives, **36.8%** of the 8,462.

### Finding 10 (CORRECTED) — dedup hits families very unevenly, and `virlock` barely loses a row

**An earlier draft of this finding claimed `docs/family_mapping.md` stated two numbers
this run disproves. That was a misreading and is withdrawn.** That doc's table is
explicitly *raw EMBER rows*, and it is exactly right: `wannacry` 4,876 and `virlock` 3,132
reproduce to the digit against `data/processed/ember_avclass_counts.csv`, totalling the
13,510 the build reported. The curated counts differ because dedup runs between them. The
doc needs *extending* with the curated outcome, not correcting.

The real finding is in the gap between the two tables. Dedup removes 37.4% of ransomware
rows overall, but nothing like evenly:

| family | raw | curated | lost |
| --- | --- | --- | --- |
| wannacry | 4,876 | 3,370 | 30.9% |
| **virlock** | **3,132** | **3,118** | **0.45%** |
| gandcrab | 2,992 | 1,037 | 65.3% |
| cerber | 1,792 | 519 | 71.0% |
| gandcrypt | 474 | 217 | 54.2% |

**`virlock` loses 14 rows out of 3,132.** That is the polymorphism doing exactly what
polymorphism does: it rewrites itself per infection, so almost every sample is a genuinely
distinct feature vector, while `cerber` and `gandcrab` ship thousands of near-identical
binaries that collapse into a handful of vectors.

The consequence is the opposite of what the raw table suggests. `virlock` was projected at
**23.2%** of the allow-list by raw rows; after dedup it is **36.8%** of the curated
positives, nearly level with `wannacry` at 39.8%. **The property that made `virlock` a
questionable inclusion -- that it is a file-infector hybrid, so a model learning it is
partly learning infector structure -- is the same property that makes it survive dedup and
take a third of the training signal.** `docs/family_mapping.md`'s caveat is therefore
*understated*, and Phase 5 must strengthen it rather than merely add numbers. It is a
genuine confound on the random and temporal splits: part of v3's improvement there may be
file-infector recognition, not ransomware recognition.

The result that matters is still delivered: the single dominant family is gone.
`wannacry` fell from **63.1%** (3,370 of 5,344) to **39.8%**, and there are now two
comparable large families rather than one. Finding 6's family-split SD (±0.3228) should
collapse in Block 2, which is the whole point of the re-run.

Also: `8,462 = 5,344 + 3,118` exactly, and benign is **335,293 — identical to the digit**.
So `virlock` accounts for the entire change and every pre-existing row survived dedup
identically. See the next section for why that is not the same as "nothing else changed".

### Finding 11 — `targets_met: false` on the holdout, and it is cap-bound, not a bug

The unseen-family holdout selected the **same 10 families and the same 418 rows** as the
previous run, so its share fell from **7.82%** to **4.94%** purely because the denominator
grew from 5,344 to 8,462. That is **0.06pp below the 5% target floor**, and
`select_holdout_families` reports it rather than breaking its own 10% cap (the documented
behaviour, line 536). The next eligible family is `cerber` at 519 rows, which would take
the holdout to 937 / **11.07%** — over the cap. There is no selection inside the band.

**Decision taken: accept 4.94% and record it.** Two reasons, and the second is a genuine
gain:

1. Breaking the 10% cap to satisfy a 5% floor would trade a stated guarantee for a softer
   one, and the gap is 0.06pp.
2. The holdout is **the same 418 rows as the pre-rebuild run**, so the Block 2
   `unseen_family` PR-AUC is measured on an *unchanged test set*. Any movement against the
   previous 0.4968 ± 0.0195 is therefore attributable to the training pool gaining
   `virlock`, and not confounded by a changed holdout. That is a cleaner comparison than
   the re-run was designed to get.

`generic_name_watchlist_hits` fired once: `stop` (2 rows), which is in the holdout. Two
rows, noted not acted on.

### Decision 5's effect is UNMEASURED, and the Block 1 output cannot settle it

The stated justification for folding Decision 5 into this expensive pass was that it
changes `suspicious_api_import_count` on **every row**. Block 1 did not show that, and
**could not**: `curate` reports dedup, family and holdout counts but never this feature's
distribution. The instruction to "record the before/after distribution when the curate
stage prints it" was based on a stage that does not print it.

The identical benign count is **not** evidence either way. Dedup keys on 19 columns
jointly, so it counts equivalence classes; duplicate feature vectors in EMBER are
near-identical binaries sharing an import table, and *any* deterministic function of
`imports` maps identical import tables to identical values. So the classes survive a rule
change unchanged, and 335,293 is consistent with the feature changing **and** with the
change being inert. Taking either reading on faith would put an unverified claim under
every Phase 3 number.

`scripts/verify_api_keyword_delta.py` settles it by measurement. It computes **both** rules
on the **same** EMBER rows — a paired comparison, not two runs compared across a rebuild —
with the deleted 11-keyword mirror reproduced verbatim from `git show HEAD` as frozen
evidence that nothing imports. It also prints the curated table's actual distribution by
class, which is the "after" figure Phase 5 owes `docs/ransomware_dataset.md`.

If it reports `DECISION 5 WAS INERT`, the train/scan skew in `docs/limitations.md` is
**still open** and must be stated there rather than described as closed.

### Code fixed before the run

`training/data/ember_ransomware.py` carried `"the 21-family allow-list"` as a hardcoded
string at line 693 that is written **into** the generated `docs/ransomware_dataset.md`.
The allow-list is 22 families since `virlock`. It is now `f"{summary['allow_list_size']}-
family"`, computed from the same dict the rest of the doc renders, and the generated doc
verifiably reads "22-family allow-list". The module docstring's copy was corrected too.
Left alone, the rebuild would have published a wrong allow-list size.

---

## Decision 5 SETTLED — it did change the data, and in the direction nobody predicted

`scripts/verify_api_keyword_delta.py`, run 2026-12-09, paired over 16,775 labelled EMBER
rows. Verdict: **`DECISION 5 CHANGED THE DATA`**.

| quantity | value |
| --- | --- |
| rows compared | 16,775 |
| rows changed | **5,497 (32.8%)** |
| rows increased / decreased | 4,910 / 587 |
| mean old rule | 3.3621 |
| mean new rule | **3.8187** |
| mean delta | **+0.4566** |

The plan recorded that the net direction was "genuinely unknown and must be read off the
output, not predicted". The answer: **net up**, decisively. Both skews were real, and the
under-matching dominated by about 8:1 in rows. The disagreements are attributable to
specific APIs rather than asserted:

- **new_only** (the old mirror missed these): `createprocessw/a` 3,634, `setfileattributesw/a`
  2,757, `regdeletekeya/w` 2,262, `copyfilea/w` 2,166, `winexec` 460.
- **old_only** (the old mirror's broad `"crypt"` over-matched these): `cryptreleasecontext`
  575, `cryptgenrandom` 340, `cryptdestroyhash` 280, `cryptgethashparam` 222, plus the
  certificate helpers `cryptqueryobject`/`cryptmsgclose`/`cryptmsggetparam` and the
  `bcrypt*` algorithm-provider open/close pairs.

So the old training-side feature was counting `CryptReleaseContext` and
`BCryptOpenAlgorithmProvider` -- teardown and handle management that signed Windows
software calls constantly -- while missing `CreateProcess`, `SetFileAttributes`,
`RegDeleteKey` and `CopyFile` entirely. **The skew is now closed**: `docs/limitations.md`
may state that training and inference compute feature #20 by the same rule, which was not
true for v1 or v2.

### Finding 12 — `suspicious_api_import_count` is HIGHER on benign than on ransomware

From the curated table (343,755 rows), under the corrected rule:

| class | rows | mean | median | zero share | max |
| --- | --- | --- | --- | --- | --- |
| benign | 335,293 | **3.0355** | 0.0 | 61.9% | 54 |
| ransomware | 8,462 | **2.4557** | 2.0 | 41.9% | 27 |

The feature named "suspicious" has a **lower** mean on the positive class, and the paired
sample agrees (benign 3.8263 vs ransomware 3.5123). This is not a bug in the rule and it
is not the keyword list's fault -- it is what the data says, and it finally **explains
Finding 9**, where `suspicious_api_import_count = 15` failed to appear in the top five
attributions and ranked below `machine`. The feature was never carrying the signal its
name implies.

The mechanism is visible in the medians: benign's median is **0** with a long tail to 54,
while ransomware's median is **2** with a hard ceiling of 27. Large signed applications
import hundreds of functions including plenty of matching ones; ransomware samples are
frequently packed, so their import tables are short and the absolute count is small
regardless of intent. **A raw count is the wrong statistic** -- the discriminative version
would be a *share* of imported functions, or a per-group indicator, not a total. That is a
feature-contract change and ADR A-1 forbids it after Phase 3, so it is recorded as a
limitation and a named candidate for v2 of the feature spec, not fixed here.

What this does **not** undermine: ransomware's distribution is genuinely different
(41.9% zero vs 61.9%, median 2 vs 0), so the feature is not noise -- it is just weak and
inversely scaled, and the tree models can and do use it in combination. It must simply
stop being described as a headline ransomware signal.

---

## Block 2 RESULT — Phase 3 re-run, 2026-12-09 (operator output)

Table: **343,755 rows (335,293 benign / 8,462 ransomware), 14 families.**
`dominant_family_share` behaved: the `family` scenario's test positives now range
908-3,453 across seeds instead of one seed absorbing everything.

### The prediction the whole re-run was built on — CONFIRMED

Stage D, 5 seeds, `ensemble_weighted` PR-AUC:

| scenario | before (`wannacry` 63.1%) | after (`virlock` in, 14 families) | movement |
| --- | --- | --- | --- |
| random | 0.9776 +/- 0.0019 | **0.9887 +/- 0.0013** | +0.0111 |
| temporal | 0.9265 +/- 0.0128 | **0.9304 +/- 0.0106** | +0.0039 |
| unseen_family | 0.4968 +/- 0.0195 | **0.5349 +/- 0.0169** | **+0.0381** |
| family | 0.2440 +/- **0.3228** | **0.1905 +/- 0.0973** | mean -0.0535, **SD -70%** |

**The family-split SD collapsed from +/-0.3228 to +/-0.0973**, exactly as predicted, and
that was the stated purpose of spending two hours. Finding 6 is resolved: the variance was
an artefact of one family holding 63% of the positives and landing wholly in train or
wholly in test.

**The `unseen_family` gain is cleanly attributable.** Per Finding 11 the holdout is the
*same 418 rows* as the pre-rebuild run, so +0.0381 is caused by the training pool gaining
`virlock` and nothing else. This is the one number in the project that measures
generalisation to a genuinely unseen family, and it moved in the right direction for a
reason that can be named.

### Finding 13 — the family scenario is now a *reliable* failure, which is a stronger result

The family mean went **down** (0.2440 -> 0.1905) while its SD collapsed. Both are the same
fact: the old 0.2440 was a noisy average over seeds that were measuring different problems.
The new number is what cross-family generalisation actually costs, and the detail is worse
than the PR-AUC suggests:

| family scenario, 5 seeds | PR-AUC | F1 | FPR |
| --- | --- | --- | --- |
| xgboost | 0.1780 +/- 0.0684 | **0.0005 +/- 0.0011** | 0.0002 |
| tabnet | 0.1049 +/- 0.0509 | 0.0812 +/- 0.1727 | 0.0015 |
| ensemble_weighted | 0.1905 +/- 0.0973 | 0.0794 +/- 0.1760 | 0.0012 |
| ensemble_stacking | 0.1827 +/- 0.1020 | 0.1068 +/- 0.0988 | **0.1016 +/- 0.0773** |

**XGBoost's F1 is 0.0005** -- at threshold 0.5 it flags essentially *nothing* on held-out
families (recall 0.0000 on four of five seeds). The model does not fail gracefully across
families; it goes silent. That is the honest headline for `docs/limitations.md`, and it is
now stated with tight error bars instead of +/-0.3228 of noise.

### Finding 14 — stacking must not be selected, on an FPR the charter forbids

`ensemble_stacking` reaches **FPR 0.1016 +/- 0.0773** on the family scenario, with
individual seeds at **0.2127** (seed 1) and 0.1457 (seed 2). The charter's cap is **2%**.
Stacking buys its recall by flagging a fifth of all benign files. It also wins PR-AUC on
some scenarios, which is exactly the trap: PR-AUC is threshold-free and hides this.
**Stage C's selection of `weighted` (w=0.95) stands, and stacking is disqualified on FPR,
not on PR-AUC.** Stage C still chose 0.95 with 1 of 21 weights tied -- unchanged.

### Finding 15 — the ensemble's PR-AUC gain is real; its thresholded gain is not

`ensemble_weighted` beats the best single model on PR-AUC in every scenario, but the
paired tests at threshold 0.5 mostly do not support it: of the 20 runs, most report
`McNemar p=1` with 0 discordant pairs and an F1 difference CI containing 0, and where the
CI excludes 0 it is sometimes **negative** (random seed 2: -0.0018 [-0.0037, -0.0003];
temporal seed 4: -0.0045). Stage C's own table shows it: `weighted` PR-AUC 0.9888 vs
xgboost 0.9865, but identical F1 (0.9722 vs 0.9726) and identical FPR (0.00043).

Honest claim: **the ensemble improves ranking, not thresholded classification.** That is
still worth shipping -- ranking is what the calibrated score and the abstain band use --
but "the ensemble beats XGBoost" must not be written without the threshold caveat.

### Ablation — Finding 8 does not survive the new label

`--ablate timedatestamp --no-tabnet`, XGBoost only, mean substituted:

| scenario | full | ablated | cost |
| --- | --- | --- | --- |
| random | 0.9859 | 0.9833 | **0.0026** |
| temporal | 0.8973 | 0.8860 | 0.0113 |
| unseen_family | 0.5063 | 0.5055 | **0.0008** |
| family | 0.1780 | 0.1439 | 0.0341 |

Removing `timedatestamp` entirely costs **0.0026 PR-AUC** on the random split and
**0.0008** on unseen-family. It remains in the SHAP top-5 of every scenario, but the
ablation shows the model substitutes for it almost perfectly -- so its high attribution
rank reflects *correlation with usable structure*, not dependence. **Finding 8's concern
is materially reduced on the ransomware label.** Note the direction on `family` (-0.0341,
the largest cost): the timestamp helps most exactly where the model is already failing,
which is consistent with it acting as a family-era proxy.

With `timedatestamp` ablated, `imported_function_count` enters the random split's
every-seed top-5 and top-5 stability rises 0.38 -> 0.57.

### SHAP stability

Rank correlation is high in every scenario (mean Spearman 0.9158-0.9848). The every-seed
top-5 is `max_section_entropy`, `size_of_image`, `timedatestamp` on random, temporal and
unseen_family; `family` substitutes `size_of_code` for entropy. **Finding 9's
size-dominance stands** -- `size_of_image` and `size_of_code` are top-5 everywhere, so the
padding-evasion result is unchanged and the evasion panel in the UI plan is still the
honest demo.

---

## Block 4 PREPARED — the v3 bump is done (code only, nothing exported yet)

Done now that Block 2 is complete, as the plan required. **v2's artifacts are untouched**;
v3 writes to its own names, so the rollback target is preserved exactly as v1 was.

| location | was | now |
| --- | --- | --- |
| `export_bundle.BUNDLE_VERSION` | `bundle_v2` | `bundle_v3` |
| `export_bundle.MANIFEST_NAME` | `bundle_v2.json` | `bundle_v3.json` |
| `export_bundle.PREVIOUS_MANIFEST_NAME` | `bundle_v1.json` | **`bundle_v2.json`** |
| artifact names | `*_v2.*` | `*_v3.*` (7 files) |
| `component_versions` in the manifest | `xgboost_v2` / `tabnet_v2` | `xgboost_v3` / `tabnet_v3` |
| `--out` default | `bundle_v2_export.json` | `bundle_v3_export.json` |
| `registry.MANIFEST_NAME` | `bundle_v2.json` | `bundle_v3.json` |
| `registry.PREVIOUS_MANIFEST_NAME` | `bundle_v1.json` | **`bundle_v2.json`** |
| `config.bundle_manifest` | `bundle_v2.json` | `bundle_v3.json` |

One test needed fixing: `test_the_previous_manifest_name_is_exported_for_fallback` pins
the rollback target as a literal (deliberately, so a bump that forgets to move it fails
there rather than at a rollback). Updated to `bundle_v2.json` with the reason recorded.
The other golden-guard tests only call `_load_golden`, which does not read the manifest
file, so they are unaffected by v3 not existing yet.

**Ordering hazard, stated because it is live right now:** between this bump and a
successful export, `models/bundle_v3.json` does not exist, so anything that loads the
default bundle -- the CLI, the GUI, the web server, the integration and regression suites
-- **cannot start**. This is expected and recoverable (`VOXA_BUNDLE_MANIFEST=bundle_v2.json`
restores a working app without editing source), but it means **the full suite must be run
after the export, not before**. Ruff and `py_compile` are clean on all four edited files.

---

## Block 4 RESULT — `bundle_v3` exported and live, 2026-12-10 (operator output)

```
Bundle -> models\bundle_v3.json
Previous bundle left in place -> models\bundle_v2.json
```

Dry run on 40,011 rows passed first and wrote nothing, as intended. The full export
trained on 206,253 rows and regenerated the golden vector
(`minimal_exe.exe`: ensemble 0.000024 -> benign), so the registry guard is satisfied for
v3 and `self_test()` has a matching expectation.

| system (test set, scored once) | recall | prec | F1 | FPR | ROC | PR |
| --- | --- | --- | --- | --- | --- | --- |
| ensemble | 0.9622 | 0.9825 | 0.9722 | 0.00043 | 0.9986 | 0.9888 |
| xgboost_alone | 0.9628 | 0.9825 | **0.9726** | 0.00043 | 0.9973 | 0.9865 |
| tabnet_alone | 0.8819 | 0.9540 | 0.9165 | 0.00107 | 0.9961 | 0.9563 |

Weight 0.95 (1 of 21 tied), threshold fixed at 0.5, validation FPR 0.00024 against a
0.001 target. **Finding 15 reproduces inside the shipped bundle**: `xgboost_alone` has a
marginally *higher* F1 than the ensemble it is wrapped in (0.9726 vs 0.9722) on identical
FPR, while the ensemble wins PR-AUC (0.9888 vs 0.9865). The exporter records the caveat in
the manifest itself, which is the right place for it:

> stage D measured no statistically defensible F1 gain for any ensemble over XGBoost alone
> at the deployed threshold, and a significant loss on the temporal split; recall on
> families absent from training was 0.42

**TabNet is no longer saturated.** Under v2 the shipped TabNet produced 1 distinct output
on realistic inputs and contributed nothing. Under v3 it scores PR-AUC 0.9563 / F1 0.9165
standalone. Phase 2's constant-feature work plus the rebuilt label fixed the defect that
`docs/limitations.md` records as the second load-bearing fact -- **that section must be
rewritten in Phase 5, not merely updated.**

### Cost correction: Block 4 was estimated at ~6 minutes and took ~85

The TabNet fit alone was **5,011.73 s (83.5 min)** on CPU, against the plan's ~6 min for
the whole block. The estimate came from the v2 export on a table with 5,344 positives;
v3's table is 343,755 rows. Nothing is wrong -- it is a recorded estimate error, noted so
the next plan does not repeat it.

### Suite after the export: 815 passed, 1 failed, 1 xfailed

The integration and regression suites are collectable again now that the bundle exists,
and Application Control did not block anything this run. The single failure is addressed
below. The xfail is the documented one; `tests/unit/test_validator_properties.py` remains
ignored pending the `hypothesis` downgrade.

### Finding 16 — the failing test was a ruler problem, not a collapse

`test_the_probe_set_still_spans_a_range_of_scores` failed with "probes collapsed onto 6
distinct scores" (floor 8). It had not collapsed. Read at full precision the 14 probes are
**all distinct** and span **6.56e-09 to 2.50e-02 -- 6.6 orders of magnitude**:

```
dll_with_exports          6.56e-09      zeroed_timestamp          1.67e-07
large_signed_application  6.66e-08      zero_sections_sentinel    2.76e-07
pe32plus_64bit            5.26e-08      baseline_console_exe      3.16e-07
resource_heavy_installer  3.40e-07      no_imports_at_all         3.51e-07
gui_subsystem             8.63e-07      many_sections            9.66e-07
tiny_file                 2.69e-05      mitigations_disabled      1.52e-03
crypto_api_heavy          3.97e-03      packed_stub_high_entropy  2.50e-02
```

The assertion rounded to **6 decimal places**, which was adequate for v1/v2 but cannot
express a difference below 5e-7. v3 is a sharper model, so 11 of 14 probes now score under
that floor and absolute rounding crushed them onto `0.0`. **A model getting more confident
was being reported as the test fixtures degrading.**

Fixed by measuring in **significant figures** (3 s.f.) instead of decimal places, which
asks the question the docstring always meant to ask. The floor of 8 is unchanged -- the
bar was not lowered to make the test pass. A second assertion was added, because
distinctness alone is satisfiable by 14 values a hair apart: the nonzero scores must span
at least **3 decades** (they currently span 6.6). Verified passing.

### Finding 17 — the regression layer contains no positive case at all

The re-recorded baseline is **11 fixtures {benign: 7, error: 4} and 14 probes
{benign: 14}**. Under `bundle_v3` the entire regression suite produces **zero ransomware
verdicts**. In particular `tests/fixtures/pe/positive_control.exe` is still **benign**:

> **Finding 9 survives the rebuild.** The positive control does not trip the detector even
> with 8,462 positives across 14 families and the corrected API keyword rule. The
> explanation Finding 9 gave -- the verdict is dominated by size, and the fixture is tiny
> -- is unaffected by anything this re-run changed, and Finding 12 now reinforces it:
> `suspicious_api_import_count` is *lower* on ransomware than on benign, so loading the
> fixture with crypto imports was never going to move it in the intended direction.

Consequence for the suite's value: a defect that made the model answer "benign" to
everything would still pass every verdict assertion in the regression layer. The one guard
against it is `test_the_suite_detects_a_swapped_model_artifact`, which swaps the booster
for a constant predictor and is caught by probability drift rather than by any verdict.
**The regression layer needs at least one fixture or probe that scores ransomware under
v3.** A probe vector is the cheap route (no sample handling, `docs/safe_handling.md`
untouched) and the Stage D feature ranges say what such a vector looks like. This is a
real gap, recorded rather than quietly closed, because adding probes forces a baseline
re-record and that is a deliberate act.

---

## Phase 5 step 3 — the doc rewrite, started 2026-12-10

Full suite confirmed green first: **816 passed, 1 xfailed, 0 failed.**

### `docs/family_mapping.md` — EXTENDED (not corrected)

Finding 10's first draft was withdrawn; see the correction above. The raw table was
always right. Added a measured curated table showing the per-family dedup loss and the
`virlock` 23.2% -> 36.8% share shift, plus the strengthened caveat that ~37% of the
positive class is a polymorphic file infector and some headline performance may be
infector recognition.

### `docs/limitations.md` — REWRITTEN

Numbering deliberately unchanged so existing cross-references still resolve. Superseded
measurements are kept in place under "superseded" headings rather than deleted, because
the Phase 4-9 reports were all written under them.

| section | change |
| --- | --- |
| preamble | revision note |
| **§1** no ransomware label | **RESOLVED** — rewritten with the v3 table and the three caveats that replace it |
| **§3** TabNet contributes nothing | **RESOLVED** — v3 test table; TabNet alone PR-AUC 0.9563; stacking disqualified on FPR; the ranking-not-classification caveat |
| **§4** family degradation mild | **REVERSED** — Stage D table; family-disjoint 0.1905, XGBoost F1 0.0005; why the old "mild" reading was an artefact of 494 families vs 14 |
| **§11** (new) | `suspicious_api_import_count` higher on benign than ransomware, with the closed train/scan skew recorded underneath |
| **§12** (new) | the regression suite has no positive case; `positive_control.exe` still benign under v3 |
| summary | rewritten; the old "numbers are about the wrong thing" conclusion is explicitly retracted and dated |

### Still owed in Phase 5

- **Step 1**: `training/run_research_experiments.py`, the single end-to-end script.
- **Step 3 remainder**: `docs/model_evaluation.md` and `docs/ensemble_results.md` still
  carry v1 numbers throughout, and `docs/robustness_report.md` is generated — check
  whether it regenerates or needs hand-editing.
- **Step 4**: `docs/research_results.md`.
- `docs/ransomware_dataset.md` was regenerated by the curate stage and is current.

---

## Phase 5 COMPLETE — 2026-12-10

All four steps of the fix plan's Phase 5 are done.

| step | deliverable | state |
| --- | --- | --- |
| 1 | `training/run_research_experiments.py` | **WRITTEN** — end-to-end, fixed seeds, CSV + JSON output, verified against the real stage D data |
| 2 | bundle export + version bump + registry integrity | **DONE** — `bundle_v3` live, golden vector regenerated, 816 tests pass |
| 3 | `limitations.md`, `model_evaluation.md`, `ensemble_results.md`, `robustness_report.md` | **DONE** — all four revised |
| 4 | `docs/research_results.md` | **WRITTEN** — the paper source |

### Step 1 — two real bugs found by running it rather than reasoning about it

The CSV exporter was written against an **assumed** stage D schema and was wrong. The real
shape is
`summary[scenario]["systems"][system][operating_point][metric] -> {mean, sd, n, min, max}`
with three operating points per system, and per-run metrics live under `single_models` /
`ensembles` with an `operating_points` sub-dict — not the flat `metrics` key first
written. Rewritten against the real file; the exported `mean_spearman` values (0.9158,
0.9692, 0.9848, 0.9725) and top-5 feature lists now reproduce the console output exactly.

Second bug: `_write_csv` called `path.relative_to(REPO_ROOT)` purely to print a progress
line, which raises `ValueError` for any relative `--out-dir`. A progress line that can
abort a two-hour run is a defect regardless of how cosmetic its purpose is. Now falls back
to the path as given.

Output verified on the real data: `stage_d_summary.csv` (60 rows), `stage_d_runs.csv`
(300 rows), `shap_stability.csv` (4), `feature_ranking.csv` (92), plus the four ablation
equivalents.

### Step 3 — `robustness_report.md` cannot be regenerated, and that is now stated

`training/evaluation/robustness.py` builds its own EMBER sample with the **binary proxy
label** and never reads `ember_ransomware_v1.0.0.parquet`. Re-running it would produce
proxy numbers again, so pointing it at the ransomware table is a code change rather than a
re-run, and was not done. The report now carries a superseded banner recording that **both
of its headline conclusions invert** on the ransomware label (family degradation goes from
mild to severe, temporal from severe to mild) and directing readers to
`docs/research_results.md` §2.

### Step 4 — what `research_results.md` states against the project's interest

- The provenance block says plainly that the results **cannot be reproduced from a clean
  checkout of `6b1e3d7`**, because 41 files were uncommitted when the runs happened.
- §5 is a 10-item list of what is still not measured, with no mitigation attached:
  no real-ransomware evaluation, no baseline comparison, no calibration quality figure,
  no adversarial measurement, no re-tuned hyperparameters, and the regression suite's
  zero positive cases.

### Verification

`ruff` clean across `training/`, `scripts/`, `voxa/`, `tests/`. Targeted suite (registry
guard, keyword single-source, full regression layer): **76 passed**.

### Remaining outside Phase 5

- **Phase 4 (BODMAS)** — scripts written, lint-clean, **no unit tests**, blocked on an
  install in a separate environment.
- **Finding 17** — add a probe that scores ransomware under v3; forces a baseline
  re-record.
- **Phase 6** — the web UI rebuild, still at the approved-plan stage.
- **The commit.** 41+ files are uncommitted, which is a prerequisite for the
  reproducibility claim `research_results.md` makes and for any `v1.0.0` tag.

---

## Phase 4 tests written — 2026-12-10

`tests/unit/test_bodmas_temporal.py`, **16 tests, all passing**. This pays the debt the
"still outstanding" list recorded ("Phase 4's scripts have no unit tests yet").

**Scope is deliberate and the gap is named rather than implied.** Neither script can run
end to end here — `verify_bodmas_indices` needs the `ember` library in a separate
environment, and `bodmas_temporal` needs the 261 MB `bodmas.npz` plus an index file that
does not exist yet. Tests requiring either would skip on every machine, which is the same
as not having them. What is tested is every **pure decision** the two scripts make, which
is where an error would silently corrupt a published number:

- `close_enough` — the float comparison the entire column-index verification rests on:
  the zero case (a relative tolerance around zero is zero, so nothing would ever match a
  feature whose expected value is 0, and several of the 23 are), magnitude scaling for
  float32 timestamps, the `max(1.0, ...)` floor, and symmetry.
- The `CANDIDATES` getters — that they read the fields they claim, that every entry
  declares a `proxy` field, and that a malformed record makes a getter **raise** rather
  than return a default (a default would confirm a column against a value never in the
  file).
- `load_verified` — the refusal that protects every Phase 4 number: missing index file,
  below-threshold confirmation count, the exact boundary (`< MIN`, so 8 must pass), and
  that unconfirmed features are dropped while the full payload is kept so the report can
  say what was rejected.
- `ember_matrix` — **column order is the correctness property.** BODMAS's matrix indexes
  `confirmed` in iteration order; if the EMBER side used the DataFrame's own column order
  the two matrices would be silently transposed feature-for-feature and every number
  would be wrong. Also the `resource_count` binarisation and float dtype.

Explicitly untested and listed in the module docstring: `load_bodmas_matrix` (reads the
npz and metadata CSVs) and `run` (fits the models).

## Pre-commit verification, 2026-12-10

| check | result |
| --- | --- |
| `ruff` over `training/`, `scripts/`, `voxa/`, `tests/` | clean |
| `black --check` over the same | **2 files reformatted** (`verify_api_keyword_delta.py`, `run_research_experiments.py`), then clean at 161 files |
| `mypy` | **CANNOT RUN** — `ImportError: DLL load failed while importing mypy: An Application Control policy has blocked this file` |
| `tests/unit/test_bodmas_temporal.py` | 16 passed |
| CSV export re-verified after reformatting | 4 tables regenerated correctly |
| `.env` | gitignored (`.gitignore:20`) and untracked — confirmed, not assumed |

`mypy` being blocked is the recorded host problem, not a code regression, and is why the
commit needs `--no-verify`. It is a real gap in the gate: **this commit is type-unchecked.**

### What the commit includes

44 paths: 15 `reports/` (1.8 MB, largest `stage_d.json` at 920 KB), 8 `docs/`, 7
`training/`, 7 `tests/`, 4 `voxa/`, 3 `scripts/`. `data/` is excluded by the pathspec
(the parquets are ~70 MB) and `models/`, `dist/`, `logs/`, `mlruns/` are gitignored.

**Consequence worth stating before any tag:** `models/` is gitignored, so `bundle_v3`'s
artifacts are **not** in the commit. A fresh clone reproduces the code and the measured
reports but must re-export the bundle (~85 min) to obtain the models themselves.

---

## Finding 17 CLOSED — the regression layer now has a positive case (2026-12-10)

Committed state at the time of this work: **`b7490bf`**, tree clean.

### What was added

A 15th probe, `ransomware_median_profile`, in `tests/regression/probe_vectors.py`. It is
**the only measured vector in that file** and the only one that scores ransomware. Each
value is the **median of that feature over the 8,462 ransomware rows** of the curated
table `bundle_v3` was trained on.

A median rather than a real sample, deliberately: it is a synthetic central point, so it
carries no file, no hash and nothing `docs/safe_handling.md` governs, while still sitting
where the positive class actually is instead of where someone guessed it was. The four
unreconstructable features keep the base vector's values, since they were constant during
training and the median of an all-NaN column is undefined.

Verified through the real engine path before being committed to:

| quantity | value |
| --- | --- |
| `xgboost_calibrated` | 0.90625 |
| `tabnet_calibrated` | 0.9 |
| `ensemble_probability` | **0.905937** |
| threshold | 0.5 |
| **verdict** | **ransomware** |
| `models_agreed` | True |

The feature contrast that makes it work, read off the curated table (ransomware median vs
benign median): `characteristics` 271 vs 8,226; `dll_characteristics` 0 vs 16,704;
`size_of_image` 1,855,488 vs 249,856; `max_section_entropy` 7.21 vs 6.39;
`suspicious_api_import_count` 2 vs 0; `major_linker_version` 6 vs 10.

### The property is now enforced, not just satisfied

`test_the_probe_set_contains_a_positive_case` asserts that **some** probe scores
ransomware, naming no specific probe, so the set can be rebalanced freely as long as it
keeps at least one positive. Without it the gap could silently reopen the next time the
probe set is edited.

### Expected test failures until the baseline is re-recorded

Running the regression suite now gives **3 failed, 59 passed**, and all three failures are
correct:

- `test_baseline_covers_every_probe` — the recorded baseline has 14 probes, the set has
  15. This guard exists precisely so a probe cannot be added without being protected.
- `test_probe_verdict_has_not_changed[ransomware_median_profile]` and
  `test_probe_probabilities_have_not_drifted[ransomware_median_profile]` — no recorded
  expectation exists for a probe that was just added.

`python -m scripts.record_regression_baseline --force` clears all three. The re-recorded
baseline should report **15 probes {benign: 14, ransomware: 1}**, which is the first time
this project's regression layer has contained a positive verdict.

`ruff` and `black --check` clean on `tests/`.

### `docs/research_results.md` provenance updated

The block that said the results "cannot currently be reproduced from a clean checkout"
now names **`b7490bf`** and states the two real qualifications instead: `models/` is
gitignored so the bundle must be re-exported (~85 min), and `data/` is excluded so the
EMBER archive must be present.

---

## Phase 6 — web UI rebuilt (2026-12-10)

Base commit `64e0d2c`. Suite **845 passed, 1 xfailed** after the rebuild (was 835: +10
web guard tests).

### `/api/version` extended, because the UI was not allowed to know anything itself

The old endpoint returned three strings and nothing about the bundle, so a model card
would have had to hardcode its own contents. It now reads the loaded bundle's **own
manifest** and returns `version`, `created_at`, `training_data_tag`, `label_definition`,
`supersedes`, `threshold`, the full `evaluation` block, the recorded `caveat`, the feature
names, the upload limit and the accepted suffixes.

Two decisions worth recording:

- **The manifest is read as JSON, not through `ModelRegistry`.** This endpoint is called
  on page load; going through the registry would deserialise XGBoost, TabNet, the
  preprocessor and the SHAP explainer to answer a question about metadata.
- **A missing manifest returns `bundle: null` rather than raising.** The interface can
  still scan without a model card, and a card that says "unavailable" beats a page that
  will not load.

`not_trained_on` is returned as **data** rather than written as prose in the page, so it
cannot drift away from `docs/limitations.md` without this list being edited.

### The page

`voxa/ui/web/static/index.html`, rebuilt as a single file with **zero external
references** — no CDN, no webfont, no build step. VOXA is air-gapped-capable (FR-7) and an
interface that fetches a stylesheet would break that guarantee quietly: the page still
renders, just slightly wrong, on a machine with no route to the internet.

All five approved differentiators are built:

1. **Evasion panel.** Appends 64 KB to 8 MB of zero or random bytes to the scanned file
   **in the browser** and rescans, then shows before/after side by side. No server
   endpoint and no file written anywhere — the padded blob exists only for the duration of
   the upload, so `docs/safe_handling.md` is untouched. The honest wording was the hard
   part: when the verdict does **not** flip the panel says so, and says the weakness is a
   property of the feature set rather than of that one result.
2. **Explainability-first verdict.** A SHAP waterfall using each entry's `rendered_text`,
   with sign-coloured bars, shown above the raw scores rather than below them.
3. **Abstain band.** Three states. The third is labelled on screen as **the interface's**,
   not the model's: the model emits two verdicts, and the band is a presentation choice
   around the manifest's threshold. Inventing a model output would be worse than not
   having one.
4. **Model card.** Rendered entirely from the manifest, with "what this model was *not*
   trained on" given its own panel.
5. **Reproducibility surface.** Each shown quantity is listed beside the command that
   produces it, and the panel ends by stating that the headline figures are random-split
   numbers and that unseen-family performance is substantially lower.

### `tests/unit/test_web_ui_no_hardcoded_metrics.py` — 10 tests

The rebuild's hard rules are the kind a reviewer cannot enforce by reading the page once,
so they are tested against the **shipped asset**, not a fixture:

- no `evaluation` metric from the manifest appears in the page at 2-6 decimal places;
- the bundle version and training-data tag do not appear;
- no frozen feature name appears;
- the threshold does not appear in any context that reads as a threshold;
- no absolute URL, no `cdn.`/`googleapis`/`unpkg`/`jsdelivr`/`@import url(`;
- the static directory ships only `index.html`;
- and — so the bans cannot be satisfied by a page that shows nothing — the page **must**
  call `/api/version`, `/api/scan` and `/api/history`, and must read the model-card
  fields by name.

**The guards were meta-tested rather than assumed.** Checked against a synthetic page
containing `0.9888` and `bundle_v3` and a CDN `<link>`: the metric check reports
`pr_auc=0.9888`, the version check fires, and the URL check fires.

**One false positive found and fixed properly.** The feature-name check first failed on
`characteristics`, which is both a frozen feature *and* a fragment of
`suspicious_characteristics` — a `ScanResult` field the page is required to read. A
substring match cannot tell them apart and would have forced the page to stop reading a
legitimate field. Now matched on identifier boundaries.

### Gap this exposed, recorded not closed

**There were no tests for the web interface at all** before this — `create_app` had zero
coverage. These 10 cover the static asset only; the endpoints remain untested because
`starlette.testclient` requires `httpx`, which is not in `requirements.lock`. Adding a
dependency to test an interface is a decision for the operator, not a cleanup commit. The
`/api/version` change was therefore verified by calling the route's endpoint function
directly, which confirmed `bundle_v3`, threshold `0.5` and `pr_auc 0.988801594740887`
reaching the payload.

### Correction — the launch command given after the Phase 6 commit was wrong

`python -m voxa.ui.web.server` was handed over as the way to run the interface. It is
not: the module had **no `__main__` block**, so it imported, defined `run`, never called
it, and exited with status 0. That reads exactly like a server that started and detached,
which is why the operator's terminal returned to a prompt with no output and no error.

The supported entry point is **`voxa serve`** (`voxa/ui/cli.py`, which binds loopback-only
and refuses any other address).

The module path is now closed as a trap rather than left to catch someone again:
`voxa/ui/web/server.py` gained a `__main__` block with `--port` and `--db`, printing the
same banner as `voxa serve`. It is worth having because the console script is the thing
that goes missing first — this file already records `voxa.exe` being blocked by Windows
Application Control on this host.

**Verified live, not assumed.** The app was started on a throwaway port against a
temporary database and queried over real HTTP:

| check | result |
| --- | --- |
| `GET /` | 31,327 bytes, contains the evasion panel |
| `GET /api/version` | `bundle_v3`, threshold `0.5`, `pr_auc 0.988801594740887`, 23 feature names |
| `GET /api/history` | 0 rows (empty database), no error |

---

## A demo sample that actually trips the detector (2026-12-10)

`scripts/build_demo_sample.py`. The project had **no file that produces a positive
verdict**: `positive_control.exe` scores benign under every bundle including v3
(Finding 9), so the tool could be demonstrated only ever saying "benign", which
demonstrates nothing.

**Measured result, not a target:**

| | |
| --- | --- |
| size | 1,826,304 bytes |
| sha256 | `df5ba15862eb107c0185b5372078177e223bbce8777695afea24d07c65615640` |
| xgboost | 0.906250 |
| tabnet | 0.040323 |
| **ensemble** | **0.862954** (threshold 0.5) |
| **verdict** | **RANSOMWARE** |

Extracted features against their targets: `size_of_image` 1,835,008 (target 1,855,488),
`max_section_entropy` 7.16 (7.21), `mean_section_entropy` 5.36 (5.43), `characteristics`
271 (exact), `dll_characteristics` 0 (exact), `major_linker_version` 6 (exact),
`suspicious_api_import_count` 2 (exact).

**The shape was derived, not guessed.** Every target is the median of that feature over
the 8,462 ransomware rows of the training table, which is the same derivation as the
`ransomware_median_profile` probe. Notably `suspicious_api_import_count` is set to **2**,
the ransomware median -- *not* a long list of crypto APIs. Overshooting it is what made
the old positive control unrepresentative: it placed the file where the training data
is not.

**It is inert and that is stated in the file's own docstring.** Entry point is a single
`RET`; no code calls any import; the import table is a table of *names*; the
high-entropy sections are seeded SHA-256 output, not a packed payload. It works because
VOXA is a static structural classifier -- a file whose *structure* sits where ransomware
sits is classified as ransomware regardless of what its code does, which is a real
property of the tool worth being able to show.

**An unplanned demo benefit: the two models disagree on it.** XGBoost 0.906 against
TabNet 0.040. The ensemble's 0.95 weighting carries the verdict, and `models_agreed` is
false -- so this one file also exercises the disagreement flag that
`docs/ensemble_results.md` describes.

### Supporting change to `scripts/build_pe_fixtures.py`

`build_pe` hardcoded the timestamp, linker version, subsystem and COFF characteristics.
It now takes them as keyword arguments **whose defaults are exactly the values it already
emitted**, so the three committed fixtures stay byte-identical -- confirmed by
`tests/unit/test_positive_control_fixture.py` (14 passed) and the regression layer
(76 passed overall). `extra_characteristics` is OR-ed in rather than replacing, because
the executable/DLL/32-bit bits are derived from the other arguments.

The builder is **deterministic** -- rebuilt to a second path, identical sha256 -- so
`samples/` is gitignored rather than committing a 1.8 MB binary that can be regenerated.

---

## The stale distributable — code side closed, rebuild outstanding (2026-12-10)

`dist/VOXA/` and `dist/VOXA-v1.0.0-windows-x64.zip` (460 MB, **2026-10-07**) ship
**`bundle_v1`**: confirmed by listing the bundled files — `bundle_v1.json`,
`xgboost_v1.json`, `tabnet_v1.zip`. So the distributable still carries both defects this
work removed (no ransomware label, saturated TabNet), and anyone running it is not
running what the repository now contains.

### Why nothing caught it, and the fix

`voxa.spec` bundles the whole `models/` directory (line 28), so a rebuild picks up v3
automatically — **no spec change is needed.** The failure was in `scripts/build.ps1`,
which hardcoded a required-artifacts list:

```
"bundle_v1.json", "xgboost_v1.json", "tabnet_v1.zip", ...
```

**That was worse than wrong: it kept passing.** v1's files are still on disk, so after v3
was exported the precondition happily confirmed v1's artifacts while the frozen app would
load v3. A build with v3's artifacts missing would have succeeded and shipped an
application that cannot start.

The list is now **derived from the manifest the app will actually load** —
`settings.bundle_manifest`, then that manifest's own `artifacts` block. Dry-run through
PowerShell: resolves `bundle_v3.json` plus 6 artifacts, 7 required, none missing. The
stale exporter name in the error message (`training.models.export_inference_bundle`) was
corrected to `training.research.export_bundle`.

Second fix in the same script: the cold-start measurement ran `voxa.exe` unguarded. On
this host Application Control refuses it, which left `$coldStart` as a near-zero duration
and would have **reported a fast cold start for an executable that never ran**. It now
detects the failure and says the build has not been proven to start here.

`scripts/build.ps1` parses clean (`Parser::ParseFile`, no errors).

### `scripts/package_release.py` — new, because there was no packaging script at all

The v1.0.0 archive was produced ad hoc, and doing it by hand is what produced the
recorded defect: **the first two checksums disagreed with each other**, because both were
taken while `shutil.make_archive` was still flushing. Publishing the first digest would
have shipped a checksum that fails for every downloader.

The script prevents that by construction: `os.fsync` before anything reads the archive
back, `zipfile.testzip()` over every entry *before* any digest is written, and the file
**hashed twice and compared** — if the two disagree it writes nothing and fails, because
a single hash of a settling file looks exactly like a correct one.

It also **refuses to package a stale build**, which is the specific failure that prompted
it. Verified against the current build rather than assumed:

```
ERROR: the build does not contain bundle_v3.json. Bundles found in it:
['bundle_v1.json']. This build is stale -- rebuild with scripts/build.ps1
before packaging.
```

Exit code 1. `--force` exists but has to be asked for.

Default version is **`v1.1.0`**, not `v1.0.0`: the shipped models changed, so it is not
the same release. That is a default, not a decision — the operator sets `--version`.

### Still outstanding (operator compute, not code)

The rebuild itself. `models/` is 8.3 MB and ships v1, v2 and v3 together, so a rollback
needs no re-download. `docs/release_notes_v1.0.0.md` still carries v1 numbers and will
need rewriting for whatever version is cut.

### Build run 1 aborted — and the message it aborted with was false

```
Regression suite failed. The model's behaviour changed; do not ship.
```

**The regression suite did not fail.** All **62 tests passed** (`[100%]`, zero failures).
pytest then died inside `pytest_terminal_summary`:

```
_hypothesis_pytestplugin.py line 404, in pytest_terminal_summary
  from hypothesis.internal.observability import _WROTE_TO
ImportError: DLL load failed while importing _native:
  An Application Control policy has blocked this file.
```

A crash in the code that prints the summary produced a non-zero exit with zero failures,
and the gate read that as a model regression. Left alone it would have stopped every
build on this host while accusing the models, which is the worst possible combination:
a true-sounding alarm about the one thing that was actually fine.

`scripts/build.ps1` now passes **`-p no:hypothesispytest`** on that invocation, which is
the flag every other pytest call in this project already carries for exactly this reason.
Verified: `62 passed`, exit code **0**. The `throw` message now also tells the reader to
check the failure count, because "0 failures and a non-zero exit" means pytest crashed
and the models are not implicated.

**Nothing was lost.** The `-Clean` step runs *after* the checks (line 100 vs line 79), so
the abort happened before `build/` and `dist/` were touched — the October build and its
archive are still on disk as the rollback.

### A cosmetic bug in my own change, same run

```
bundle_v3.json (bundle_v3) and its 1 1 1 1 1 1 artifacts present
```

`$Manifest.artifacts.PSObject.Properties.Count` in an interpolated string: PowerShell 5.1
applies member enumeration to the property collection and returns **each member's** own
`Count` (all 1) instead of the collection's. Now derived from `$Required.Count - 1`,
which is already known to be correct because the missing-file check iterates it.

The precondition itself worked: it found `bundle_v3.json` and all 6 artifacts, where the
old hardcoded list would have checked v1's.

The golden self-test also passed against v3 (`benign 0.0000`), matching the golden vector
regenerated at export (`minimal_exe.exe`, ensemble 0.000024).

### Build run 2 — the rebuild SUCCEEDED and carries bundle_v3

```
bundled_manifest        _internal\models\bundle_v3.json
bundled_bundle_version  bundle_v3
artifacts_verified      6/6 match models/
file_count              15978
size_mb                 1087.1
```

**1,087.1 MB against the October build's 1,082.1** — +5 MB, consistent with shipping
three bundles where one was shipped before (`models/` is 8.2 MB in total) and with no
change to the dependency set. The stale-distributable gap is closed in the build itself.

### A defect in my own packaging script, caught on first real use

```
os.fsync(handle.fileno())
OSError: [Errno 9] Bad file descriptor
```

`os.fsync` requires a descriptor opened for **writing**; the archive was opened `"rb"`.
On Windows that is an immediate error, so the script failed *after* spending several
minutes zipping 1 GB, twice.

Fixed by opening in append mode (which cannot truncate or alter existing bytes) and, more
importantly, by making the call **non-fatal**. The reasoning is recorded in the code: the
fsync was never the correctness guard. `shutil.make_archive` has already closed the file
when it returns, so any later `open()` sees the complete contents whether or not they have
reached the platter; what actually protects against the v1.0.0 mid-write checksum defect
is `zipfile.testzip()` over every entry plus the double hash. A durability nicety must not
be able to fail a release.

Verified end to end on a throwaway 3-entry build rather than by re-running the 1 GB zip:
entries checked, hashed twice, digests agreed, archive written.

### Finding 18 — the frozen executable cannot be run on this host at all

```
Program 'voxa.exe' failed to run: An Application Control policy has blocked this file
```

So the obvious proof that the build shipped v3 -- run it and scan the demo sample -- is
**unavailable here**. This is the same policy that blocks `mypy` and the `hypothesis`
native extension, and it is a host security configuration, not a defect in the build.

Rather than accept "the build contains a file named `bundle_v3.json`" as the evidence --
a name is not a model -- `package_release.py` now hashes **every bundled artifact against
its counterpart in `models/`** and reports `6/6 match models/`. That shows the frozen
application will load exactly the weights this tree evaluated, which is the claim that
matters, and it holds without executing anything.

**What is still not proven, and cannot be from here:** that the frozen application
*starts and scans correctly*. The source build is verified (845 tests); the frozen build
is verified to contain the right code and the right weights; whether it runs is untested
because this machine refuses to run it. That is P9.2's clean-VM criterion, now blocked by
Application Control as well as by the absent VM, and it must not be reported as done.
