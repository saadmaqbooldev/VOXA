# Task: turn VOXA into a real ransomware detector, with reproducible results for a research paper

You are working in my repository `D:\VOXA` (Python, Windows, virtual environment in `.venv`). VOXA is a static, offline, pre-execution detector for Windows PE files. It uses 23 structural features, XGBoost, TabNet, a weighted ensemble, isotonic calibration and SHAP explanations.

The engineering is solid: 562 tests and an audited no-execution guarantee. But `docs/limitations.md` documents, with measurements, that the models do not detect ransomware. I want to fix the project properly first, then write a research paper from the results. **Correctness and honesty matter more than speed or good-looking numbers.**

Read these files before changing anything:
- `docs/limitations.md` (most important)
- `docs/family_mapping.md`, `docs/datasets.md`, `docs/feature_spec.md`
- `docs/model_evaluation.md`, `docs/ensemble_results.md`, `docs/robustness_report.md`
- `voxa/core/features/spec.py`, `voxa/core/preprocess.py`, `voxa/core/ensemble.py`, `voxa/core/explain.py`
- `training/data/ember_feature_proxy.py`, `training/data/inventory.py`, `training/data/splits.py`, `training/data/build_dataset.py`
- `training/models/*`, `training/evaluation/*`

Then summarize back to me, in a few lines, what you understood and your plan for each phase. Wait for my "go" before writing code.

## The problems to fix (all documented in `docs/limitations.md`)

1. **No model has ever been trained on a ransomware label.** The current models learn generic malware vs benign from EMBER.
2. **Four features have no source in EMBER's raw JSONL:** `address_of_entry_point`, `image_base`, `size_of_initialized_data`, `size_of_uninitialized_data`.
   - They are all-NaN in training, so median imputation makes them constant 0.0, giving `var_ = 0` and `scale_ = 1.0`.
   - At inference, real files give real values, so these features arrive unscaled, up to about 5e9.
3. **As a result, TabNet saturates and outputs 0.0000 on every real file.** The weighted ensemble (XGBoost weight 0.75) then cannot exceed 0.75, against a threshold of 0.7358. The 0% false-positive rate on real benign files is an artifact of this, not evidence of precision.
4. **Evaluation used a small sample.** It used about 12,000 rows and a 1,500-row test set, not the full data.

## Key fact that makes the fix possible

`training/data/ember_feature_proxy.py::reconstruct()` already reads `record["avclass"]`: the AVClass family label in every malicious EMBER 2018 record. The docs say EMBER has no ransomware label. That is true of its `label` field, but the family name lets us derive one. The same 21-family allow-list in `docs/family_mapping.md` / `training/data/inventory.py::RANSOMWARE_FAMILIES` can label EMBER rows as ransomware.

## How we work: I run everything, you only change code (most important rule)

My Claude Code usage limit is small, so save it:

- **Do not run anything yourself:** no training, evaluation, data scripts, pytest, pip, or git commands. Only read and edit files.
- After each change, give me the **exact commands** to run in my VS Code terminal (Windows, PowerShell, from `D:\VOXA` with `.venv` active). Number them and say what output I should expect. I will run them and paste the output back to you.
- Order the commands: quick check on a small sample first, then the full run. For long runs, give an estimate of time and memory.
- Give me the git commands too (create the branch, commit after each phase with a message). I will run them.
- Keep a progress file, `docs/fix_progress.md`. After every step, update it with:
  - what is done
  - which files changed
  - which commands I still have to run
  - which results I reported
  - the exact next step

  If our session ends because of the limit, a new session must be able to continue from this file alone. **At the start of every session, read `docs/fix_progress.md` first.**
- Read only the files a step needs, once. Keep explanations short. Do not repeat file contents back to me.

## Rules

- Work on a new git branch `fix/ransomware-labels`, with one commit per phase and clear messages. Never commit `data/`, `models/`, `.env` or anything gitignored.
- Do not invent, estimate or round results to look better. Every number in any doc must come from a script run in this session, with the command recorded.
- The test partition must never influence any choice:
  - no hyperparameter choice
  - no calibration
  - no threshold
  - no ensemble weight
  - no feature decision

  Use the validation split for these. Use separate validation halves where one step's output feeds another, for example calibrate on half A and tune the threshold on half B.
- The feature contract in `spec.py` is frozen (ADR A-1). **Do not reorder, rename or remove features without asking me first.** The planned fix below keeps all 23 features.
- Add tests for every new behaviour. At the end of each phase, give me the `pytest` command to run; the whole suite must pass before we move on.
- When something can't be done or a result is bad, write that down plainly. A clearly reported negative result is valuable for the paper.
- Every script that touches the full data (EMBER is about 1M rows) must accept a `--sample N` option, so I can check it quickly before the full run.

## Phase 1: Ransomware labels from EMBER

1. Write `training/data/ember_ransomware.py`. It streams all EMBER 2018 JSONL files in `data/raw/ember` (train shards and test) and keeps only:
   - benign rows (`label == 0`)
   - ransomware rows: malicious (`label == 1`) whose `avclass` (lower-case) is in the allow-list

   Drop unlabelled rows (`label == -1`) and every other malware row. Other malware must never be treated as benign.
2. Use `reconstruct()` for the features. Keep `sha256`, `avclass` and the `appeared` month, which is needed for the temporal split.
3. Print and save to `docs/ransomware_dataset.md`:
   - rows per class
   - rows per ransomware family
   - how many allow-list families actually occur in EMBER
   - which avclass names close to ransomware are not in the list, with their counts

   Do not add families to the list yourself. List the candidates and ask me.
4. Remove the following, reporting each count:
   - exact duplicates over the feature columns
   - feature vectors that appear with both labels
   - generic detection names (check for names such as `razy` that cover unrelated malware, and ask me before excluding any)
5. Hold out a fixed set of ransomware families for an unseen-family test. Choose them from the family counts; aim for roughly 5–10% of ransomware rows, from several families. Record the choice in the doc.
6. Save the table as parquet under `data/processed/`, stamped with `FEATURE_SPEC_VERSION`.

## Phase 2: Fix the four missing features and the TabNet saturation

1. Make training and inference agree:
   - Features that are constant in the training data are recorded in the preprocessor / model metadata.
   - At inference, the value of each such feature is replaced with the training constant **before** preprocessing and prediction.
   - The scan report still shows the file's real value, marked as "not used by the model".
2. This keeps the 23-feature contract and stops the out-of-range inputs. Document it in a new ADR (`docs/adr/0004-constant-feature-neutralisation.md`).
3. Give me the command to re-run `training/evaluation/robustness.py::diagnose_components` (or equivalent) on the real benign files. From the output I paste, **confirm TabNet now gives varied, non-zero outputs**, and record the numbers before and after.

## Phase 3: Train and evaluate (ransomware vs benign)

Use the existing training and evaluation code wherever possible, adapted to the new table.

1. **Splits** (record exact sizes and class counts for each):
   - Stratified random: 60/20/20.
   - Family-disjoint: no ransomware family appears in more than one partition. Large families such as the biggest one are placed first; small families vary with the seed.
   - Temporal: train on earlier `appeared` months, test on later ones. Watch the issue already documented in `limitations.md`, where some months contain only one class. Restrict to months that contain both classes and report exactly what you did.
   - Unseen families: the held-out families from Phase 1, scored together with the benign test rows.
2. **Models:** XGBoost and TabNet, with `scale_pos_weight` / class weighting from the training split. Keep the hyperparameter search on validation only.
3. **Calibration:** isotonic vs sigmoid per model, chosen by validation Brier score, as the code already does.
4. **Ensembles**, all chosen on validation:
   - plain average at threshold 0.5 (baseline)
   - weighted average, with weight and threshold tuned for a target false-positive rate
   - stacking, only with real out-of-fold predictions (fix the documented deviation in `train_ensemble.py`)
5. **Thresholds:** report every model at 0.5 and at thresholds tuned on validation for FPR 0.1% and 1%.
6. **Metrics for each model × split:**
   - accuracy, precision, recall, F1, ROC-AUC, PR-AUC
   - FPR, FNR
   - TP/FP/FN/TN
   - mean detection time per vector
7. **Five seeds** (0–4) for the random and family splits: report mean ± SD.
8. **Statistics:** an exact McNemar test (ensemble vs best single model) and a bootstrap 95% CI for the F1 difference on the test split.
9. **Explanations:**
   - SHAP for XGBoost, using XGBoost's own `pred_contribs` TreeSHAP.
   - Report global mean |SHAP| and its rank stability across the 5 seeds (Spearman).
   - Report TabNet attention masks separately, labelled as attention, not attribution.
10. **Real-file check:** re-run the hard-benign and System32 benign scans from `limitations.md` §5 with the new bundle. Report FPR, the score distribution, and whether the ensemble can now reach high scores.

## Phase 4: Optional temporal test on BODMAS (ask me before starting)

BODMAS (`data/raw/bodmas`) has 1,148 ransomware rows (allow-list) from 2019–2020, but only as hashed EMBER v2 vectors (2,381 dims). Some of our features are stored unhashed in those vectors:
- `number_of_sections`, `timedatestamp`, `major_linker_version`, `size_of_code`, `size_of_headers` (header and section blocks)
- `imported_function_count`, `exported_function_count`, `signature_present`, and the proxies `size_of_image` (vsize) and `resource_count` (has_resources), from the general block

1. Write a small script that **verifies every column index with the `ember` library** on EMBER raw records, and give me the command. Use only the indices that it confirms.
2. If at least about 8 features are verified, train a reduced-feature model on EMBER 2018 and test it on BODMAS ransomware vs benign. This is a 1–2-year temporal test.

## Phase 5: Make everything reproducible

1. One script, `training/run_research_experiments.py`, that runs Phases 1–3 end to end with fixed seeds. It must save all metrics to `reports/research/*.csv` and `*.json`, so I can paste or send you the files.
2. Export the new inference bundle through the existing export path. Bump the model version, and keep the registry's integrity checks passing.
3. Update these docs with the new measured numbers:
   - `docs/limitations.md`: keep every limitation that still applies, and mark the fixed ones as fixed, with before/after numbers
   - `docs/model_evaluation.md`
   - `docs/ensemble_results.md`
   - `docs/robustness_report.md`
4. Write `docs/research_results.md`, which will be the source for my paper. It contains:
   - the dataset construction and counts
   - every table of results (mean ± SD)
   - the statistical tests
   - SHAP rankings
   - the exact command and git commit for each number
   - a plain list of what is still not measured

All numbers in these docs come from the output I paste back to you. Never fill in a number that you did not see in my output.

## Finally

Report to me:
- what changed
- the key numbers from my runs
- what failed or stayed weak
- any command I still need to run
