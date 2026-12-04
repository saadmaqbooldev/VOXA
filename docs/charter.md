# Project charter

Per roadmap Chunk 0.3. This closes the ambiguities flagged in roadmap §1 before any code
depends on them. Each decision below is an assumption made by the two developers pending
supervisor review; the record is not final until the sign-off block at the bottom is filled in.

## Scope

VOXA is a lightweight, offline, standalone tool that classifies a Windows PE file
(`.exe`, `.dll`) as ransomware or benign **before it is executed**, using 23
statically-extracted PE features, an XGBoost + TabNet ensemble, and feature-level
explanation of the verdict.

In scope:

- Static extraction of the 23 frozen PE features (`docs/feature_spec.md`, once written).
- Binary ransomware/benign classification via a calibrated XGBoost + TabNet ensemble.
- Per-prediction explanation (SHAP + TabNet attention) rendered as human-readable text.
- CLI and PyQt6 desktop GUI as the graded deliverable.
- Local scan history in SQLite.
- Evaluation against a documented baseline across random, family-disjoint and temporal
  splits.

## Non-goals

- **Execution or dynamic analysis of samples.** The file is never run, loaded as
  executable code, or mapped for execution, in any code path.
- **Multi-class / family classification as the deployed model.** BODMAS family labels
  are retained as metadata for generalisation testing and error analysis only.
- **Any network dependency in the detection path** — no cloud service, no VirusTotal,
  no online reputation lookup.
- **The Next.js dashboard as anything other than an optional, last-priority stretch**
  (roadmap Chunk 10.4). It must never become a dependency of `scan()`.
- **Production-grade antivirus.** VOXA is a research/FYP tool; the GUI states this
  explicitly per roadmap Chunk 7.2.

## Definition of success

Target metrics, evaluated on the held-out test set of the random split unless noted,
to be confirmed against baseline numbers once Chunk 3.3 exists and revised there if the
data does not support them:

| Metric | Target |
| --- | --- |
| ROC-AUC (ensemble) | ≥ 0.97 |
| Recall / true-positive rate (ensemble) | ≥ 0.95 — a missed ransomware sample is the costlier error |
| False-positive rate (ensemble) | ≤ 0.02 |
| Ensemble vs. better single model | Beats it on validation ROC-AUC, or the negative result is reported honestly (roadmap Chunk 5.1) |
| Family-disjoint split degradation | Documented and bounded; no fixed numeric floor since generalisation to wholly unseen families is inherently harder |
| Detection time (single scan, CPU) | ≤ 5 seconds including explanation |

These are placeholders pending Chunk 3.3's baseline table and supervisor agreement, not
guarantees.

## A-1 to A-8 — decisions

Each item is the roadmap's **Recommended Assumption**, adopted as the working decision
unless the supervisor overrides it in review.

| ID | Question | Decision |
| --- | --- | --- |
| A-1 | The 23 PE features are never enumerated in the proposal. | Freeze a written `feature_spec.md` v1.0 in Phase 1 (Chunk 1.2) before any modelling, starting from the header/optional-header/derived candidate list in roadmap §1. |
| A-2 | Next.js + HTML conflict with "offline standalone desktop/CLI tool". | CLI + PyQt6 GUI is the primary graded deliverable. Next.js is an optional Phase 10 stretch: a localhost-only dashboard over a FastAPI loopback API, never a dependency of the core detection path. |
| A-3 | "E Analysis" in the proposal. | Treated as a typo for "PE Analysis". |
| A-4 | Binary vs. multi-class is inconsistent in the proposal. | The deployed model is binary (ransomware/benign). BODMAS family labels are kept as metadata only, for family-stratified generalisation testing and error analysis, never as a training target. See `docs/adr/0001-binary-classification.md`. |
| A-5 | The "ensemble mechanism" is unspecified. | Weighted soft voting over calibrated probabilities as the default, with a logistic-regression stacking meta-learner on out-of-fold probabilities as the comparison variant. Selected on validation ROC-AUC with false-negative rate as tie-breaker (roadmap Chunk 5.1). |
| A-6 | Dataset shape (EMBER/BODMAS pre-extracted features) doesn't match VOXA's raw-file runtime. | Treated as the project's largest technical risk. Phase 1 runs a feature-parity audit (Chunk 1.2): every one of the 23 features must be reconstructable from the public dataset and from VOXA's own extractor with identical semantics and units, or it is dropped/replaced. |
| A-7 | No database technology is named. | SQLite via SQLAlchemy 2.x, file-based, offline, ships inside the PyInstaller bundle. See `docs/adr/0002-ui-strategy.md` for how this interacts with the UI layer. |
| A-8 | No RAG / agentic / MCP requirement is stated. | None are added. Roadmap §2 explains why each would be a poor fit for a static tabular classifier; the omission is deliberate and defensible, not an oversight. |

## Sample handling and ethics

Handling malicious ransomware samples carries real risk to the developers' machines and
the department's network. The procedure is written separately in `docs/safe_handling.md`
(roadmap Chunk 8.1, scheduled in week 1 per the roadmap's own note, not in Phase 8) and
is referenced here as an ADR: `docs/adr/0003-sample-handling.md`.

## Supervisor sign-off

- **Reviewed with:** Ms. Namra Tahir
- **Date:** 2026-09-23
- **Outcome:** Approved as written — all decisions A-1 to A-8 stand as documented above,
  including the three ADRs in `docs/adr/`, with no changes requested.
- **Department approval for handling malicious samples (storage location, machine):**
  Approved — an isolated, host-only-networked local VM per `docs/safe_handling.md` §2.

This charter is approved. P0.3 on the master checklist is closed.
