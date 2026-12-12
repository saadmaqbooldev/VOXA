# ADR 0001: Binary classification, family labels as metadata only

- **Status:** Accepted — approved 2026-09-23 (see `docs/charter.md`)
- **Date:** 2026-09-23
- **Deciders:** Saad Maqbool, M. Taimoor Azam

## Context

The FYP proposal states the deployed output as ransomware/benign (a binary label) but
also references generalisation to "unseen ransomware families", which implies
family-aware evaluation. Read literally, these are two different modelling targets
(A-4 in the roadmap). BODMAS supplies malware family labels; EMBER does not carry
ransomware-specific labels at all. Committing to family-level multi-class output would:

- Multiply the label space and the class-imbalance problem, on a dataset where
  ransomware is already a minority within malware, which is itself outnumbered by
  benign samples.
- Complicate the ensemble and calibration work in Phases 4–5, which already need to
  land two independently-tuned model families.
- Not match the stated functional requirement FR-3 ("Ransomware/Benign with a
  confidence score"), which is unambiguously binary.

## Decision

The model trained and shipped for inference (`voxa/core/inference/`) is a binary
classifier: ransomware vs. benign. BODMAS family labels are retained as row-level
metadata throughout the pipeline (feature table, splits, evaluation) and used only for:

1. **Family-disjoint splitting** (roadmap Chunk 3.1) — holding out entire families from
   training to measure generalisation to families never seen during training.
2. **Error analysis** (roadmap Chunk 4.3) — grouping false negatives/positives by family
   to see whether errors concentrate in specific ransomware types.

Family labels are never used as a training target for the deployed model.

## Consequences

- The "unseen ransomware families" claim in the proposal is satisfied by the
  family-disjoint evaluation scenario, not by a family-classifying model — this framing
  needs to be explicit in the final report so it isn't read as under-delivering.
- The ransomware/benign label itself has to be derived from BODMAS's family list via an
  explicit allow-list (`docs/family_mapping.md`, Chunk 1.1), since BODMAS does not ship
  a ready-made ransomware/not-ransomware flag.
- If family-disjoint degradation turns out to be severe, that is reported honestly as a
  limitation (roadmap §12 risk register), not hidden by reverting to a random split.

## Alternatives considered

- **Multi-class family classifier, collapsed to binary at inference.** Rejected: adds
  complexity and a second calibration problem for no requirement that actually needs it;
  FR-3 asks for a binary label, not a family name.
- **Two-stage model (malware/benign, then ransomware/other-malware).** Rejected as
  Phase-10-or-never stretch scope: EMBER has no ransomware-vs-other-malware ground truth,
  so stage two would train only on the smaller BODMAS pool.
